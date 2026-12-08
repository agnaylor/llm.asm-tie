package verify

// The client side: check evidence and receipts. Signatures are checked with
// crypto/rsa and crypto/ecdsa, certificates with crypto/x509 and
// go-sev-guest (AMD's chain: ARK -> ASK -> VCEK -> SNP report), TPM
// structures parsed with go-tpm.

import (
	"bytes"
	"crypto"
	"crypto/ecdsa"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/asn1"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"math/big"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/google/go-sev-guest/abi"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	snpverify "github.com/google/go-sev-guest/verify"
	"github.com/google/go-tpm/tpm2"
	"llm-asm/server/internal/attest"
)

// Expect is what the verifier holds the evidence to.
type Expect struct {
	Nonce []byte
	// Manifest: the build manifest (BUILD.JSON bytes) the client expects;
	// nil: the one in the evidence is used, which checks only that the
	// server measured what it serves.
	Manifest []byte
	// EngineSHA256, ServerSHA256: expected digests of /asm-llm and /server;
	// empty: compared with the manifest's reference engine where it names
	// the same platform, otherwise reported only.
	EngineSHA256 string
	ServerSHA256 string
	// SNPMeasurements: accepted SEV-SNP launch measurements (hex, 48
	// bytes). Empty: not pinned, reported with a warning.
	SNPMeasurements []string
	// PCRs: pinned values of quoted PCRs (index -> hex).
	PCRs map[int]string
	// AllowNoPlatform: accept evidence without a platform report (a TPM
	// simulator); such evidence proves nothing about the hardware.
	AllowNoPlatform bool
	// FetchCerts: let go-sev-guest fetch a missing VCEK from AMD's KDS.
	FetchCerts bool
	// Now: time for certificate validity; zero: now.
	Now time.Time
}

// Check is one line of the verdict.
type Check struct {
	Status string `json:"status"` // ok, FAIL, warn, info
	What   string `json:"what"`
}

// Result of Verify.
type Result struct {
	Checks      []Check
	ReceiptKey  *ecdsa.PublicKey
	KeyName     []byte
	PCRValue    []byte
	ModelSHA256 string
}

// OK: no check failed.
func (r *Result) OK() bool {
	for _, c := range r.Checks {
		if c.Status == "FAIL" {
			return false
		}
	}
	return true
}

func (r *Result) add(ok bool, format string, a ...any) bool {
	s := "ok"
	if !ok {
		s = "FAIL"
	}
	r.Checks = append(r.Checks, Check{s, fmt.Sprintf(format, a...)})
	return ok
}

func (r *Result) note(status, format string, a ...any) {
	r.Checks = append(r.Checks, Check{status, fmt.Sprintf(format, a...)})
}

// VerifySignature checks a TPMT_SIGNATURE (RSASSA or ECDSA, SHA-256) by the
// key whose public area is pub over msg.
func VerifySignature(pub *tpm2.TPMTPublic, msg, sigWire []byte) error {
	sig, err := tpm2.Unmarshal[tpm2.TPMTSignature](sigWire)
	if err != nil {
		return fmt.Errorf("signature: %v", err)
	}
	key, err := tpm2.Pub(*pub)
	if err != nil {
		return err
	}
	h := sha256.Sum256(msg)
	switch k := key.(type) {
	case *rsa.PublicKey:
		s, err := sig.Signature.RSASSA()
		if err != nil {
			return fmt.Errorf("signature is not RSASSA: %v", err)
		}
		if s.Hash != tpm2.TPMAlgSHA256 {
			return errors.New("signature hash is not SHA-256")
		}
		return rsa.VerifyPKCS1v15(k, crypto.SHA256, h[:], s.Sig.Buffer)
	case *ecdsa.PublicKey:
		s, err := sig.Signature.ECDSA()
		if err != nil {
			return fmt.Errorf("signature is not ECDSA: %v", err)
		}
		if s.Hash != tpm2.TPMAlgSHA256 {
			return errors.New("signature hash is not SHA-256")
		}
		if !ecdsa.Verify(k, h[:], new(big.Int).SetBytes(s.SignatureR.Buffer), new(big.Int).SetBytes(s.SignatureS.Buffer)) {
			return errors.New("ECDSA signature does not verify")
		}
		return nil
	}
	return fmt.Errorf("unsupported key type %T", key)
}

func selectedPCRs(sel tpm2.TPMLPCRSelection) ([]int, error) {
	if len(sel.PCRSelections) != 1 || sel.PCRSelections[0].Hash != tpm2.TPMAlgSHA256 {
		return nil, errors.New("quote does not select one SHA-256 bank")
	}
	var out []int
	for i, b := range sel.PCRSelections[0].PCRSelect {
		for bit := 0; bit < 8; bit++ {
			if b&(1<<bit) != 0 {
				out = append(out, i*8+bit)
			}
		}
	}
	return out, nil
}

func pemBlocks(s string) []*x509.Certificate {
	var out []*x509.Certificate
	rest := []byte(s)
	for {
		var b *pem.Block
		b, rest = pem.Decode(rest)
		if b == nil {
			return out
		}
		if c, err := x509.ParseCertificate(b.Bytes); err == nil {
			out = append(out, c)
		}
	}
}

// Verify checks evidence against exp. Every check is listed in the result;
// OK() is false if any failed.
func Verify(ev *attest.Evidence, exp Expect) *Result {
	r := &Result{}
	if !r.add(ev.Schema == attest.Schema, "schema %s", ev.Schema) {
		return r
	}
	r.add(ev.Nonce == hex.EncodeToString(exp.Nonce), "nonce is ours")
	qd := attest.QualifyingData(exp.Nonce)

	akPub, err := tpm2.Unmarshal[tpm2.TPMTPublic](ev.AK.Public)
	if !r.add(err == nil, "attestation key public area parses") {
		return r
	}
	r.add(akPub.ObjectAttributes.Restricted && akPub.ObjectAttributes.SignEncrypt && akPub.ObjectAttributes.FixedTPM,
		"attestation key is a restricted signing key that cannot leave its TPM")

	// 1. The quote: signed by the AK over our nonce, covering the PCRs given.
	qa, err := tpm2.Unmarshal[tpm2.TPMSAttest](ev.Quote.Attest)
	if !r.add(err == nil && qa.Type == tpm2.TPMSTAttestQuote, "TPM quote parses (TPM_GENERATED, type quote)") {
		return r
	}
	r.add(VerifySignature(akPub, ev.Quote.Attest, ev.Quote.Signature) == nil, "quote is signed by the attestation key")
	r.add(bytes.Equal(qa.ExtraData.Buffer, qd), "quote covers SHA-256(nonce)")
	qi, err := qa.Attested.Quote()
	var sel []int
	if err == nil {
		sel, err = selectedPCRs(qi.PCRSelect)
	}
	if !r.add(err == nil, "quote selects SHA-256 PCRs %v", sel) {
		return r
	}
	h := sha256.New()
	haveTIE := false
	for _, p := range sel {
		v, err := hex.DecodeString(ev.PCRs[strconv.Itoa(p)])
		if err != nil || len(v) != sha256.Size {
			r.add(false, "PCR %d value given", p)
			return r
		}
		h.Write(v)
		haveTIE = haveTIE || p == ev.PCR
	}
	r.add(bytes.Equal(h.Sum(nil), qi.PCRDigest.Buffer), "PCR values match the quoted digest")
	if !r.add(haveTIE, "quote includes the measurement PCR %d", ev.PCR) {
		return r
	}
	for p, want := range exp.PCRs {
		r.add(strings.EqualFold(ev.PCRs[strconv.Itoa(p)], want), "PCR %d equals the pinned value", p)
	}

	// 2. TIE's measurements: the events replayed onto the base give the
	// quoted PCR value, so they were the last things extended into it.
	value, _ := hex.DecodeString(ev.PCRs[strconv.Itoa(ev.PCR)])
	r.PCRValue = value
	base, err := hex.DecodeString(ev.PCRBase)
	r.add(err == nil && len(base) == sha256.Size, "PCR %d base value given", ev.PCR)
	r.add(attest.CheckEventNames(ev.Events) == nil, "events: %s", eventNames(ev.Events))
	replayed, err := attest.Replay(base, ev.Events)
	r.add(err == nil && bytes.Equal(replayed, value), "events replay to the quoted PCR %d value", ev.PCR)
	for _, e := range ev.Events {
		if e.Name == "model" {
			r.ModelSHA256 = e.SHA256
		}
	}

	// 3. The platform: AMD's signature over an SNP report that covers the AK.
	verifyPlatform(r, ev, akPub, exp)

	// 4. The receipt key: certified by the AK over our nonce, usable only
	// while the measurement PCR holds this value.
	if ev.ReceiptKey != nil {
		verifyReceiptKey(r, ev, akPub, qd, value)
	} else {
		r.note("info", "no receipt key (receipts are off)")
	}

	// 5. What was measured against what the client expects.
	verifyExpectations(r, ev, exp)
	return r
}

func eventNames(ev []attest.Event) string {
	n := make([]string, len(ev))
	for i, e := range ev {
		n[i] = e.Name
	}
	return strings.Join(n, ", ")
}

func verifyPlatform(r *Result, ev *attest.Evidence, akPub *tpm2.TPMTPublic, exp Expect) {
	if ev.Platform == nil {
		if exp.AllowNoPlatform {
			r.note("warn", "no platform report: the attestation key is not tied to confidential-computing hardware")
		} else {
			r.add(false, "platform report present (an attestation key not tied to hardware proves nothing)")
		}
		return
	}
	if !r.add(ev.Platform.Type == "azure-sev-snp", "platform %s", ev.Platform.Type) {
		return
	}
	hcl, err := attest.ParseHCLReport(ev.Platform.HCLReport)
	if !r.add(err == nil, "HCL report parses") {
		return
	}
	r.add(hcl.ReportType == attest.HCLReportTypeSNP && hcl.HashType == attest.HCLHashSHA256, "HCL report: SEV-SNP, REPORT_DATA = SHA-256(runtime data)")
	rep, err := abi.ReportToProto(hcl.HWReport)
	if !r.add(err == nil, "SEV-SNP report parses") {
		return
	}
	chain := &spb.CertificateChain{}
	if c := pemBlocks(ev.Platform.VCEK); len(c) == 1 {
		chain.VcekCert = c[0].Raw
	}
	for _, c := range pemBlocks(ev.Platform.Chain) {
		if strings.HasPrefix(c.Subject.CommonName, "ARK-") {
			chain.ArkCert = c.Raw
		} else {
			chain.AskCert = c.Raw
		}
	}
	opts := snpverify.DefaultOptions()
	opts.DisableCertFetching = !exp.FetchCerts
	if !exp.Now.IsZero() {
		opts.Now = exp.Now
	}
	err = snpverify.SnpAttestation(&spb.Attestation{Report: rep, CertificateChain: chain}, opts)
	r.add(err == nil, "SEV-SNP report signed by the chip's VCEK, chained to AMD's root%s", errSuffix(err))
	pol, err := abi.ParseSnpPolicy(rep.GetPolicy())
	r.add(err == nil && !pol.Debug, "guest policy: debugging off")
	r.add(rep.GetVmpl() == 0, "report from VMPL0 (the paravisor), VMPL %d", rep.GetVmpl())
	rd := sha256.Sum256(hcl.RuntimeData)
	r.add(bytes.Equal(rep.GetReportData()[:32], rd[:]), "REPORT_DATA covers the runtime data")
	meas := hex.EncodeToString(rep.GetMeasurement())
	if len(exp.SNPMeasurements) == 0 {
		r.note("warn", "launch measurement %s not pinned (the paravisor's firmware; pin with --snp-measurement)", meas)
	} else {
		ok := false
		for _, m := range exp.SNPMeasurements {
			ok = ok || strings.EqualFold(m, meas)
		}
		r.add(ok, "launch measurement %s is an accepted one", meas)
	}
	var rt attest.RuntimeData
	if !r.add(json.Unmarshal(hcl.RuntimeData, &rt) == nil, "runtime data parses") {
		return
	}
	akKey, _ := tpm2.Pub(*akPub)
	akRSA, _ := akKey.(*rsa.PublicKey)
	match := false
	for _, k := range rt.Keys {
		if k.Kid != "HCLAkPub" || k.Kty != "RSA" || akRSA == nil {
			continue
		}
		n, err1 := base64.RawURLEncoding.DecodeString(strings.TrimRight(k.N, "="))
		e, err2 := base64.RawURLEncoding.DecodeString(strings.TrimRight(k.E, "="))
		if err1 == nil && err2 == nil {
			match = new(big.Int).SetBytes(n).Cmp(akRSA.N) == 0 && new(big.Int).SetBytes(e).Int64() == int64(akRSA.E)
		}
	}
	r.add(match, "runtime data's HCLAkPub is the key that signed the quote")
	if len(rt.VMConfiguration) > 0 {
		keys := make([]string, 0, len(rt.VMConfiguration))
		for k := range rt.VMConfiguration {
			if k != "vmUniqueId" && k != "root-cert-thumbprint" {
				keys = append(keys, fmt.Sprintf("%s=%v", k, rt.VMConfiguration[k]))
			}
		}
		sort.Strings(keys)
		r.note("info", "VM configuration (from the paravisor): %s", strings.Join(keys, " "))
	}
	want := hex.EncodeToString(attest.UserData(exp.Nonce))
	if ev.Platform.UserData == "" {
		r.note("warn", "platform report not refreshed with the nonce (the quote is fresh; the report may be older)")
	} else {
		r.add(strings.EqualFold(rt.UserData, want) && strings.EqualFold(ev.Platform.UserData, want),
			"platform report is fresh: its user data is SHA-256(nonce)")
	}
	if len(ev.AK.Cert) > 0 {
		var der asn1.RawValue
		if _, err := asn1.Unmarshal(ev.AK.Cert, &der); err != nil {
			der.FullBytes = ev.AK.Cert
		}
		if c, err := x509.ParseCertificate(der.FullBytes); err == nil {
			same := false
			if p, ok := c.PublicKey.(*rsa.PublicKey); ok && akRSA != nil {
				same = p.Equal(akRSA)
			}
			r.note("info", "AK certificate from %q (subject %q), same key: %v (issuer not checked)",
				c.Issuer.CommonName, c.Subject.CommonName, same)
		}
	}
}

func errSuffix(err error) string {
	if err == nil {
		return ""
	}
	return ": " + err.Error()
}

func verifyReceiptKey(r *Result, ev *attest.Evidence, akPub *tpm2.TPMTPublic, qd, value []byte) {
	rk, err := tpm2.Unmarshal[tpm2.TPMTPublic](ev.ReceiptKey.Public)
	if !r.add(err == nil, "receipt key public area parses") {
		return
	}
	ca, err := tpm2.Unmarshal[tpm2.TPMSAttest](ev.ReceiptKey.Certify.Attest)
	if !r.add(err == nil && ca.Type == tpm2.TPMSTAttestCertify, "receipt key certification parses") {
		return
	}
	r.add(VerifySignature(akPub, ev.ReceiptKey.Certify.Attest, ev.ReceiptKey.Certify.Signature) == nil,
		"receipt key certification is signed by the attestation key")
	r.add(bytes.Equal(ca.ExtraData.Buffer, qd), "receipt key certification covers SHA-256(nonce)")
	name, err1 := tpm2.ObjectName(rk)
	ci, err2 := ca.Attested.Certify()
	r.add(err1 == nil && err2 == nil && bytes.Equal(ci.Name.Buffer, name.Buffer), "certified name is the receipt key's")
	a := rk.ObjectAttributes
	r.add(a.FixedTPM && a.FixedParent && a.SensitiveDataOrigin && a.SignEncrypt && !a.Restricted && !a.UserWithAuth,
		"receipt key: made in the TPM, cannot leave it, signs only through its policy")
	pol, err := attest.ReceiptPolicy(ev.PCR, value)
	r.add(err == nil && bytes.Equal(rk.AuthPolicy.Buffer, pol), "receipt key policy: signs only while PCR %d holds the measured value", ev.PCR)
	key, err := tpm2.Pub(*rk)
	if k, ok := key.(*ecdsa.PublicKey); err == nil && ok {
		r.ReceiptKey = k
		r.KeyName = name.Buffer
	}
}

func verifyExpectations(r *Result, ev *attest.Evidence, exp Expect) {
	events := map[string]attest.Event{}
	for _, e := range ev.Events {
		events[e.Name] = e
	}
	man, src := exp.Manifest, "the given manifest"
	if man == nil {
		man, src = ev.Build, "the served manifest"
	}
	if man == nil {
		r.note("warn", "no build manifest: the model digest %s is not compared with one", events["model"].SHA256)
	} else {
		ms := sha256.Sum256(man)
		r.add(!events["manifest"].Absent && events["manifest"].SHA256 == hex.EncodeToString(ms[:]),
			"measured build manifest is %s", src)
		var m struct {
			Model struct {
				SHA256 string `json:"sha256"`
			} `json:"model"`
			Reference struct {
				Platform     string `json:"platform"`
				EngineSHA256 string `json:"engine_sha256"`
			} `json:"reference"`
		}
		if r.add(json.Unmarshal(man, &m) == nil, "build manifest parses") {
			r.add(m.Model.SHA256 != "" && events["model"].SHA256 == m.Model.SHA256,
				"measured model %s is the manifest's model %s", short(events["model"].SHA256), short(m.Model.SHA256))
			if exp.EngineSHA256 == "" && m.Reference.EngineSHA256 != "" && m.Reference.Platform == "linux/"+ev.Arch {
				r.add(events["engine"].SHA256 == m.Reference.EngineSHA256, "measured engine is the one the manifest's reference was recorded with")
			}
		}
	}
	if exp.EngineSHA256 != "" {
		r.add(strings.EqualFold(events["engine"].SHA256, exp.EngineSHA256), "measured engine is the expected one")
	}
	if exp.ServerSHA256 != "" {
		r.add(strings.EqualFold(events["server"].SHA256, exp.ServerSHA256), "measured server is the expected one")
	}
	names := make([]string, 0, len(events))
	for n := range events {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		r.note("info", "measured %-8s %s %s", n, events[n].SHA256, events[n].Path)
	}
}

func short(h string) string {
	if len(h) > 16 {
		return h[:16] + "…"
	}
	return h
}

// VerifyReceipt checks a receipt against a verified attestation result: the
// receipt key's signature, the state it names, and, where given, the request
// bytes and the answer's text.
func VerifyReceipt(rc *attest.Receipt, res *Result, request []byte, content *string) *Result {
	r := &Result{}
	if !r.add(res.ReceiptKey != nil, "attestation has a verified receipt key") {
		return r
	}
	sig, err := tpm2.Unmarshal[tpm2.TPMTSignature](rc.Signature)
	ok := false
	if err == nil {
		if s, err := sig.Signature.ECDSA(); err == nil && s.Hash == tpm2.TPMAlgSHA256 {
			h := sha256.Sum256(rc.Body)
			ok = ecdsa.Verify(res.ReceiptKey, h[:], new(big.Int).SetBytes(s.SignatureR.Buffer), new(big.Int).SetBytes(s.SignatureS.Buffer))
		}
	}
	r.add(ok, "receipt is signed by the attested receipt key")
	var b attest.ReceiptBody
	if !r.add(json.Unmarshal(rc.Body, &b) == nil && b.Schema == attest.ReceiptSchema, "receipt body parses (%s)", b.Schema) {
		return r
	}
	r.add(b.KeyName == hex.EncodeToString(res.KeyName), "receipt names the attested key")
	r.add(b.PCRValue == hex.EncodeToString(res.PCRValue), "receipt names the attested PCR value")
	r.add(b.ModelSHA256 == res.ModelSHA256, "receipt names the attested model %s", short(b.ModelSHA256))
	if request != nil {
		h := sha256.Sum256(request)
		r.add(b.RequestSHA256 == hex.EncodeToString(h[:]), "receipt covers the request bytes sent")
	}
	if content != nil {
		h := sha256.Sum256([]byte(*content))
		r.add(b.ResponseSHA256 == hex.EncodeToString(h[:]), "receipt covers the answer text received")
	}
	r.note("info", "receipt: id %s, model %s, mode %s, %d prompt + %d completion tokens, finish %s",
		b.ID, b.Model, b.Mode, b.PromptTokens, b.CompletionTokens, b.FinishReason)
	return r
}
