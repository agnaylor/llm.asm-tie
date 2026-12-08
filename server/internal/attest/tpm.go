package attest

// The server side: measure files into a PCR, quote, certify the receipt key,
// sign receipts. Every key operation is a TPM command (go-tpm marshals
// them); nothing here computes a signature.

import (
	"crypto/sha256"
	"encoding/asn1"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"sync"

	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"
)

// Azure confidential VMs: the vTPM's attestation key (made by the paravisor),
// its certificate, the HCL report and the index whose write refreshes it
// with 64 bytes of user data.
const (
	AzureAKHandle      = 0x81000003
	AzureAKCertIndex   = 0x01C101D0
	AzureReportIndex   = 0x01400001
	AzureUserDataIndex = 0x01400002
)

// QuotedPCRs besides the measurement PCR: the boot chain (firmware, boot
// loader, secure boot state), reported so a verifier can pin the guest OS.
var QuotedPCRs = []int{0, 1, 2, 3, 4, 5, 6, 7}

// File is one thing to measure, in event order. Optional: a missing file
// is recorded as absent; otherwise a missing file is an error.
type File struct {
	Name     string
	Path     string
	Optional bool
}

// Options for Open.
type Options struct {
	PCR      int    // 8..15: not resettable, extendable from locality 0
	Files    []File // measured in this order
	Receipts bool   // create the receipt key
	Arch     string // runtime.GOARCH of the server, reported
	Mode     string // the engine's prompt mode, reported
	// Platform, when set, returns the VCEK and its chain (PEM) for an Azure
	// SEV-SNP report; called once at Open. nil or an error: the evidence
	// carries none and the verifier fetches them from AMD.
	PlatformCerts func() (vcek, chain string, err error)
	// AllowNoAzure: a TPM without Azure's attestation key (a simulator, a
	// non-confidential VM): an AK is created in the endorsement hierarchy.
	// Its evidence has no platform report and proves nothing about hardware.
	AllowNoAzure bool
}

// Device is an open TPM with TIE's measurements recorded.
type Device struct {
	mu     sync.Mutex
	t      transport.TPMCloser
	opt    Options
	base   []byte
	value  []byte
	events []Event

	ak       tpm2.NamedHandle
	akPub    tpm2.TPMTPublic
	akHandle string
	akCert   []byte
	akFlush  bool

	azure       bool
	vcek, chain string

	srk     tpm2.TPMHandle
	rk      tpm2.NamedHandle
	rkPub   tpm2.TPMTPublic
	haveKey bool
}

func pcrSelection(pcrs ...int) tpm2.TPMLPCRSelection {
	u := make([]uint, len(pcrs))
	for i, p := range pcrs {
		u[i] = uint(p)
	}
	return tpm2.TPMLPCRSelection{PCRSelections: []tpm2.TPMSPCRSelection{
		{Hash: tpm2.TPMAlgSHA256, PCRSelect: tpm2.PCClientCompatible.PCRs(u...)},
	}}
}

// ReceiptPolicy is the receipt key's authPolicy: TPM2_PolicyPCR over the
// measurement PCR holding value. The key signs only while the PCR holds the
// value TIE's measurements left in it.
func ReceiptPolicy(pcr int, value []byte) ([]byte, error) {
	calc, err := tpm2.NewPolicyCalculator(tpm2.TPMAlgSHA256)
	if err != nil {
		return nil, err
	}
	d := sha256.Sum256(value)
	if err := (tpm2.PolicyPCR{PcrDigest: tpm2.TPM2BDigest{Buffer: d[:]}, Pcrs: pcrSelection(pcr)}).Update(calc); err != nil {
		return nil, err
	}
	return calc.Hash().Digest, nil
}

func hashFile(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return nil, err
	}
	return h.Sum(nil), nil
}

func readPCR(t transport.TPM, pcr int) ([]byte, error) {
	r, err := tpm2.PCRRead{PCRSelectionIn: pcrSelection(pcr)}.Execute(t)
	if err != nil {
		return nil, err
	}
	if len(r.PCRValues.Digests) != 1 {
		return nil, fmt.Errorf("PCR %d: no SHA-256 value (is the SHA-256 bank allocated?)", pcr)
	}
	return r.PCRValues.Digests[0].Buffer, nil
}

// Open measures the files into the PCR and prepares the keys. t is closed
// by Close (also when Open fails).
func Open(t transport.TPMCloser, opt Options) (d *Device, err error) {
	if opt.PCR < 8 || opt.PCR > 15 {
		t.Close()
		return nil, fmt.Errorf("PCR %d: use 8..15 (not resettable by software)", opt.PCR)
	}
	dev := &Device{t: t, opt: opt}
	d = dev
	defer func() {
		if err != nil {
			dev.Close()
			d = nil
		}
	}()
	digests := make([][]byte, 0, len(opt.Files))
	for _, f := range opt.Files {
		h, err := hashFile(f.Path)
		ev := Event{Name: f.Name, Path: f.Path}
		switch {
		case err == nil:
		case errors.Is(err, os.ErrNotExist) && f.Optional:
			e := sha256.Sum256(nil)
			h, ev.Absent = e[:], true
		default:
			return nil, fmt.Errorf("measure %s: %v", f.Name, err)
		}
		ev.SHA256 = hex.EncodeToString(h)
		d.events = append(d.events, ev)
		digests = append(digests, h)
	}
	if err := CheckEventNames(d.events); err != nil {
		return nil, err
	}
	if d.base, err = readPCR(t, opt.PCR); err != nil {
		return nil, err
	}
	for i, h := range digests {
		_, err := tpm2.PCRExtend{
			PCRHandle: tpm2.AuthHandle{Handle: tpm2.TPMHandle(opt.PCR), Auth: tpm2.PasswordAuth(nil)},
			Digests:   tpm2.TPMLDigestValues{Digests: []tpm2.TPMTHA{{HashAlg: tpm2.TPMAlgSHA256, Digest: h}}},
		}.Execute(t)
		if err != nil {
			return nil, fmt.Errorf("extend PCR %d with %s: %v", opt.PCR, d.events[i].Name, err)
		}
	}
	if d.value, err = readPCR(t, opt.PCR); err != nil {
		return nil, err
	}
	want, err := Replay(d.base, d.events)
	if err != nil {
		return nil, err
	}
	if hex.EncodeToString(want) != hex.EncodeToString(d.value) {
		return nil, fmt.Errorf("PCR %d changed while TIE measured: something else extends it", opt.PCR)
	}
	if err := d.openAK(); err != nil {
		return nil, err
	}
	if opt.Receipts {
		if err := d.createReceiptKey(); err != nil {
			return nil, fmt.Errorf("receipt key: %v", err)
		}
	}
	if d.azure && opt.PlatformCerts != nil {
		d.vcek, d.chain, _ = opt.PlatformCerts()
	}
	return d, nil
}

func (d *Device) openAK() error {
	r, err := tpm2.ReadPublic{ObjectHandle: tpm2.TPMHandle(AzureAKHandle)}.Execute(d.t)
	if err == nil {
		if _, err := (tpm2.NVReadPublic{NVIndex: tpm2.TPMHandle(AzureReportIndex)}).Execute(d.t); err == nil {
			pub, err := r.OutPublic.Contents()
			if err != nil {
				return err
			}
			if !pub.ObjectAttributes.Restricted || !pub.ObjectAttributes.SignEncrypt || !pub.ObjectAttributes.FixedTPM {
				return errors.New("the key at 0x81000003 is not a restricted signing key")
			}
			d.ak = tpm2.NamedHandle{Handle: tpm2.TPMHandle(AzureAKHandle), Name: r.Name}
			d.akPub = *pub
			d.akHandle = "0x81000003"
			d.azure = true
			if c, err := nvRead(d.t, AzureAKCertIndex); err == nil {
				d.akCert = firstDER(c) // the index is larger than the certificate
			}
			return nil
		}
	}
	if !d.opt.AllowNoAzure {
		return errors.New("no Azure confidential VM attestation key (0x81000003) or HCL report (NV 0x01400001) in this TPM")
	}
	cp, err := tpm2.CreatePrimary{
		PrimaryHandle: tpm2.TPMRHEndorsement,
		InPublic:      tpm2.New2B(akTemplate),
	}.Execute(d.t)
	if err != nil {
		return fmt.Errorf("create attestation key: %v", err)
	}
	pub, err := cp.OutPublic.Contents()
	if err != nil {
		return err
	}
	d.ak = tpm2.NamedHandle{Handle: cp.ObjectHandle, Name: cp.Name}
	d.akPub = *pub
	d.akFlush = true
	return nil
}

// akTemplate: RSA-2048 restricted signing key (RSASSA, SHA-256), the usual
// attestation key shape, for TPMs without Azure's.
var akTemplate = tpm2.TPMTPublic{
	Type:    tpm2.TPMAlgRSA,
	NameAlg: tpm2.TPMAlgSHA256,
	ObjectAttributes: tpm2.TPMAObject{
		FixedTPM: true, FixedParent: true, SensitiveDataOrigin: true, UserWithAuth: true,
		NoDA: true, Restricted: true, SignEncrypt: true,
	},
	Parameters: tpm2.NewTPMUPublicParms(tpm2.TPMAlgRSA, &tpm2.TPMSRSAParms{
		Symmetric: tpm2.TPMTSymDefObject{Algorithm: tpm2.TPMAlgNull},
		Scheme: tpm2.TPMTRSAScheme{
			Scheme:  tpm2.TPMAlgRSASSA,
			Details: tpm2.NewTPMUAsymScheme(tpm2.TPMAlgRSASSA, &tpm2.TPMSSigSchemeRSASSA{HashAlg: tpm2.TPMAlgSHA256}),
		},
		KeyBits: 2048,
	}),
	Unique: tpm2.NewTPMUPublicID(tpm2.TPMAlgRSA, &tpm2.TPM2BPublicKeyRSA{Buffer: make([]byte, 256)}),
}

// receiptTemplate: ECDSA P-256 signing key, usable only through its policy
// (userWithAuth clear), certifiable with its empty auth value (adminWithPolicy
// clear), never leaving this TPM.
func receiptTemplate(policy []byte) tpm2.TPMTPublic {
	return tpm2.TPMTPublic{
		Type:    tpm2.TPMAlgECC,
		NameAlg: tpm2.TPMAlgSHA256,
		ObjectAttributes: tpm2.TPMAObject{
			FixedTPM: true, FixedParent: true, SensitiveDataOrigin: true, NoDA: true, SignEncrypt: true,
		},
		AuthPolicy: tpm2.TPM2BDigest{Buffer: policy},
		Parameters: tpm2.NewTPMUPublicParms(tpm2.TPMAlgECC, &tpm2.TPMSECCParms{
			Symmetric: tpm2.TPMTSymDefObject{Algorithm: tpm2.TPMAlgNull},
			Scheme: tpm2.TPMTECCScheme{
				Scheme:  tpm2.TPMAlgECDSA,
				Details: tpm2.NewTPMUAsymScheme(tpm2.TPMAlgECDSA, &tpm2.TPMSSigSchemeECDSA{HashAlg: tpm2.TPMAlgSHA256}),
			},
			CurveID: tpm2.TPMECCNistP256,
			KDF:     tpm2.TPMTKDFScheme{Scheme: tpm2.TPMAlgNull},
		}),
		Unique: tpm2.NewTPMUPublicID(tpm2.TPMAlgECC, &tpm2.TPMSECCPoint{}),
	}
}

func (d *Device) createReceiptKey() error {
	policy, err := ReceiptPolicy(d.opt.PCR, d.value)
	if err != nil {
		return err
	}
	srk, err := tpm2.CreatePrimary{PrimaryHandle: tpm2.TPMRHOwner, InPublic: tpm2.New2B(tpm2.ECCSRKTemplate)}.Execute(d.t)
	if err != nil {
		return fmt.Errorf("storage key: %v", err)
	}
	d.srk = srk.ObjectHandle
	parent := tpm2.AuthHandle{Handle: srk.ObjectHandle, Name: srk.Name, Auth: tpm2.PasswordAuth(nil)}
	c, err := tpm2.Create{ParentHandle: parent, InPublic: tpm2.New2B(receiptTemplate(policy))}.Execute(d.t)
	if err != nil {
		return err
	}
	l, err := tpm2.Load{ParentHandle: parent, InPrivate: c.OutPrivate, InPublic: c.OutPublic}.Execute(d.t)
	if err != nil {
		return err
	}
	// the storage key is not needed once the receipt key is loaded; vTPMs
	// have few object slots (Azure: 3, the attestation key takes one)
	tpm2.FlushContext{FlushHandle: d.srk}.Execute(d.t)
	d.srk = 0
	pub, err := c.OutPublic.Contents()
	if err != nil {
		return err
	}
	d.rk = tpm2.NamedHandle{Handle: l.ObjectHandle, Name: l.Name}
	d.rkPub = *pub
	d.haveKey = true
	return nil
}

// Close flushes the keys TIE made and closes the TPM.
func (d *Device) Close() error {
	if d.haveKey {
		tpm2.FlushContext{FlushHandle: d.rk.Handle}.Execute(d.t)
	}
	if d.srk != 0 {
		tpm2.FlushContext{FlushHandle: d.srk}.Execute(d.t)
	}
	if d.akFlush {
		tpm2.FlushContext{FlushHandle: d.ak.Handle}.Execute(d.t)
	}
	return d.t.Close()
}

// Events, PCR value and receipt key name: what receipts state.
func (d *Device) Events() []Event  { return append([]Event(nil), d.events...) }
func (d *Device) PCRValue() []byte { return append([]byte(nil), d.value...) }
func (d *Device) Base() []byte     { return append([]byte(nil), d.base...) }
func (d *Device) Receipts() bool   { return d.haveKey }
func (d *Device) KeyName() []byte  { return append([]byte(nil), d.rk.Name.Buffer...) }

// ModelSHA256 is the model event's digest.
func (d *Device) ModelSHA256() string {
	for _, e := range d.events {
		if e.Name == "model" {
			return e.SHA256
		}
	}
	return ""
}

// firstDER is the first DER element of b (b itself if it does not parse).
func firstDER(b []byte) []byte {
	var v asn1.RawValue
	if _, err := asn1.Unmarshal(b, &v); err != nil {
		return b
	}
	return v.FullBytes
}

func nvRead(t transport.TPM, index uint32) ([]byte, error) {
	rp, err := tpm2.NVReadPublic{NVIndex: tpm2.TPMHandle(index)}.Execute(t)
	if err != nil {
		return nil, err
	}
	pub, err := rp.NVPublic.Contents()
	if err != nil {
		return nil, err
	}
	// the index's own (empty) auth, else the owner's: Azure's HCL report
	// index takes only the owner's
	auths := []tpm2.AuthHandle{
		{Handle: tpm2.TPMHandle(index), Name: rp.NVName, Auth: tpm2.PasswordAuth(nil)},
		{Handle: tpm2.TPMRHOwner, Auth: tpm2.PasswordAuth(nil)},
	}
	var first error
	for _, auth := range auths {
		out := make([]byte, 0, pub.DataSize)
		for off := 0; off < int(pub.DataSize); {
			n := min(512, int(pub.DataSize)-off)
			r, err := tpm2.NVRead{
				AuthHandle: auth,
				NVIndex:    tpm2.NamedHandle{Handle: tpm2.TPMHandle(index), Name: rp.NVName},
				Size:       uint16(n),
				Offset:     uint16(off),
			}.Execute(t)
			if err != nil {
				out, err = nil, fmt.Errorf("NV 0x%08x at %d: %v", index, off, err)
				if first == nil {
					first = err
				}
				break
			}
			out = append(out, r.Data.Buffer...)
			off += n
		}
		if out != nil {
			return out, nil
		}
	}
	return nil, first
}

// nvWrite writes data at offset 0, with the index's own auth or, failing
// that, the owner's (both empty on an Azure CVM). A missing index is first
// defined by the owner with data's size (Azure's user-data index is the
// guest's to define).
func nvWrite(t transport.TPM, index uint32, data []byte) error {
	rp, err := tpm2.NVReadPublic{NVIndex: tpm2.TPMHandle(index)}.Execute(t)
	if err != nil {
		_, err = tpm2.NVDefineSpace{
			AuthHandle: tpm2.AuthHandle{Handle: tpm2.TPMRHOwner, Auth: tpm2.PasswordAuth(nil)},
			PublicInfo: tpm2.New2B(tpm2.TPMSNVPublic{
				NVIndex: tpm2.TPMHandle(index),
				NameAlg: tpm2.TPMAlgSHA256,
				Attributes: tpm2.TPMANV{
					OwnerWrite: true, OwnerRead: true, AuthWrite: true, AuthRead: true, NoDA: true,
					NT: tpm2.TPMNTOrdinary,
				},
				DataSize: uint16(len(data)),
			}),
		}.Execute(t)
		if err != nil {
			return fmt.Errorf("define NV 0x%08x: %v", index, err)
		}
		if rp, err = (tpm2.NVReadPublic{NVIndex: tpm2.TPMHandle(index)}).Execute(t); err != nil {
			return err
		}
	}
	nv := tpm2.NamedHandle{Handle: tpm2.TPMHandle(index), Name: rp.NVName}
	data2b := tpm2.TPM2BMaxNVBuffer{Buffer: data}
	_, err = tpm2.NVWrite{
		AuthHandle: tpm2.AuthHandle{Handle: tpm2.TPMHandle(index), Name: rp.NVName, Auth: tpm2.PasswordAuth(nil)},
		NVIndex:    nv, Data: data2b,
	}.Execute(t)
	if err == nil {
		return nil
	}
	_, err2 := tpm2.NVWrite{
		AuthHandle: tpm2.AuthHandle{Handle: tpm2.TPMRHOwner, Auth: tpm2.PasswordAuth(nil)},
		NVIndex:    nv, Data: data2b,
	}.Execute(t)
	if err2 != nil {
		return fmt.Errorf("index auth: %v; owner auth: %v", err, err2)
	}
	return nil
}

// Evidence answers one attestation request.
func (d *Device) Evidence(nonce []byte, build []byte) (*Evidence, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	qd := QualifyingData(nonce)
	ev := &Evidence{
		Schema: Schema, Nonce: hex.EncodeToString(nonce), Arch: d.opt.Arch, Mode: d.opt.Mode,
		PCR: d.opt.PCR, PCRBase: hex.EncodeToString(d.base), Events: d.Events(), PCRs: map[string]string{},
		AK: Key{Public: tpm2.Marshal(&d.akPub), Handle: d.akHandle, Cert: d.akCert},
	}
	if len(build) > 0 {
		ev.Build = build
	}
	if d.azure {
		p := &Platform{Type: "azure-sev-snp", VCEK: d.vcek, Chain: d.chain}
		if err := nvWrite(d.t, AzureUserDataIndex, UserData(nonce)); err == nil {
			p.UserData = hex.EncodeToString(UserData(nonce))
		} else {
			p.UserDataError = err.Error()
		}
		rep, err := nvRead(d.t, AzureReportIndex)
		if err != nil {
			return nil, fmt.Errorf("HCL report: %v", err)
		}
		p.HCLReport = rep
		ev.Platform = p
	}
	pcrs := append(append([]int(nil), QuotedPCRs...), d.opt.PCR)
	for _, p := range pcrs {
		v, err := readPCR(d.t, p)
		if err != nil {
			return nil, err
		}
		ev.PCRs[strconv.Itoa(p)] = hex.EncodeToString(v)
	}
	q, err := tpm2.Quote{
		SignHandle:     tpm2.AuthHandle{Handle: d.ak.Handle, Name: d.ak.Name, Auth: tpm2.PasswordAuth(nil)},
		QualifyingData: tpm2.TPM2BData{Buffer: qd},
		InScheme:       tpm2.TPMTSigScheme{Scheme: tpm2.TPMAlgNull},
		PCRSelect:      pcrSelection(pcrs...),
	}.Execute(d.t)
	if err != nil {
		return nil, fmt.Errorf("quote: %v", err)
	}
	ev.Quote = Signed{Attest: q.Quoted.Bytes(), Signature: tpm2.Marshal(&q.Signature)}
	if d.haveKey {
		c, err := tpm2.Certify{
			ObjectHandle:   tpm2.AuthHandle{Handle: d.rk.Handle, Name: d.rk.Name, Auth: tpm2.PasswordAuth(nil)},
			SignHandle:     tpm2.AuthHandle{Handle: d.ak.Handle, Name: d.ak.Name, Auth: tpm2.PasswordAuth(nil)},
			QualifyingData: tpm2.TPM2BData{Buffer: qd},
			InScheme:       tpm2.TPMTSigScheme{Scheme: tpm2.TPMAlgNull},
		}.Execute(d.t)
		if err != nil {
			return nil, fmt.Errorf("certify receipt key: %v", err)
		}
		ev.ReceiptKey = &ReceiptKey{
			Public:  tpm2.Marshal(&d.rkPub),
			Certify: Signed{Attest: c.CertifyInfo.Bytes(), Signature: tpm2.Marshal(&c.Signature)},
		}
	}
	return ev, nil
}

// Sign has the receipt key sign SHA-256(body). The TPM refuses unless the
// measurement PCR still holds TIE's value.
func (d *Device) Sign(body []byte) ([]byte, error) {
	if !d.haveKey {
		return nil, errors.New("no receipt key")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	digest := sha256.Sum256(body)
	pcr := d.opt.PCR
	sess := tpm2.Policy(tpm2.TPMAlgSHA256, 16, func(t transport.TPM, h tpm2.TPMISHPolicy, _ tpm2.TPM2BNonce) error {
		_, err := tpm2.PolicyPCR{PolicySession: h, Pcrs: pcrSelection(pcr)}.Execute(t)
		return err
	})
	r, err := tpm2.Sign{
		KeyHandle:  tpm2.AuthHandle{Handle: d.rk.Handle, Name: d.rk.Name, Auth: sess},
		Digest:     tpm2.TPM2BDigest{Buffer: digest[:]},
		InScheme:   tpm2.TPMTSigScheme{Scheme: tpm2.TPMAlgNull},
		Validation: tpm2.TPMTTKHashCheck{Tag: tpm2.TPMSTHashCheck, Hierarchy: tpm2.TPMRHNull},
	}.Execute(d.t)
	if err != nil {
		return nil, err
	}
	return tpm2.Marshal(&r.Signature), nil
}
