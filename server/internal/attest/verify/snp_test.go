package verify

// The sev-snp path against go-sev-guest's test-only AMD signer: reports
// are made for whatever REPORT_DATA the server asks for and signed by a
// test VCEK or VLEK, so the server side (attest.OpenSNP) and the verifier
// meet end to end without hardware. Recordings from real guests are in
// cloud_test.go.

import (
	"crypto/sha256"
	"crypto/x509"
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/google/go-sev-guest/abi"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	test "github.com/google/go-sev-guest/testing"
	"github.com/google/go-sev-guest/verify/trust"
	"llm-asm/server/internal/attest"
)

var snpMeasurement = strings.Repeat("ab", 48)

type fakeSNP struct {
	signer *test.AmdSigner
	vlek   bool // sign with the VLEK (AWS)
	certs  bool // return the certificate table
	asked  [][64]byte
}

func (f *fakeSNP) quote(rd [64]byte) ([]byte, error) {
	f.asked = append(f.asked, rd)
	si := abi.SignerInfo{}
	if f.vlek {
		si.SigningKey = abi.VlekReportSigner
	}
	r := test.CreateRawReport(&test.TestReportOptions{ReportData: rd[:], SignerInfo: si, Version: 3, FMS: 0x00a00f11})
	binary.LittleEndian.PutUint64(r[0x08:0x10], abi.SnpPolicyToBytes(abi.SnpPolicy{SMT: true}))
	m, _ := hex.DecodeString(snpMeasurement)
	copy(r[0x90:0xC0], m)
	rep := r[:abi.ReportSize]
	R, S, err := f.signer.Sign(abi.SignedComponent(rep))
	if err != nil {
		return nil, err
	}
	if err := abi.SetSignature(R, S, rep); err != nil {
		return nil, err
	}
	out := append([]byte(nil), rep...)
	if f.certs {
		t, err := f.signer.CertTableBytes()
		if err != nil {
			return nil, err
		}
		out = append(out, t...)
	}
	return out, nil
}

func testSigner(t *testing.T) (*test.AmdSigner, map[string][]*trust.AMDRootCerts) {
	t.Helper()
	keys := test.DefaultAmdKeys()
	b := &test.AmdSignerBuilder{Keys: keys, ProductName: "Milan-B1", CSPID: "tie-test",
		ArkCreationTime: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC), AskCreationTime: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		AsvkCreationTime: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC), VcekCreationTime: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		VlekCreationTime: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
	s, err := b.TestOnlyCertChain()
	if err != nil {
		t.Fatal(err)
	}
	roots := map[string][]*trust.AMDRootCerts{"Milan": {{ProductLine: "Milan", Product: "Milan",
		ProductCerts: &trust.ProductCerts{Ask: s.Ask, Asvk: s.Asvk, Ark: s.Ark}}}}
	return s, roots
}

// snpManifest names the model "weights".
func snpManifest() string {
	h := sha256.Sum256([]byte("weights"))
	return `{"model":{"sha256":"` + hex.EncodeToString(h[:]) + `"}}`
}

func snpFiles(t *testing.T, model string) []attest.File {
	dir := t.TempDir()
	w := func(n, s string) string {
		p := filepath.Join(dir, n)
		os.WriteFile(p, []byte(s), 0o644)
		return p
	}
	return []attest.File{
		{Name: "engine", Path: w("asm-llm", "engine")},
		{Name: "server", Path: w("server", "server")},
		{Name: "manifest", Path: w("BUILD.JSON", snpManifest()), Optional: true},
		{Name: "model", Path: w("model.asmbin", model)},
		{Name: "tls", Path: "tls.crt", Digest: attest.TLSKeyDigest(&x509.Certificate{RawSubjectPublicKeyInfo: []byte("key")})},
	}
}

func TestSNPSim(t *testing.T) {
	signer, roots := testSigner(t)
	tlsKey := hex.EncodeToString(attest.TLSKeyDigest(&x509.Certificate{RawSubjectPublicKeyInfo: []byte("key")}))
	open := func(f *fakeSNP, model string) *attest.Device {
		d, err := attest.OpenSNP(f.quote, nil, attest.Options{Files: snpFiles(t, model), Arch: "amd64", Mode: "exact"})
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	nonce := []byte(strings.Repeat("n", 32))
	expect := func() Expect {
		return Expect{Nonce: nonce, roots: roots, Manifest: []byte(snpManifest()), SNPMeasurements: []string{snpMeasurement}, TLSKey: tlsKey,
			Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
	}

	for _, vlek := range []bool{false, true} {
		f := &fakeSNP{signer: signer, vlek: vlek, certs: true}
		d := open(f, "weights")
		ev, err := d.Evidence(nonce, nil)
		if err != nil {
			t.Fatal(err)
		}
		if ev.Platform.Type != "sev-snp" || ev.Quote != nil || ev.AK != nil || len(ev.Platform.Report) != abi.ReportSize {
			t.Fatalf("evidence: %+v", ev.Platform)
		}
		want := attest.SNPReportData(nonce, d.PCRValue())
		if got := f.asked[len(f.asked)-1]; got != want {
			t.Fatalf("report data %x, want %x", got, want)
		}
		if ev.Platform.VCEK == "" || (vlek && ev.Platform.VLEK == "") {
			t.Fatalf("vlek %v: certificates vcek %d vlek %d bytes", vlek, len(ev.Platform.VCEK), len(ev.Platform.VLEK))
		}
		res := Verify(ev, expect())
		if !res.OK() {
			t.Fatalf("vlek %v: failed: %q", vlek, failedChecks(res))
		}
		if !strings.Contains(strings.Join(checkTexts(res), "\n"), map[bool]string{false: "VCEK", true: "VLEK"}[vlek]) {
			t.Fatalf("signer not reported: %q", checkTexts(res))
		}
	}

	f := &fakeSNP{signer: signer, certs: true}
	ev, _ := open(f, "weights").Evidence(nonce, nil)

	t.Run("another nonce", func(t *testing.T) {
		e := expect()
		e.Nonce = []byte(strings.Repeat("m", 32))
		mustFail(t, Verify(ev, e), "REPORT_DATA starts with SHA-256(nonce)")
	})
	t.Run("forged model digest", func(t *testing.T) {
		e2 := *ev
		e2.Events = append([]attest.Event(nil), ev.Events...)
		e2.Events[3].SHA256 = strings.Repeat("00", 32)
		mustFail(t, Verify(&e2, expect()), "REPORT_DATA covers the measurements")
	})
	t.Run("another model", func(t *testing.T) {
		ev2, _ := open(&fakeSNP{signer: signer, certs: true}, "weightz").Evidence(nonce, nil)
		e := expect()
		e.Manifest = []byte(snpManifest())
		r := Verify(ev2, e)
		mustFail(t, r, "measured model")
		if n := len(failedChecks(r)); n != 1 {
			t.Fatalf("want exactly one failed check, got %q", failedChecks(r))
		}
	})
	t.Run("flipped report byte", func(t *testing.T) {
		e2 := *ev
		p := *ev.Platform
		p.Report = append([]byte(nil), ev.Platform.Report...)
		p.Report[0x90] ^= 1
		e2.Platform = &p
		mustFail(t, Verify(&e2, expect()), "signed by")
	})
	t.Run("non-zero base", func(t *testing.T) {
		e2 := *ev
		e2.PCRBase = strings.Repeat("11", 32)
		mustFail(t, Verify(&e2, expect()), "start from zero")
	})
	t.Run("launch measurement", func(t *testing.T) {
		e := expect()
		e.SNPMeasurements = []string{strings.Repeat("cd", 48)}
		mustFail(t, Verify(ev, e), "launch measurement")
	})
	t.Run("terminator key", func(t *testing.T) {
		e := expect()
		e.TLSKey = strings.Repeat("ee", 32)
		r := Verify(ev, e)
		mustFail(t, r, "measured TLS key")
		if n := len(failedChecks(r)); n != 1 {
			t.Fatalf("want exactly one failed check, got %q", failedChecks(r))
		}
	})
	t.Run("pinned PCR", func(t *testing.T) {
		e := expect()
		e.PCRs = map[int]string{0: strings.Repeat("00", 32)}
		mustFail(t, Verify(ev, e), "no TPM quote")
	})
	t.Run("AMD roots, not the served chain", func(t *testing.T) {
		e := expect()
		e.roots = nil
		mustFail(t, Verify(ev, e), "chained to AMD's root")
	})
	t.Run("VLEK missing", func(t *testing.T) {
		ev2, _ := open(&fakeSNP{signer: signer, vlek: true}, "weights").Evidence(nonce, nil)
		mustFail(t, Verify(ev2, expect()), "chained to AMD's root")
	})
	t.Run("fetch fills a missing VCEK", func(t *testing.T) {
		called := false
		fetch := func(*spb.Attestation) (*spb.CertificateChain, error) {
			called = true
			return &spb.CertificateChain{VcekCert: signer.Vcek.Raw, AskCert: signer.Ask.Raw, ArkCert: signer.Ark.Raw}, nil
		}
		g := &fakeSNP{signer: signer}
		d, err := attest.OpenSNP(g.quote, fetch, attest.Options{Files: snpFiles(t, "weights"), Arch: "amd64"})
		if err != nil {
			t.Fatal(err)
		}
		ev2, _ := d.Evidence(nonce, nil)
		if !called || ev2.Platform.VCEK == "" {
			t.Fatalf("fetch called %v, VCEK %q", called, ev2.Platform.VCEK)
		}
		if r := Verify(ev2, expect()); !r.OK() {
			t.Fatalf("failed: %q", failedChecks(r))
		}
	})
}

func checkTexts(r *Result) []string {
	var out []string
	for _, c := range r.Checks {
		out = append(out, c.What)
	}
	return out
}
