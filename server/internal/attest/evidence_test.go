package attest

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"encoding/binary"
	"encoding/hex"
	"math/big"
	"strings"
	"testing"
	"time"
)

func TestReplay(t *testing.T) {
	base := make([]byte, 32)
	a, b := sha256.Sum256([]byte("a")), sha256.Sum256([]byte("b"))
	got, err := Replay(base, []Event{{Name: "x", SHA256: hex.EncodeToString(a[:])}, {Name: "y", SHA256: hex.EncodeToString(b[:])}})
	if err != nil {
		t.Fatal(err)
	}
	s1 := sha256.Sum256(append(append([]byte(nil), base...), a[:]...))
	s2 := sha256.Sum256(append(s1[:], b[:]...))
	if hex.EncodeToString(got) != hex.EncodeToString(s2[:]) {
		t.Fatalf("replay %x, want %x", got, s2)
	}
	if _, err := Replay(base, []Event{{Name: "x", SHA256: "abcd"}}); err == nil {
		t.Fatal("short digest accepted")
	}
}

func TestCheckEventNames(t *testing.T) {
	ev := func(names ...string) []Event {
		out := make([]Event, len(names))
		for i, n := range names {
			out[i] = Event{Name: n}
		}
		return out
	}
	for _, ok := range [][]string{
		{"engine", "server", "manifest", "model"},
		{"engine", "server", "manifest", "model", "draft"},
		{"engine", "server", "manifest", "model", "kev"},
		{"engine", "server", "manifest", "model", "draft", "kev"},
		{"engine", "server", "manifest", "model", "tls"},
		{"engine", "server", "manifest", "model", "draft", "kev", "tls"},
	} {
		if err := CheckEventNames(ev(ok...)); err != nil {
			t.Errorf("%v: %v", ok, err)
		}
	}
	for _, bad := range [][]string{
		{"engine", "server", "model"},
		{"server", "engine", "manifest", "model"},
		{"engine", "server", "manifest", "model", "kev", "draft"},
		{"engine", "server", "manifest", "model", "model"},
		{"engine", "server", "manifest", "model", "draft", "draft"},
		{"engine", "server", "manifest", "model", "tls", "kev"},
	} {
		if err := CheckEventNames(ev(bad...)); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}
}

func hclReport(runtime string, declared uint32) []byte {
	b := make([]byte, hclHeaderSize+hclHWReportSize+hclReqDataHdr+len(runtime))
	binary.LittleEndian.PutUint32(b, hclSignature)
	rd := b[hclHeaderSize+hclHWReportSize:]
	binary.LittleEndian.PutUint32(rd[8:], HCLReportTypeSNP)
	binary.LittleEndian.PutUint32(rd[12:], HCLHashSHA256)
	binary.LittleEndian.PutUint32(rd[16:], declared)
	copy(rd[hclReqDataHdr:], runtime)
	return b
}

func TestParseHCLReport(t *testing.T) {
	r, err := ParseHCLReport(hclReport(`{"keys":[]}`, 11))
	if err != nil || string(r.RuntimeData) != `{"keys":[]}` || r.ReportType != HCLReportTypeSNP || len(r.HWReport) != 1184 {
		t.Fatalf("parse: %v %+v", err, r)
	}
	if _, err := ParseHCLReport(hclReport(`{}`, 3)); err == nil {
		t.Fatal("runtime data longer than the buffer accepted")
	}
	b := hclReport(`{}`, 2)
	b[0] = 'X'
	if _, err := ParseHCLReport(b); err == nil || !strings.Contains(err.Error(), "HCLA") {
		t.Fatalf("bad signature: %v", err)
	}
	if _, err := ParseHCLReport(b[:100]); err == nil {
		t.Fatal("short report accepted")
	}
}

func TestQualifyingData(t *testing.T) {
	n := []byte("nonce")
	if len(QualifyingData(n)) != 32 || len(UserData(n)) != 64 || string(UserData(n)[:32]) != string(QualifyingData(n)) {
		t.Fatal("sizes")
	}
}

// The tls digest covers the key, not the certificate: a renewal with the
// same key keeps it, another key changes it.
func TestTLSKeyDigest(t *testing.T) {
	k1, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	k2, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	cert := func(k *ecdsa.PrivateKey, serial int64) *x509.Certificate {
		tmpl := &x509.Certificate{SerialNumber: big.NewInt(serial), NotBefore: time.Now(), NotAfter: time.Now().Add(time.Hour)}
		der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &k.PublicKey, k)
		if err != nil {
			t.Fatal(err)
		}
		c, _ := x509.ParseCertificate(der)
		return c
	}
	a, b, c := TLSKeyDigest(cert(k1, 1)), TLSKeyDigest(cert(k1, 2)), TLSKeyDigest(cert(k2, 1))
	if len(a) != 32 || hex.EncodeToString(a) != hex.EncodeToString(b) || hex.EncodeToString(a) == hex.EncodeToString(c) {
		t.Fatal("digest does not follow the key")
	}
}
