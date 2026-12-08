package attest

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"strings"
	"testing"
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

func TestReceiptPolicyDiffers(t *testing.T) {
	a, _ := ReceiptPolicy(15, make([]byte, 32))
	v := make([]byte, 32)
	v[0] = 1
	b, _ := ReceiptPolicy(15, v)
	c, _ := ReceiptPolicy(14, v)
	if len(a) != 32 || hex.EncodeToString(a) == hex.EncodeToString(b) || hex.EncodeToString(b) == hex.EncodeToString(c) {
		t.Fatal("policy does not depend on the PCR and its value")
	}
}
