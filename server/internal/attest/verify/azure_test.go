package verify

// Evidence recorded from a real Azure confidential VM (Standard_DC2as_v5,
// AMD SEV-SNP, westus) running the qwen3-0.6b server image with
// TIE_ATTEST=1 TIE_RECEIPTS=1: the AMD chain, the HCL report, the vTPM
// quote and the receipt are checked offline (the VCEK came with the
// evidence). The tampered file is the same image with one bit of the model
// file flipped.

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

const azureMeasurement = "6587d41e46995d71808f7d92d859e0ed093bea3c55a342c866a20cd1a213ae4e20241bdbc44d5255222da65cce1c7f48"

// recorded 2026-12-08; certificates are checked as of then
var recorded = time.Date(2026, 12, 8, 20, 42, 0, 0, time.UTC)

func load(t *testing.T, name string) (*attest.Evidence, []byte) {
	t.Helper()
	raw, err := os.ReadFile("testdata/" + name + "-evidence.json")
	if err != nil {
		t.Fatal(err)
	}
	var ev attest.Evidence
	if err := json.Unmarshal(raw, &ev); err != nil {
		t.Fatal(err)
	}
	n, _ := os.ReadFile("testdata/" + name + "-nonce.hex")
	nonce, err := hex.DecodeString(strings.TrimSpace(string(n)))
	if err != nil {
		t.Fatal(err)
	}
	return &ev, nonce
}

func manifest(t *testing.T) []byte {
	b, err := os.ReadFile("testdata/qwen3-0.6b-BUILD.JSON")
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func failedChecks(r *Result) []string {
	var out []string
	for _, c := range r.Checks {
		if c.Status == "FAIL" {
			out = append(out, c.What)
		}
	}
	return out
}

func mustFail(t *testing.T, r *Result, substr string) {
	t.Helper()
	for _, f := range failedChecks(r) {
		if strings.Contains(f, substr) {
			return
		}
	}
	t.Fatalf("want a failed check containing %q, failed: %q", substr, failedChecks(r))
}

func TestAzureEvidence(t *testing.T) {
	ev, nonce := load(t, "azure-snp")
	exp := Expect{Nonce: nonce, Manifest: manifest(t), SNPMeasurements: []string{azureMeasurement}, Now: recorded}
	res := Verify(ev, exp)
	if !res.OK() {
		t.Fatalf("failed: %q", failedChecks(res))
	}

	ans, _ := os.ReadFile("testdata/azure-snp-answer.json")
	req, _ := os.ReadFile("testdata/azure-snp-request.json")
	var a struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
		Receipt *attest.Receipt `json:"tie_receipt"`
	}
	if err := json.Unmarshal(ans, &a); err != nil || a.Receipt == nil {
		t.Fatalf("answer: %v", err)
	}
	text := a.Choices[0].Message.Content
	if rr := VerifyReceipt(a.Receipt, res, req, &text); !rr.OK() {
		t.Fatalf("receipt: %q", failedChecks(rr))
	}
	other := text + " "
	mustFail(t, VerifyReceipt(a.Receipt, res, req, &other), "answer text")
}

func TestAzureTamperedModel(t *testing.T) {
	ev, nonce := load(t, "azure-snp-tampered")
	res := Verify(ev, Expect{Nonce: nonce, Manifest: manifest(t), SNPMeasurements: []string{azureMeasurement}, Now: recorded})
	mustFail(t, res, "is the manifest's model")
	if n := len(failedChecks(res)); n != 1 {
		t.Fatalf("want only the model check to fail, failed: %q", failedChecks(res))
	}
	// claiming the genuine model's digest breaks the replay
	ev.Events[3].SHA256 = "14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796"
	mustFail(t, Verify(ev, Expect{Nonce: nonce, Manifest: manifest(t), Now: recorded}), "replay")
}

func TestAzureForgeries(t *testing.T) {
	exp := func(nonce []byte) Expect {
		return Expect{Nonce: nonce, Manifest: manifest(t), SNPMeasurements: []string{azureMeasurement}, Now: recorded}
	}
	ev, nonce := load(t, "azure-snp")
	// a byte of the SNP report (its measurement) changed
	ev.Platform.HCLReport[32+0x90] ^= 1
	mustFail(t, Verify(ev, exp(nonce)), "signed by the chip's VCEK")

	// the runtime data (which names the attestation key) changed
	ev, nonce = load(t, "azure-snp")
	i := strings.Index(string(ev.Platform.HCLReport), `"HCLAkPub"`)
	ev.Platform.HCLReport[i+2] ^= 0x20
	mustFail(t, Verify(ev, exp(nonce)), "REPORT_DATA covers the runtime data")

	// an old answer replayed to a new nonce
	ev, _ = load(t, "azure-snp")
	other := make([]byte, 32)
	r := Verify(ev, exp(other))
	mustFail(t, r, "quote covers SHA-256(nonce)")
	mustFail(t, r, "platform report is fresh")

	// another launch measurement pinned
	ev, nonce = load(t, "azure-snp")
	e := exp(nonce)
	e.SNPMeasurements = []string{strings.Repeat("00", 48)}
	mustFail(t, Verify(ev, e), "accepted one")

	// another manifest expected
	ev, nonce = load(t, "azure-snp")
	e = exp(nonce)
	e.Manifest = append(manifest(t), ' ')
	mustFail(t, Verify(ev, e), "measured build manifest")

	// the AMD chain without the VCEK, fetching off
	ev, nonce = load(t, "azure-snp")
	ev.Platform.VCEK = ""
	mustFail(t, Verify(ev, exp(nonce)), "signed by the chip's VCEK")
}
