package verify

// Evidence recorded from a real Azure confidential VM (Standard_DC2as_v5,
// AMD SEV-SNP, westus) running the qwen3-0.6b server image with
// TIE_ATTEST=1: the AMD chain, the HCL report and the vTPM quote are checked
// offline (the VCEK came with the evidence). The tampered file is the same
// image with one bit of the model file flipped. The recordings' receipt_key
// field, from before receipts were removed, was dropped; no signature
// covers it.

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

	// asked over TLS: a server that did not measure its TLS key fails
	ev, nonce = load(t, "azure-snp")
	e = exp(nonce)
	e.TLSKey = strings.Repeat("ab", 32)
	mustFail(t, Verify(ev, e), "TLS key")

	// the AMD chain without the VCEK, fetching off
	ev, nonce = load(t, "azure-snp")
	ev.Platform.VCEK = ""
	mustFail(t, Verify(ev, exp(nonce)), "signed by the chip's VCEK")
}

// Evidence recorded from the same kind of VM running an image built from
// this tree with scripts/tie build --attest (row qwen3-0.6b-q8_0) and
// TLS_CERT set, fetched over https: tls is the key of the connection the
// evidence came over. The tampered recording ran a model with one bit
// flipped; the terminator recording was fetched through a TLS terminator
// (socat) in front of the server, with its own key.
var recordedTLS = time.Date(2026, 12, 8, 22, 45, 0, 0, time.UTC)

func tlsKey(t *testing.T, name string) string {
	b, err := os.ReadFile("testdata/" + name + "-tlskey.hex")
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(b))
}

func TestAzureTLSKey(t *testing.T) {
	man, err := os.ReadFile("testdata/qwen3-0.6b-attest-BUILD.JSON")
	if err != nil {
		t.Fatal(err)
	}
	exp := func(nonce []byte, key string) Expect {
		return Expect{Nonce: nonce, Manifest: man, SNPMeasurements: []string{azureMeasurement}, Now: recordedTLS, TLSKey: key}
	}
	ev, nonce := load(t, "azure-snp-tls")
	if r := Verify(ev, exp(nonce, tlsKey(t, "azure-snp-tls"))); !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	// the same evidence held to another key (the terminator's)
	r := Verify(ev, exp(nonce, tlsKey(t, "azure-snp-terminator")))
	mustFail(t, r, "TLS key")
	if n := len(failedChecks(r)); n != 1 {
		t.Fatalf("want only the TLS key check to fail, failed: %q", failedChecks(r))
	}
	// through the terminator: genuine evidence, but the connection's key is not the server's
	ev, nonce = load(t, "azure-snp-terminator")
	r = Verify(ev, exp(nonce, tlsKey(t, "azure-snp-terminator")))
	mustFail(t, r, "TLS key")
	if n := len(failedChecks(r)); n != 1 {
		t.Fatalf("want only the TLS key check to fail, failed: %q", failedChecks(r))
	}
	// a tampered model: only the model check fails
	ev, nonce = load(t, "azure-snp-tls-tampered")
	r = Verify(ev, exp(nonce, tlsKey(t, "azure-snp-tls-tampered")))
	mustFail(t, r, "is the manifest's model")
	if n := len(failedChecks(r)); n != 1 {
		t.Fatalf("want only the model check to fail, failed: %q", failedChecks(r))
	}
}
