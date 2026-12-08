//go:build tpmsim && attest

package main

import (
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-tpm/tpm2/transport/simulator"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
)

// The HTTP path end to end on the TPM simulator: evidence from
// GET /v1/attestation verifies, and answers (plain and streamed) carry
// receipts that verify against it.
func TestAttestationHTTPSim(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) string {
		p := filepath.Join(dir, name)
		os.WriteFile(p, []byte(s), 0o644)
		return p
	}
	cfg := testConfig()
	cfg.EnginePath = write("asm-llm", "engine")
	cfg.ModelPath = write("model.asmbin", "weights")
	cfg.BuildManifest = filepath.Join(dir, "none.json")
	cfg.Attest, cfg.Receipts, cfg.AttestPCR, cfg.PromptMode = true, true, 15, "exact"
	sim, err := simulator.OpenSimulator()
	if err != nil {
		t.Fatal(err)
	}
	d, err := attest.Open(sim, attest.Options{PCR: 15, Files: attestFiles(cfg), Receipts: true, Arch: "amd64", Mode: "exact", AllowNoAzure: true})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	s, ts := newTestServer(t, newFake("Hel", "lo"), func(c *Config) { *c = cfg })
	s.att = d

	if r, _ := http.Get(ts.URL + "/v1/attestation?nonce=abcd"); r.StatusCode != http.StatusBadRequest {
		t.Fatalf("short nonce: %d", r.StatusCode)
	}
	nonce := []byte("0123456789abcdef0123456789abcdef")
	r, err := http.Get(ts.URL + "/v1/attestation?nonce=" + hex.EncodeToString(nonce))
	if err != nil || r.StatusCode != http.StatusOK {
		t.Fatalf("attestation: %v %v", err, r)
	}
	var ev attest.Evidence
	if err := json.NewDecoder(r.Body).Decode(&ev); err != nil {
		t.Fatal(err)
	}
	res := verify.Verify(&ev, verify.Expect{Nonce: nonce, AllowNoPlatform: true})
	if !res.OK() {
		t.Fatalf("evidence: %+v", res.Checks)
	}

	body := `{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}`
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	var a struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
		Receipt *attest.Receipt `json:"tie_receipt"`
	}
	json.NewDecoder(resp.Body).Decode(&a)
	if a.Receipt == nil || len(a.Choices) != 1 {
		t.Fatalf("no receipt: %+v", a)
	}
	text := a.Choices[0].Message.Content
	if rr := verify.VerifyReceipt(a.Receipt, res, []byte(body), &text); !rr.OK() {
		t.Fatalf("receipt: %+v", rr.Checks)
	}

	sbody := `{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true}`
	resp, err = http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(sbody))
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := io.ReadAll(resp.Body)
	var streamed strings.Builder
	var rc *attest.Receipt
	for _, line := range strings.Split(string(raw), "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var c struct {
			Choices []struct {
				Delta struct{ Content string } `json:"delta"`
			} `json:"choices"`
			Receipt *attest.Receipt `json:"tie_receipt"`
		}
		json.Unmarshal([]byte(data), &c)
		for _, ch := range c.Choices {
			streamed.WriteString(ch.Delta.Content)
		}
		if c.Receipt != nil {
			rc = c.Receipt
		}
	}
	if rc == nil {
		t.Fatalf("no receipt in the stream: %s", raw)
	}
	st := streamed.String()
	if rr := verify.VerifyReceipt(rc, res, []byte(sbody), &st); !rr.OK() {
		t.Fatalf("streamed receipt: %+v", rr.Checks)
	}
}
