package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestAttestOffByDefault(t *testing.T) {
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if c.Attest || c.Receipts || c.AttestPCR != 15 || c.AttestTPM != "/dev/tpmrm0" {
		t.Fatalf("defaults: attest %v receipts %v pcr %d tpm %q", c.Attest, c.Receipts, c.AttestPCR, c.AttestTPM)
	}
}

func TestAttestConfig(t *testing.T) {
	if _, _, err := parseConfig([]string{"-receipts"}, io.Discard); err == nil {
		t.Error("receipts without attest accepted")
	}
	for _, p := range []string{"7", "16", "23"} {
		if _, _, err := parseConfig([]string{"-attest", "-attest-pcr", p}, io.Discard); err == nil {
			t.Errorf("attest-pcr %s accepted", p)
		}
	}
	t.Setenv("TIE_ATTEST", "1")
	t.Setenv("TIE_RECEIPTS", "1")
	t.Setenv("ATTEST_PCR", "14")
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || !c.Attest || !c.Receipts || c.AttestPCR != 14 {
		t.Fatalf("env: %v %+v", err, c)
	}
}

func TestAttestationEndpointOff(t *testing.T) {
	s, _ := newTestServer(t, newFake("Hi"), nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/attestation?nonce="+strings.Repeat("ab", 32), nil))
	if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), "attestation is off") {
		t.Fatalf("%d %s", rec.Code, rec.Body.String())
	}
}

// With attestation off an answer has no tie_receipt.
func TestNoReceiptWhenOff(t *testing.T) {
	_, ts := newTestServer(t, newFake("Hi"), nil)
	resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}`)
	if _, has := m["tie_receipt"]; resp.StatusCode != http.StatusOK || has {
		t.Fatalf("%d %v", resp.StatusCode, m)
	}
}
