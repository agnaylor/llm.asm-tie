package main

import (
	"errors"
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
	if c.Attest || c.AttestPCR != 15 || c.AttestTPM != "/dev/tpmrm0" || c.AttestPlatform != "auto" {
		t.Fatalf("defaults: attest %v pcr %d tpm %q platform %q", c.Attest, c.AttestPCR, c.AttestTPM, c.AttestPlatform)
	}
}

func TestAttestConfig(t *testing.T) {
	if _, _, err := parseConfig([]string{"-receipts"}, io.Discard); err == nil {
		t.Error("-receipts accepted")
	}
	t.Run("TIE_RECEIPTS", func(t *testing.T) {
		t.Setenv("TIE_RECEIPTS", "1")
		if _, _, err := parseConfig(nil, io.Discard); !errors.Is(err, errNoReceipts) {
			t.Errorf("TIE_RECEIPTS: %v", err)
		}
	})
	if _, _, err := parseConfig([]string{"-attest-platform", "nitro"}, io.Discard); err == nil {
		t.Error("attest-platform nitro accepted")
	}
	for _, p := range []string{"7", "16", "23"} {
		if _, _, err := parseConfig([]string{"-attest", "-attest-pcr", p}, io.Discard); err == nil {
			t.Errorf("attest-pcr %s accepted", p)
		}
	}
}

func TestAttestationEndpointOff(t *testing.T) {
	s, _ := newTestServer(t, newFake("Hi"), nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/attestation?nonce="+strings.Repeat("ab", 32), nil))
	if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), "attestation is") {
		t.Fatalf("%d %s", rec.Code, rec.Body.String())
	}
}
