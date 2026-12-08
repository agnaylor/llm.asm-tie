//go:build !attest

package main

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime/debug"
	"strings"
	"testing"
)

// Built without -tags attest, asking for attestation or receipts stops the
// server at start, and the endpoint says why it is missing.
func TestAttestNotBuilt(t *testing.T) {
	for _, env := range []string{"TIE_ATTEST", "TIE_RECEIPTS"} {
		t.Run(env, func(t *testing.T) {
			t.Setenv(env, "1")
			if _, _, err := parseConfig(nil, io.Discard); !errors.Is(err, errNoAttest) {
				t.Fatalf("got %v, want %v", err, errNoAttest)
			}
		})
	}
	if _, _, err := parseConfig([]string{"-attest"}, io.Discard); !errors.Is(err, errNoAttest) {
		t.Fatalf("-attest: got %v", err)
	}
	if !strings.Contains(errNoAttest.Error(), "tie build --attest") {
		t.Fatalf("message: %v", errNoAttest)
	}
	s, _ := newTestServer(t, newFake("Hi"), nil)
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/attestation?nonce="+strings.Repeat("ab", 32), nil))
	if rec.Code != http.StatusNotFound || !strings.Contains(rec.Body.String(), "not in this build") {
		t.Fatalf("%d %s", rec.Code, rec.Body.String())
	}
}

// The default build links no module outside the standard library.
func TestDefaultBuildStdlibOnly(t *testing.T) {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		t.Skip("no build info")
	}
	for _, d := range bi.Deps {
		t.Errorf("default build links %s %s", d.Path, d.Version)
	}
}
