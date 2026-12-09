//go:build attest

package main

import (
	"io"
	"testing"
)

func TestAttestConfigEnv(t *testing.T) {
	t.Setenv("TIE_ATTEST", "1")
	t.Setenv("ATTEST_PCR", "14")
	t.Setenv("ATTEST_PLATFORM", "sev-snp")
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || !c.Attest || c.AttestPCR != 14 || c.AttestPlatform != "sev-snp" {
		t.Fatalf("env: %v %+v", err, c)
	}
}
