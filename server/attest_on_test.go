//go:build attest

package main

import (
	"io"
	"testing"
)

func TestAttestConfigEnv(t *testing.T) {
	t.Setenv("TIE_ATTEST", "1")
	t.Setenv("TIE_RECEIPTS", "1")
	t.Setenv("ATTEST_PCR", "14")
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || !c.Attest || !c.Receipts || c.AttestPCR != 14 {
		t.Fatalf("env: %v %+v", err, c)
	}
}
