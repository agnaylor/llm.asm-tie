//go:build !attest

package main

// The default build has no attestation and links no TPM code: TIE_ATTEST=1 or
// TIE_RECEIPTS=1 stops the server at start, GET /v1/attestation answers 404.
// attest.go (-tags attest; scripts/tie build --attest) is the real thing.

import (
	"hash"
	"log/slog"
	"net/http"
)

const attestBuilt = false

type attDevice struct{}

func (*attDevice) Close() error { return nil }

type receiptT struct{}

func startAttestation(Config, *slog.Logger) (*attDevice, error) { return nil, errNoAttest }

func (s *Server) handleAttestation(w http.ResponseWriter, r *http.Request) {
	writeError(w, http.StatusNotFound, "invalid_request_error", "not_found", "", "attestation is not in this build (scripts/tie build --attest)")
}

func (s *Server) receiptHash(*http.Request) hash.Hash { return nil }

func (s *Server) receipt(hash.Hash, string, int64, string, string, *Done) (*receiptT, error) {
	return nil, nil
}
