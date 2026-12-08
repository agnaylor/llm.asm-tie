//go:build attest

package main

// Attestation (TIE_ATTEST=1, off by default; in the binary only when built
// with -tags attest: scripts/tie build --attest, attest_off.go otherwise).
// Once, at start, the server hashes the engine, itself, the build manifest
// and the model, and with TLS the key of its certificate, and extends a TPM
// PCR with each; then it serves GET /v1/attestation?nonce=HEX: a TPM quote
// over the nonce, the measurements, and on an Azure confidential VM the
// platform report that ties the vTPM's attestation key to AMD's signature
// chain. docs/ATTESTATION.md; server/internal/attest does the work.

import (
	"context"
	"crypto/x509"
	"encoding/hex"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"runtime"

	"github.com/google/go-tpm/tpm2/transport/linuxtpm"

	"llm-asm/server/internal/attest"
)

// attestBuilt: this binary can attest (built with -tags attest).
const attestBuilt = true

type attDevice = attest.Device

// attestFiles: what is measured, in event order. tlsCert: the serving
// certificate when the server serves HTTPS (its key is the tls event).
func attestFiles(cfg Config, tlsCert *x509.Certificate) []attest.File {
	exe, err := os.Executable()
	if err != nil {
		exe = os.Args[0]
	}
	files := []attest.File{
		{Name: "engine", Path: cfg.EnginePath},
		{Name: "server", Path: exe},
		{Name: "manifest", Path: cfg.BuildManifest, Optional: true},
		{Name: "model", Path: cfg.ModelPath},
	}
	if cfg.DraftModel != "" {
		files = append(files, attest.File{Name: "draft", Path: cfg.DraftModel})
	}
	if cfg.KevHead != "" {
		files = append(files, attest.File{Name: "kev", Path: cfg.KevHead})
	}
	if tlsCert != nil {
		files = append(files, attest.File{Name: "tls", Path: cfg.TLSCert, Digest: attest.TLSKeyDigest(tlsCert)})
	}
	return files
}

// startAttestation measures and opens the TPM; any failure stops the server
// (a server asked to attest does not run unattested).
func startAttestation(cfg Config, log *slog.Logger, tlsCert *x509.Certificate) (*attDevice, error) {
	t, err := linuxtpm.Open(cfg.AttestTPM)
	if err != nil {
		return nil, fmt.Errorf("open %s: %v", cfg.AttestTPM, err)
	}
	d, err := attest.Open(t, attest.Options{
		PCR: cfg.AttestPCR, Files: attestFiles(cfg, tlsCert),
		Arch: runtime.GOARCH, Mode: cfg.PromptMode,
		PlatformCerts: func() (string, string, error) { return attest.FetchAzureCerts(context.Background()) },
	})
	if err != nil {
		return nil, err
	}
	for _, e := range d.Events() {
		log.Info("measured", "pcr", cfg.AttestPCR, "name", e.Name, "path", e.Path, "sha256", e.SHA256, "absent", e.Absent)
	}
	log.Info("attestation on", "pcr", cfg.AttestPCR, "value", hex.EncodeToString(d.PCRValue()), "tls_key_bound", tlsCert != nil)
	return d, nil
}

func (s *Server) handleAttestation(w http.ResponseWriter, r *http.Request) {
	if s.att == nil {
		writeError(w, http.StatusNotFound, "invalid_request_error", "not_found", "", "attestation is off (TIE_ATTEST=1)")
		return
	}
	nonce, err := hex.DecodeString(r.URL.Query().Get("nonce"))
	if err != nil || len(nonce) < 16 || len(nonce) > 64 {
		s.fail(w, r, badRequest("nonce", "invalid_nonce", "nonce must be 16 to 64 bytes in hex"))
		return
	}
	ev, err := s.att.Evidence(nonce, s.build)
	if err != nil {
		s.log.Error("attestation", "err", err)
		writeError(w, http.StatusInternalServerError, "server_error", "attestation_failed", "", "the TPM did not produce evidence")
		return
	}
	writeJSON(w, http.StatusOK, ev)
}
