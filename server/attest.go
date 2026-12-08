//go:build attest

package main

// Attestation (TIE_ATTEST=1, off by default; in the binary only when built
// with -tags attest: scripts/tie build --attest, attest_off.go otherwise): at start the server hashes the
// engine, itself, the build manifest and the model and extends a TPM PCR
// with each, then serves GET /v1/attestation?nonce=HEX: a TPM quote over the
// nonce, the measurements, and on an Azure confidential VM the platform
// report that ties the vTPM's attestation key to AMD's signature chain. With
// TIE_RECEIPTS=1 every chat answer carries tie_receipt, signed by a TPM key
// that works only while the PCR holds the measured value.
// docs/ATTESTATION.md; server/internal/attest does the work.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash"
	"io"
	"log/slog"
	"net/http"
	"os"
	"runtime"

	"github.com/google/go-tpm/tpm2/transport/linuxtpm"

	"llm-asm/server/internal/attest"
)

// attestBuilt: this binary can attest (built with -tags attest).
const attestBuilt = true

type (
	attDevice = attest.Device
	receiptT  = attest.Receipt
)

func attestFiles(cfg Config) []attest.File {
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
	return files
}

// startAttestation measures and opens the TPM; any failure stops the server
// (a server asked to attest does not run unattested).
func startAttestation(cfg Config, log *slog.Logger) (*attDevice, error) {
	t, err := linuxtpm.Open(cfg.AttestTPM)
	if err != nil {
		return nil, fmt.Errorf("open %s: %v", cfg.AttestTPM, err)
	}
	d, err := attest.Open(t, attest.Options{
		PCR: cfg.AttestPCR, Files: attestFiles(cfg), Receipts: cfg.Receipts,
		Arch: runtime.GOARCH, Mode: cfg.PromptMode,
		PlatformCerts: func() (string, string, error) { return attest.FetchAzureCerts(context.Background()) },
	})
	if err != nil {
		return nil, err
	}
	for _, e := range d.Events() {
		log.Info("measured", "pcr", cfg.AttestPCR, "name", e.Name, "path", e.Path, "sha256", e.SHA256, "absent", e.Absent)
	}
	log.Info("attestation on", "pcr", cfg.AttestPCR, "value", hex.EncodeToString(d.PCRValue()), "receipts", d.Receipts())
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

// receiptHash returns a hash the request body is copied into while it is
// read, when receipts are on (nil otherwise).
func (s *Server) receiptHash(r *http.Request) hash.Hash {
	if s.att == nil || !s.att.Receipts() {
		return nil
	}
	h := sha256.New()
	r.Body = teeBody{r.Body, h}
	return h
}

type teeBody struct {
	body io.ReadCloser
	h    hash.Hash
}

func (t teeBody) Read(p []byte) (int, error) {
	n, err := t.body.Read(p)
	t.h.Write(p[:n])
	return n, err
}

func (t teeBody) Close() error { return t.body.Close() }

// receipt signs the facts of one answer; nil, nil when receipts are off.
func (s *Server) receipt(reqHash hash.Hash, id string, created int64, model, content string, done *Done) (*receiptT, error) {
	if reqHash == nil {
		return nil, nil
	}
	ch := sha256.Sum256([]byte(content))
	body, err := json.Marshal(attest.ReceiptBody{
		Schema: attest.ReceiptSchema, ID: id, Created: created, Model: model,
		ModelSHA256: s.att.ModelSHA256(), PCR: s.cfg.AttestPCR, PCRValue: hex.EncodeToString(s.att.PCRValue()),
		KeyName: hex.EncodeToString(s.att.KeyName()), RequestSHA256: hex.EncodeToString(reqHash.Sum(nil)),
		ResponseSHA256: hex.EncodeToString(ch[:]), FinishReason: finishReason(done.Stop),
		PromptTokens: int(done.NPrompt), CompletionTokens: int(done.NGen), Mode: s.cfg.PromptMode,
	})
	if err != nil {
		return nil, err
	}
	sig, err := s.att.Sign(body)
	if err != nil {
		return nil, err
	}
	return &receiptT{Body: body, Signature: sig}, nil
}
