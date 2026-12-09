//go:build attest

package main

// Attestation (TIE_ATTEST=1, off by default; in the binary only when built
// with -tags attest: scripts/tie build --attest, attest_off.go otherwise).
// Once, at start, the server hashes the engine, itself, the build manifest
// and the model, and with TLS the key of its certificate. On an Azure
// confidential VM it extends a vTPM PCR with each and serves GET
// /v1/attestation?nonce=HEX as a TPM quote over the nonce plus the platform
// report that ties the vTPM's attestation key to AMD's signature chain. On
// an SEV-SNP guest that reaches the AMD secure processor itself (AWS,
// Google Cloud: /dev/sev-guest) each answer is an SNP report whose
// REPORT_DATA holds the nonce and the measurements. docs/ATTESTATION.md;
// server/internal/attest does the work.

import (
	"context"
	"crypto/x509"
	"encoding/hex"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"runtime"

	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/client"
	"github.com/google/go-sev-guest/kds"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	"github.com/google/go-sev-guest/verify/trust"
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

// startAttestation measures and opens the TPM or the SEV-SNP guest device;
// any failure stops the server (a server asked to attest does not run
// unattested).
func startAttestation(cfg Config, log *slog.Logger, tlsCert *x509.Certificate) (*attDevice, error) {
	opt := attest.Options{
		PCR: cfg.AttestPCR, Files: attestFiles(cfg, tlsCert),
		Arch: runtime.GOARCH, Mode: cfg.PromptMode,
		PlatformCerts: func() (string, string, error) { return attest.FetchAzureCerts(context.Background()) },
	}
	platform := cfg.AttestPlatform
	var qp client.QuoteProvider
	if platform == "auto" || platform == "sev-snp" {
		p, err := client.GetQuoteProvider()
		switch {
		case err == nil:
			qp, platform = p, "sev-snp"
		case platform == "sev-snp":
			return nil, fmt.Errorf("no SEV-SNP guest device (/dev/sev-guest or configfs-tsm): %v", err)
		default:
			platform = "azure"
		}
	}
	var d *attest.Device
	if platform == "sev-snp" {
		var err error
		d, err = attest.OpenSNP(qp.GetRawQuote, fetchSNPCerts, opt)
		if err != nil {
			return nil, err
		}
	} else {
		t, err := linuxtpm.Open(cfg.AttestTPM)
		if err != nil {
			return nil, fmt.Errorf("open %s: %v", cfg.AttestTPM, err)
		}
		if d, err = attest.Open(t, opt); err != nil {
			return nil, err
		}
	}
	for _, e := range d.Events() {
		log.Info("measured", "platform", platform, "name", e.Name, "path", e.Path, "sha256", e.SHA256, "absent", e.Absent)
	}
	log.Info("attestation on", "platform", platform, "value", hex.EncodeToString(d.PCRValue()), "tls_key_bound", tlsCert != nil)
	return d, nil
}

// fetchSNPCerts: the VCEK and its ASK/ARK from AMD's KDS, for a host whose
// certificate table has none (Google Cloud). A VLEK cannot be fetched.
// The verifier checks them against AMD's roots; nothing here is trusted.
func fetchSNPCerts(att *spb.Attestation) (*spb.CertificateChain, error) {
	rep := att.GetReport()
	line := kds.ProductLineFromFms(rep.GetCpuid1EaxFms())
	if rep.GetCpuid1EaxFms() == 0 {
		line = kds.ProductLine(abi.SevProduct()) // a version 2 report: this CPU's
	}
	get := trust.DefaultHTTPSGetter()
	vcek, err := get.Get(kds.VCEKCertURL(line, rep.GetChipId(), kds.TCBVersion(rep.GetReportedTcb())))
	if err != nil {
		return nil, fmt.Errorf("VCEK from AMD's KDS: %v", err)
	}
	c := &spb.CertificateChain{VcekCert: vcek}
	if pc, err := trust.GetProductChain(line, abi.VcekReportSigner, get); err == nil {
		c.AskCert, c.ArkCert = pc.Ask.Raw, pc.Ark.Raw
	}
	return c, nil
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
