package attest

// SEV-SNP guests that ask the AMD secure processor for their report
// themselves (AWS m6a/c6a/r6a with AmdSevSnp, Google Cloud N2D
// Confidential VMs). Their vTPMs (NitroTPM, Google's vTPM) are provided by
// the hypervisor, outside SNP's trust boundary, so the report carries the
// measurements: REPORT_DATA = SHA-256(nonce) || the events replayed from
// 32 zero bytes. The measurements are made once per start; every request
// for evidence gets a fresh report over its nonce.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"fmt"

	"github.com/google/go-sev-guest/abi"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
)

// SNPGuest gets an attestation report for 64 bytes of report data: the
// raw report (abi.ReportSize bytes) followed by the certificate table the
// host returned with it, if any (go-sev-guest's QuoteProvider.GetRawQuote).
type SNPGuest func(reportData [64]byte) ([]byte, error)

// SNPCerts fills in the certificates a report's chain lacks (the VCEK and
// ASK/ARK from AMD's KDS); called once at OpenSNP when the host's
// certificate table has no endorsement key. nil: none are fetched.
type SNPCerts func(*spb.Attestation) (*spb.CertificateChain, error)

type snpState struct {
	guest SNPGuest
	// certificates from the first report's table, or fetched at start (PEM)
	vcek, vlek, chain string
}

// SNPReportData is the REPORT_DATA of a sev-snp report: SHA-256(nonce),
// then the measurement value.
func SNPReportData(nonce, value []byte) [64]byte {
	var rd [64]byte
	copy(rd[:32], QualifyingData(nonce))
	copy(rd[32:], value)
	return rd
}

func pemCert(der []byte) string {
	if len(der) == 0 {
		return ""
	}
	return string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}))
}

// OpenSNP measures opt.Files and checks the guest gives reports. opt.PCR is
// ignored (there is no register; the value is the events replayed from
// zero).
func OpenSNP(guest SNPGuest, fetch SNPCerts, opt Options) (*Device, error) {
	d := &Device{opt: opt, snp: &snpState{guest: guest}}
	d.opt.PCR = 0
	if _, err := d.measure(); err != nil {
		return nil, err
	}
	d.base = make([]byte, sha256.Size)
	v, err := Replay(d.base, d.events)
	if err != nil {
		return nil, err
	}
	d.value = v
	raw, err := guest(SNPReportData(nil, v))
	if err != nil {
		return nil, fmt.Errorf("SEV-SNP report: %v", err)
	}
	att, err := abi.ReportCertsToProto(raw)
	if err != nil {
		return nil, fmt.Errorf("SEV-SNP report: %v", err)
	}
	info, err := abi.ParseSignerInfo(att.GetReport().GetSignerInfo())
	if err != nil {
		return nil, fmt.Errorf("SEV-SNP report: %v", err)
	}
	chain := att.GetCertificateChain()
	missing := (info.SigningKey == abi.VcekReportSigner && len(chain.GetVcekCert()) == 0) ||
		(info.SigningKey == abi.VlekReportSigner && len(chain.GetVlekCert()) == 0)
	if missing && fetch != nil {
		if c, err := fetch(att); err == nil && c != nil {
			chain = c
		}
	}
	d.snp.vcek, d.snp.vlek = pemCert(chain.GetVcekCert()), pemCert(chain.GetVlekCert())
	d.snp.chain = pemCert(chain.GetAskCert()) + pemCert(chain.GetArkCert())
	return d, nil
}

func (d *Device) snpEvidence(nonce, build []byte) (*Evidence, error) {
	raw, err := d.snp.guest(SNPReportData(nonce, d.value))
	if err != nil {
		return nil, fmt.Errorf("SEV-SNP report: %v", err)
	}
	if len(raw) < abi.ReportSize {
		return nil, errors.New("SEV-SNP report: short")
	}
	p := &Platform{Type: "sev-snp", Report: raw[:abi.ReportSize], VCEK: d.snp.vcek, VLEK: d.snp.vlek, Chain: d.snp.chain}
	if att, err := abi.ReportCertsToProto(raw); err == nil {
		c := att.GetCertificateChain()
		if v := pemCert(c.GetVcekCert()); v != "" {
			p.VCEK = v
		}
		if v := pemCert(c.GetVlekCert()); v != "" {
			p.VLEK = v
		}
	}
	ev := &Evidence{
		Schema: Schema, Nonce: hex.EncodeToString(nonce), Arch: d.opt.Arch, Mode: d.opt.Mode,
		PCRBase: hex.EncodeToString(d.base), Events: d.Events(), Platform: p,
	}
	if len(build) > 0 {
		ev.Build = build
	}
	return ev, nil
}
