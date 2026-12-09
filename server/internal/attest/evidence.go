// Package attest is the evidence that a TIE server is running a given
// engine and model: measurements made once per start, among them the key
// of the server's TLS certificate, and a report signed for a client's
// nonce that ties them to the CPU vendor's signature chain. On an Azure
// confidential VM the measurements go into its virtual TPM, which quotes
// them, and the platform report covers the TPM's attestation key
// (tpm.go). On other SEV-SNP guests (AWS, Google Cloud), whose vTPM is
// outside the hardware's trust boundary, the SNP report itself carries
// the nonce and the measurements in its REPORT_DATA (snp.go).
//
// No cryptography is implemented here. Keys live in the TPM or the AMD
// secure processor, and every signature is made there; verification uses Go's standard library
// (crypto/sha256, crypto/rsa, crypto/x509), go-tpm for the TPM
// structures and go-sev-guest for AMD SEV-SNP reports and certificates.
// docs/ATTESTATION.md describes the scheme and what it proves.
package attest

import (
	"crypto/sha256"
	"crypto/x509"
	"encoding/hex"
	"fmt"
)

// Schema of the evidence served at GET /v1/attestation.
const Schema = "tie.attestation/v1"

// The measurements, in the order they are extended into the PCR. The first
// four are always there; draft and kev only when the server runs them, tls
// when it serves HTTPS (TLSKeyDigest of its certificate).
var (
	RequiredEvents = []string{"engine", "server", "manifest", "model"}
	OptionalEvents = []string{"draft", "kev", "tls"}
)

// KindBareMetal marks evidence from the bare-metal image on an Azure
// confidential VM (x86/baremetal/platform/attest.asm): the firmware measured
// LLM.CFG, the build manifest and the model into the PCR before the image
// left boot services (EV_IPL events "tie:config", "tie:manifest",
// "tie:model", each the SHA-256 of the file), the image itself is in PCR 4
// (its Authenticode digest, measured by the firmware), and the TCG event
// log comes with the evidence.
const KindBareMetal = "baremetal"

// BareMetalEvents are the bare-metal image's measurements, in order.
var BareMetalEvents = []string{"config", "manifest", "model"}

// CheckBareMetalEventNames: exactly BareMetalEvents, in order.
func CheckBareMetalEventNames(events []Event) error {
	if len(events) != len(BareMetalEvents) {
		return fmt.Errorf("%d events, want %d", len(events), len(BareMetalEvents))
	}
	for i, n := range BareMetalEvents {
		if events[i].Name != n {
			return fmt.Errorf("event %d is %q, want %q", i, events[i].Name, n)
		}
	}
	return nil
}

// TLSKeyDigest is the tls event's digest: SHA-256 of the certificate's
// SubjectPublicKeyInfo (DER), so a renewed certificate for the same key
// gives the same digest. A client compares it with the key its TLS
// connection to the server was made with.
func TLSKeyDigest(c *x509.Certificate) []byte {
	s := sha256.Sum256(c.RawSubjectPublicKeyInfo)
	return s[:]
}

// Event is one measurement: the SHA-256 of a file, extended into the PCR as
// is (PCR = SHA-256(PCR || sha256)). Absent marks a file that was not there
// (a server without a build manifest); its digest is the SHA-256 of nothing.
type Event struct {
	Name   string `json:"name"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Absent bool   `json:"absent,omitempty"`
}

// Signed is a TPM attestation structure (TPMS_ATTEST) and the TPM's
// signature over it (TPMT_SIGNATURE), both in TPM wire format.
type Signed struct {
	Attest    []byte `json:"attest"`
	Signature []byte `json:"signature"`
}

// Key is a TPM key's public area (TPMT_PUBLIC, wire format).
type Key struct {
	Public []byte `json:"public"`
	Handle string `json:"handle,omitempty"`
	// Cert is the cloud's certificate for the attestation key, where the
	// cloud provides one (Azure: NV index 0x01C101D0), DER. Informational.
	Cert []byte `json:"cert,omitempty"`
}

// Platform is the confidential-computing report that binds the attestation
// key to the hardware.
type Platform struct {
	// Type: "azure-sev-snp" (an Azure confidential VM on AMD SEV-SNP; the
	// HCL report holds an SNP report whose REPORT_DATA covers the vTPM's
	// attestation key) or "sev-snp" (an SEV-SNP guest that asks the AMD
	// secure processor for the report itself, AWS and Google Cloud:
	// REPORT_DATA = SHA-256(nonce) || the measurements replayed from zero;
	// no TPM quote).
	Type string `json:"type"`
	// Report: the SEV-SNP attestation report (sev-snp), 1184 bytes.
	Report []byte `json:"report,omitempty"`
	// VLEK: the cloud's versioned loaded endorsement key certificate (PEM)
	// when the report is signed by a VLEK (AWS), as the host returned it.
	VLEK string `json:"vlek,omitempty"`
	// HCLReport: Azure's HCL report from vTPM NV index 0x01400001.
	HCLReport []byte `json:"hcl_report,omitempty"`
	// VCEK: the chip's certificate (PEM) and Chain: the ASK (or ASVK) and
	// ARK (PEM), as the host serves them (Azure: THIM; sev-snp: the
	// certificate table of the extended report, or AMD's KDS at start); the
	// verifier checks the VCEK or VLEK against AMD's roots embedded in
	// go-sev-guest, not against Chain.
	VCEK  string `json:"vcek,omitempty"`
	Chain string `json:"chain,omitempty"`
	// UserData: the 64 bytes written to NV index 0x01400002 before the
	// report was read (SHA-256 of the nonce, then zeros), hex; empty when
	// the write was refused (the report is then not fresh).
	UserData string `json:"user_data,omitempty"`
	// UserDataError: why the write was refused, when it was.
	UserDataError string `json:"user_data_error,omitempty"`
}

// Evidence is the body of GET /v1/attestation.
type Evidence struct {
	Schema   string            `json:"schema"`
	Nonce    string            `json:"nonce"`
	Arch     string            `json:"arch"`
	PCR      int               `json:"pcr,omitempty"`
	PCRBase  string            `json:"pcr_base"`
	Events   []Event           `json:"events"`
	PCRs     map[string]string `json:"pcrs,omitempty"`
	Quote    *Signed           `json:"quote,omitempty"`
	AK       *Key              `json:"ak,omitempty"`
	Platform *Platform         `json:"platform,omitempty"`
	Mode     string            `json:"mode,omitempty"`
	// Build: the build manifest's bytes as the server read them (base64),
	// so their SHA-256 can be compared with the manifest event.
	Build []byte `json:"build,omitempty"`
	// Kind: empty for the server, KindBareMetal for the bare-metal image.
	Kind string `json:"kind,omitempty"`
	// EventLog: the firmware's TCG event log (crypto-agile format) as it
	// stood before ExitBootServices (bare metal).
	EventLog []byte `json:"event_log,omitempty"`
}

// Replay extends the events onto base and returns the PCR value they give.
func Replay(base []byte, events []Event) ([]byte, error) {
	v := append([]byte(nil), base...)
	for _, e := range events {
		d, err := hex.DecodeString(e.SHA256)
		if err != nil || len(d) != sha256.Size {
			return nil, fmt.Errorf("event %s: sha256 %q is not 32 bytes of hex", e.Name, e.SHA256)
		}
		h := sha256.New()
		h.Write(v)
		h.Write(d)
		v = h.Sum(nil)
	}
	return v, nil
}

// CheckEventNames: the required events in order, then optional ones in
// their order, each at most once.
func CheckEventNames(events []Event) error {
	if len(events) < len(RequiredEvents) {
		return fmt.Errorf("%d events, want at least %d", len(events), len(RequiredEvents))
	}
	for i, n := range RequiredEvents {
		if events[i].Name != n {
			return fmt.Errorf("event %d is %q, want %q", i, events[i].Name, n)
		}
	}
	j := 0
	for _, e := range events[len(RequiredEvents):] {
		for j < len(OptionalEvents) && OptionalEvents[j] != e.Name {
			j++
		}
		if j == len(OptionalEvents) {
			return fmt.Errorf("unexpected event %q", e.Name)
		}
		j++
	}
	return nil
}

// QualifyingData is what the TPM signs as extraData for a nonce: its SHA-256,
// so a nonce of any length fits the TPM's limit.
func QualifyingData(nonce []byte) []byte {
	s := sha256.Sum256(nonce)
	return s[:]
}

// UserData is the 64 bytes written into the Azure HCL report for a nonce.
func UserData(nonce []byte) []byte {
	u := make([]byte, 64)
	copy(u, QualifyingData(nonce))
	return u
}
