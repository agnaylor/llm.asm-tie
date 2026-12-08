// Package attest is the evidence that a TIE server is running a given
// engine and model: measurements recorded in the machine's TPM (on a
// confidential VM, its virtual TPM), a TPM quote over a client's nonce, a
// TPM-held receipt key whose use is bound to the measured state, and the
// platform report that ties the TPM's attestation key to the CPU vendor's
// signature chain.
//
// No cryptography is implemented here. Keys live in the TPM and every
// signature is made by it; verification uses Go's standard library
// (crypto/sha256, crypto/rsa, crypto/ecdsa, crypto/x509), go-tpm for the TPM
// structures and go-sev-guest for AMD SEV-SNP reports and certificates.
// docs/ATTESTATION.md describes the scheme and what it proves.
package attest

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
)

const (
	// Schema of the evidence served at GET /v1/attestation.
	Schema = "tie.attestation/v1"
	// ReceiptSchema of the body a receipt key signs.
	ReceiptSchema = "tie.receipt/v1"
)

// The measurements, in the order they are extended into the PCR. The first
// four are always there; draft and kev only when the server runs them.
var (
	RequiredEvents = []string{"engine", "server", "manifest", "model"}
	OptionalEvents = []string{"draft", "kev"}
)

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

// ReceiptKey is the TPM key that signs receipts and the attestation key's
// certification of it (TPM2_Certify over the nonce).
type ReceiptKey struct {
	Public  []byte `json:"public"`
	Certify Signed `json:"certify"`
}

// Platform is the confidential-computing report that binds the attestation
// key to the hardware.
type Platform struct {
	// Type: "azure-sev-snp" (an Azure confidential VM on AMD SEV-SNP; the
	// HCL report holds an SNP report whose REPORT_DATA covers the vTPM's
	// attestation key).
	Type string `json:"type"`
	// HCLReport: Azure's HCL report from vTPM NV index 0x01400001.
	HCLReport []byte `json:"hcl_report,omitempty"`
	// VCEK: the chip's certificate (PEM) and Chain: the ASK and ARK (PEM),
	// as the Azure host serves them; the verifier checks them against AMD's
	// root and may fetch them from AMD instead.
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
	Schema     string            `json:"schema"`
	Nonce      string            `json:"nonce"`
	Arch       string            `json:"arch"`
	PCR        int               `json:"pcr"`
	PCRBase    string            `json:"pcr_base"`
	Events     []Event           `json:"events"`
	PCRs       map[string]string `json:"pcrs"`
	Quote      Signed            `json:"quote"`
	AK         Key               `json:"ak"`
	ReceiptKey *ReceiptKey       `json:"receipt_key,omitempty"`
	Platform   *Platform         `json:"platform,omitempty"`
	Mode       string            `json:"mode,omitempty"`
	// Build: the build manifest's bytes as the server read them (base64),
	// so their SHA-256 can be compared with the manifest event.
	Build []byte `json:"build,omitempty"`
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

// ReceiptBody is what a receipt key signs (SHA-256 of these JSON bytes, as
// carried in Receipt.Body).
type ReceiptBody struct {
	Schema           string `json:"schema"`
	ID               string `json:"id"`
	Created          int64  `json:"created"`
	Model            string `json:"model"`
	ModelSHA256      string `json:"model_sha256"`
	PCR              int    `json:"pcr"`
	PCRValue         string `json:"pcr_value"`
	KeyName          string `json:"key_name"`
	RequestSHA256    string `json:"request_sha256"`
	ResponseSHA256   string `json:"response_sha256"`
	FinishReason     string `json:"finish_reason"`
	PromptTokens     int    `json:"prompt_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	Mode             string `json:"mode"`
}

// Receipt is the tie_receipt field of an answer. Body is the exact JSON that
// was signed; Signature the TPM's TPMT_SIGNATURE (ECDSA P-256, SHA-256).
type Receipt struct {
	Body      []byte `json:"body"`
	Signature []byte `json:"signature"`
}
