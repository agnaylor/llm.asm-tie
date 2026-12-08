package attest

// Azure confidential VMs (SEV-SNP): the paravisor (HCL) runs at VMPL0, owns
// the vTPM and publishes an HCL report in vTPM NV index 0x01400001. The
// report holds the AMD SNP attestation report and a JSON "runtime data"
// document; the SNP report's REPORT_DATA starts with the SHA-256 of that
// JSON, and the JSON lists the vTPM's attestation key (HCLAkPub). So AMD's
// signature over the SNP report covers the key that signs TPM quotes.

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

const (
	hclSignature    = 0x414c4348 // "HCLA", little-endian
	hclHeaderSize   = 32
	hclHWReportSize = 1184 // SEV-SNP report (0x4A0); a TDX report is padded to it
	hclReqDataHdr   = 20   // data size, version, report type, hash type, variable data size

	// HCLReportTypeSNP is the IGVM request data's report type for SEV-SNP.
	HCLReportTypeSNP = 2
	// HCLReportTypeTDX for Intel TDX.
	HCLReportTypeTDX = 4
	// HCLHashSHA256 is the hash type when REPORT_DATA holds SHA-256(runtime data).
	HCLHashSHA256 = 1
)

// HCLReport is a parsed HCL report.
type HCLReport struct {
	HWReport    []byte // the SNP report, 1184 bytes
	ReportType  uint32
	HashType    uint32
	RuntimeData []byte // JSON
}

// ParseHCLReport splits an HCL report into its parts, checking every size
// against the buffer.
func ParseHCLReport(b []byte) (*HCLReport, error) {
	if len(b) < hclHeaderSize+hclHWReportSize+hclReqDataHdr {
		return nil, fmt.Errorf("HCL report: %d bytes, too short", len(b))
	}
	if binary.LittleEndian.Uint32(b[0:4]) != hclSignature {
		return nil, errors.New("HCL report: no HCLA signature")
	}
	r := &HCLReport{HWReport: b[hclHeaderSize : hclHeaderSize+hclHWReportSize]}
	rd := b[hclHeaderSize+hclHWReportSize:]
	r.ReportType = binary.LittleEndian.Uint32(rd[8:12])
	r.HashType = binary.LittleEndian.Uint32(rd[12:16])
	n := binary.LittleEndian.Uint32(rd[16:20])
	if uint64(n) > uint64(len(rd)-hclReqDataHdr) {
		return nil, fmt.Errorf("HCL report: runtime data of %d bytes, %d left", n, len(rd)-hclReqDataHdr)
	}
	r.RuntimeData = rd[hclReqDataHdr : hclReqDataHdr+int(n)]
	return r, nil
}

// RuntimeData is the part of the HCL runtime JSON the verifier reads.
type RuntimeData struct {
	Keys []struct {
		Kid string `json:"kid"`
		Kty string `json:"kty"`
		N   string `json:"n"`
		E   string `json:"e"`
	} `json:"keys"`
	VMConfiguration map[string]any `json:"vm-configuration"`
	UserData        string         `json:"user-data"`
}

// ThimURL is the Azure host's endpoint for the chip's VCEK and its chain,
// reachable only from inside the VM.
const ThimURL = "http://169.254.169.254/metadata/THIM/amd/certification"

// FetchAzureCerts asks the Azure host for the VCEK and chain (PEM).
func FetchAzureCerts(ctx context.Context) (vcek, chain string, err error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, ThimURL, nil)
	if err != nil {
		return "", "", err
	}
	req.Header.Set("Metadata", "true")
	resp, err := (&http.Client{}).Do(req)
	if err != nil {
		return "", "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", "", fmt.Errorf("%s: %s", ThimURL, resp.Status)
	}
	var v struct {
		VcekCert         string `json:"vcekCert"`
		CertificateChain string `json:"certificateChain"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&v); err != nil {
		return "", "", err
	}
	return v.VcekCert, v.CertificateChain, nil
}
