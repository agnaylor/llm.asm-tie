package verify

// Evidence recorded from real SEV-SNP guests running an image built on
// them from this tree with scripts/tie build --row qwen3-0.6b-q8_0 --form
// server --attest, TIE_ATTEST=1 and a self-signed TLS_CERT, fetched over
// https with tie-attest verify --save: AWS (c6a.large with AmdSevSnp,
// us-east-2; the report signed by AWS's VLEK) and Google Cloud
// (n2d-standard-2 SEV_SNP Confidential VM, us-central1-a; the VCEK from
// AMD's KDS, fetched by the server at start). The tampered recordings ran
// the same image with one bit of the model flipped (400 MB in); the
// terminator recordings were fetched through socat terminating TLS in
// front of the server with its own key.

import (
	"os"
	"strings"
	"testing"
	"time"
)

const (
	// launch measurements observed December 8, 2026 (Pacific): AWS's OVMF
	// on a c6a.large (2 vCPU), Google's firmware on an n2d-standard-2
	awsMeasurement = "7a89cceaaba0bbdddc4f775acca3ef15d1f9bf8abccdc6115cfad7fb8eae113df3ee0bb50efa34db9c53ae065b1dc766"
	gcpMeasurement = "f67900851e25a378f04b4d4b5f1ea4410c11deb74e97ddcc7e3363a33f6e1dbb7880d304005387bc98e9cbdceec4ea28"
)

// recorded 2026-12-08, about 10:55 pm Pacific; certificates are checked as of then
var (
	awsRecorded = time.Date(2026, 12, 9, 6, 55, 0, 0, time.UTC)
	gcpRecorded = awsRecorded
)

var clouds = []struct {
	name        string
	measurement string
	signer      string
	recorded    time.Time
}{
	{"aws", awsMeasurement, "VLEK", awsRecorded},
	{"gcp", gcpMeasurement, "VCEK", gcpRecorded},
}

func cloudManifest(t *testing.T, cloud string) []byte {
	b, err := os.ReadFile("testdata/" + cloud + "-snp-BUILD.JSON")
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestCloudSNPEvidence(t *testing.T) {
	for _, c := range clouds {
		t.Run(c.name, func(t *testing.T) {
			exp := func(nonce []byte, key string) Expect {
				return Expect{Nonce: nonce, Manifest: cloudManifest(t, c.name), SNPMeasurements: []string{c.measurement},
					Now: c.recorded, TLSKey: key}
			}
			ev, nonce := load(t, c.name+"-snp")
			if ev.Platform.Type != "sev-snp" || ev.Quote != nil {
				t.Fatalf("platform %q", ev.Platform.Type)
			}
			r := Verify(ev, exp(nonce, tlsKey(t, c.name+"-snp")))
			if !r.OK() {
				t.Fatalf("failed: %q", failedChecks(r))
			}
			if !strings.Contains(strings.Join(checkTexts(r), "\n"), c.signer) {
				t.Fatalf("not signed by a %s: %q", c.signer, checkTexts(r))
			}

			// the same evidence held to the terminator's key: only the TLS key fails
			r = Verify(ev, exp(nonce, tlsKey(t, c.name+"-snp-terminator")))
			mustFail(t, r, "TLS key")
			if n := len(failedChecks(r)); n != 1 {
				t.Fatalf("want only the TLS key check to fail, failed: %q", failedChecks(r))
			}
			// through the terminator: genuine evidence, but the connection's key is not the server's
			ev2, nonce2 := load(t, c.name+"-snp-terminator")
			r = Verify(ev2, exp(nonce2, tlsKey(t, c.name+"-snp-terminator")))
			mustFail(t, r, "TLS key")
			if n := len(failedChecks(r)); n != 1 {
				t.Fatalf("terminator: want only the TLS key check to fail, failed: %q", failedChecks(r))
			}
			// a tampered model: only the model check fails
			ev2, nonce2 = load(t, c.name+"-snp-tampered")
			r = Verify(ev2, exp(nonce2, tlsKey(t, c.name+"-snp-tampered")))
			mustFail(t, r, "is the manifest's model")
			if n := len(failedChecks(r)); n != 1 {
				t.Fatalf("tampered: want only the model check to fail, failed: %q", failedChecks(r))
			}
			// ... and claiming the genuine digest breaks REPORT_DATA
			ev2.Events[3].SHA256 = ev.Events[3].SHA256
			mustFail(t, Verify(ev2, exp(nonce2, "")), "REPORT_DATA covers the measurements")

			// an old answer replayed to a new nonce
			mustFail(t, Verify(ev, exp(make([]byte, 32), "")), "REPORT_DATA starts with SHA-256(nonce)")
			// a flipped byte of the report (its measurement)
			ev, nonce = load(t, c.name+"-snp")
			ev.Platform.Report[0x90] ^= 1
			mustFail(t, Verify(ev, exp(nonce, "")), "chained to AMD's root")
			// another launch measurement pinned
			ev, nonce = load(t, c.name+"-snp")
			e := exp(nonce, "")
			e.SNPMeasurements = []string{strings.Repeat("00", 48)}
			mustFail(t, Verify(ev, e), "accepted one")
			// without the endorsement key, fetching off
			ev.Platform.VCEK, ev.Platform.VLEK = "", ""
			mustFail(t, Verify(ev, exp(nonce, "")), "chained to AMD's root")
		})
	}
}
