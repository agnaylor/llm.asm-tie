//go:build tpmsim

// Tests against the TCG reference TPM (go-tpm-tools' simulator, cgo and
// libcrypto): go test -tags tpmsim ./internal/attest/ (make test-attest).

package verify

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"
	"github.com/google/go-tpm/tpm2/transport/simulator"

	"llm-asm/server/internal/attest"
)

type keepOpen struct{ transport.TPMCloser }

func (keepOpen) Close() error { return nil }

func openSim(t *testing.T) transport.TPMCloser {
	t.Helper()
	sim, err := simulator.OpenSimulator()
	if err != nil {
		t.Fatalf("simulator: %v", err)
	}
	t.Cleanup(func() { sim.Close() })
	return sim
}

type fixture struct {
	dir      string
	files    []attest.File
	manifest []byte
}

func writeFixture(t *testing.T, model, manifestModel string) fixture {
	t.Helper()
	dir := t.TempDir()
	w := func(name, s string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	ms := sha256.Sum256([]byte(manifestModel))
	man := fmt.Sprintf(`{"schema":"tie.build/v1","model":{"sha256":"%s"}}`, hex.EncodeToString(ms[:]))
	f := fixture{dir: dir, manifest: []byte(man)}
	f.files = []attest.File{
		{Name: "engine", Path: w("asm-llm", "engine bytes")},
		{Name: "server", Path: w("server", "server bytes")},
		{Name: "manifest", Path: w("BUILD.JSON", man), Optional: true},
		{Name: "model", Path: w("model.gguf", model)},
	}
	return f
}

func open(t *testing.T, tpm transport.TPMCloser, f fixture) *attest.Device {
	t.Helper()
	d, err := attest.Open(tpm, attest.Options{PCR: 15, Files: f.files, Arch: "amd64", AllowNoAzure: true})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	return d
}

// evidence goes through JSON, as it does on the wire.
func evidence(t *testing.T, d *attest.Device, nonce []byte, build []byte) *attest.Evidence {
	t.Helper()
	ev, err := d.Evidence(nonce, build)
	if err != nil {
		t.Fatalf("Evidence: %v", err)
	}
	b, err := json.Marshal(ev)
	if err != nil {
		t.Fatal(err)
	}
	var out attest.Evidence
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatal(err)
	}
	return &out
}

func failed(r *Result) []string {
	var out []string
	for _, c := range r.Checks {
		if c.Status == "FAIL" {
			out = append(out, c.What)
		}
	}
	return out
}

func wantOK(t *testing.T, r *Result) {
	t.Helper()
	if !r.OK() {
		t.Fatalf("verification failed: %q", failed(r))
	}
}

func wantFail(t *testing.T, r *Result, substr string) {
	t.Helper()
	for _, f := range failed(r) {
		if strings.Contains(f, substr) {
			return
		}
	}
	t.Fatalf("want a failed check containing %q, failed: %q", substr, failed(r))
}

func TestSimRoundTrip(t *testing.T) {
	f := writeFixture(t, "the weights", "the weights")
	d := open(t, openSim(t), f)
	defer d.Close()
	nonce := []byte("0123456789abcdef0123456789abcdef")
	ev := evidence(t, d, nonce, f.manifest)
	res := Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true})
	wantOK(t, res)
	// the manifest given by the client, the same bytes
	wantOK(t, Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true, Manifest: f.manifest}))
}

// A server on HTTPS measures its TLS key; a client holds it to the key its
// connection was made with.
func TestSimTLSKey(t *testing.T) {
	f := writeFixture(t, "w", "w")
	key := sha256.Sum256([]byte("the server's SubjectPublicKeyInfo"))
	f.files = append(f.files, attest.File{Name: "tls", Path: filepath.Join(f.dir, "cert.pem"), Digest: key[:]})
	tpm := openSim(t) // one simulator per process at a time
	d := open(t, keepOpen{tpm}, f)
	defer d.Close()
	nonce := []byte("n0123456789abcdef0123456789abcde")
	ev := evidence(t, d, nonce, f.manifest)
	if ev.Events[4].Name != "tls" || ev.Events[4].SHA256 != hex.EncodeToString(key[:]) {
		t.Fatalf("tls event: %+v", ev.Events)
	}
	wantOK(t, Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true}))
	wantOK(t, Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true, TLSKey: hex.EncodeToString(key[:])}))
	other := sha256.Sum256([]byte("a key in the middle"))
	wantFail(t, Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true, TLSKey: hex.EncodeToString(other[:])}), "TLS key")
	// a server without the tls event, asked over TLS
	g := writeFixture(t, "w", "w")
	d2 := open(t, keepOpen{tpm}, g)
	defer d2.Close()
	wantFail(t, Verify(evidence(t, d2, nonce, g.manifest), Expect{Nonce: nonce, AllowNoPlatform: true, TLSKey: hex.EncodeToString(key[:])}), "TLS key")
}

func TestSimTamperedModel(t *testing.T) {
	// the manifest names one model, the server loads another
	f := writeFixture(t, "other weights", "the weights")
	d := open(t, openSim(t), f)
	defer d.Close()
	nonce := []byte("nonce-for-tamper-test-0123456789")
	res := Verify(evidence(t, d, nonce, f.manifest), Expect{Nonce: nonce, AllowNoPlatform: true})
	wantFail(t, res, "is the manifest's model")
}

func TestSimWrongNonce(t *testing.T) {
	f := writeFixture(t, "w", "w")
	d := open(t, openSim(t), f)
	defer d.Close()
	ev := evidence(t, d, []byte("nonce one 0123456789abcdef012345"), f.manifest)
	res := Verify(ev, Expect{Nonce: []byte("nonce two 0123456789abcdef012345"), AllowNoPlatform: true})
	wantFail(t, res, "SHA-256(nonce)")
}

func TestSimNoPlatformRefused(t *testing.T) {
	f := writeFixture(t, "w", "w")
	d := open(t, openSim(t), f)
	defer d.Close()
	nonce := []byte("n0123456789abcdef0123456789abcde")
	wantFail(t, Verify(evidence(t, d, nonce, f.manifest), Expect{Nonce: nonce}), "platform report")
}

func TestSimForgedEvent(t *testing.T) {
	f := writeFixture(t, "real weights", "real weights")
	d := open(t, openSim(t), f)
	defer d.Close()
	nonce := []byte("n0123456789abcdef0123456789abcde")
	ev := evidence(t, d, nonce, f.manifest)
	s := sha256.Sum256([]byte("claimed weights"))
	ev.Events[3].SHA256 = hex.EncodeToString(s[:])
	wantFail(t, Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true}), "replay")
	// a forged PCR value no longer matches the quote's digest
	ev = evidence(t, d, nonce, f.manifest)
	ev.PCRs["15"] = strings.Repeat("00", 32)
	wantFail(t, Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true}), "quoted digest")
}

// Something extending the PCR after TIE: the evidence no longer replays.
func TestSimExtendedAfter(t *testing.T) {
	tpm := openSim(t)
	f := writeFixture(t, "w", "w")
	d := open(t, keepOpen{tpm}, f)
	defer d.Close()
	junk := sha256.Sum256([]byte("later"))
	if _, err := (tpm2.PCRExtend{
		PCRHandle: tpm2.AuthHandle{Handle: tpm2.TPMHandle(15), Auth: tpm2.PasswordAuth(nil)},
		Digests:   tpm2.TPMLDigestValues{Digests: []tpm2.TPMTHA{{HashAlg: tpm2.TPMAlgSHA256, Digest: junk[:]}}},
	}).Execute(tpm); err != nil {
		t.Fatal(err)
	}
	nonce := []byte("n0123456789abcdef0123456789abcde")
	wantFail(t, Verify(evidence(t, d, nonce, f.manifest), Expect{Nonce: nonce, AllowNoPlatform: true}), "replay")
}

// A second start on the same TPM (a container restart): the PCR does not
// start at zero; the evidence replays from the base it recorded.
func TestSimRestart(t *testing.T) {
	tpm := openSim(t)
	f := writeFixture(t, "w", "w")
	d1 := open(t, keepOpen{tpm}, f)
	d1.Close()
	d2 := open(t, keepOpen{tpm}, f)
	defer d2.Close()
	if hex.EncodeToString(d2.Base()) == strings.Repeat("00", 32) {
		t.Fatal("base is zero after a first start")
	}
	nonce := []byte("n0123456789abcdef0123456789abcde")
	wantOK(t, Verify(evidence(t, d2, nonce, f.manifest), Expect{Nonce: nonce, AllowNoPlatform: true}))
}

func TestSimNeedsAzureUnlessAllowed(t *testing.T) {
	f := writeFixture(t, "w", "w")
	if _, err := attest.Open(openSim(t), attest.Options{PCR: 15, Files: f.files}); err == nil {
		t.Fatal("opened a TPM without Azure's attestation key")
	}
}

func TestSimMissingModel(t *testing.T) {
	f := writeFixture(t, "w", "w")
	f.files[3].Path = filepath.Join(f.dir, "nope")
	if _, err := attest.Open(openSim(t), attest.Options{PCR: 15, Files: f.files, AllowNoAzure: true}); err == nil {
		t.Fatal("opened without the model file")
	}
}

func TestSimAbsentManifest(t *testing.T) {
	f := writeFixture(t, "w", "w")
	f.files[2].Path = filepath.Join(f.dir, "none.json")
	d := open(t, openSim(t), f)
	defer d.Close()
	nonce := []byte("n0123456789abcdef0123456789abcde")
	ev := evidence(t, d, nonce, nil)
	if !ev.Events[2].Absent {
		t.Fatal("manifest event not marked absent")
	}
	res := Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true})
	wantOK(t, res)
	// a client that expects a manifest sees it was not measured
	wantFail(t, Verify(ev, Expect{Nonce: nonce, AllowNoPlatform: true, Manifest: f.manifest}), "measured build manifest")
}
