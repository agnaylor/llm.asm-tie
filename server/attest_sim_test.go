//go:build tpmsim && attest

package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-tpm/tpm2/transport/simulator"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
)

// The HTTP path end to end on the TPM simulator, over TLS: the server
// measures its certificate's key at start; evidence from GET
// /v1/attestation verifies and its tls event is the key the client's
// connection was made with. Answers carry no receipt.
func TestAttestationHTTPSim(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) string {
		p := filepath.Join(dir, name)
		os.WriteFile(p, []byte(s), 0o644)
		return p
	}
	f := startTLS(t, newFake("Hel", "lo"), func(c *Config) {
		c.EnginePath = write("asm-llm", "engine")
		c.ModelPath = write("model.asmbin", "weights")
		c.BuildManifest = filepath.Join(dir, "none.json")
		c.Attest, c.AttestPCR, c.PromptMode = true, 15, "exact"
	}, nil)
	leaf := f.reloader.pinKey()
	if !bytes.Equal(attest.TLSKeyDigest(leaf), tlsKeyDigest(leaf)) {
		t.Fatal("the server and the attest package digest the TLS key differently")
	}
	files := attestFiles(f.cfg, leaf)
	if last := files[len(files)-1]; last.Name != "tls" || last.Path != f.cfg.TLSCert {
		t.Fatalf("files: %+v", files)
	}
	sim, err := simulator.OpenSimulator()
	if err != nil {
		t.Fatal(err)
	}
	d, err := attest.Open(sim, attest.Options{PCR: 15, Files: files, Arch: "amd64", Mode: "exact", AllowNoAzure: true})
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	f.srv.att = d
	c := f.client(false, nil)
	defer closeIdle(c)

	if r, _ := c.Get(f.url + "/v1/attestation?nonce=abcd"); r.StatusCode != http.StatusBadRequest {
		t.Fatalf("short nonce: %d", r.StatusCode)
	}
	nonce := []byte("0123456789abcdef0123456789abcdef")
	r, err := c.Get(f.url + "/v1/attestation?nonce=" + hex.EncodeToString(nonce))
	if err != nil || r.StatusCode != http.StatusOK {
		t.Fatalf("attestation: %v %v", err, r)
	}
	var ev attest.Evidence
	if err := json.NewDecoder(r.Body).Decode(&ev); err != nil {
		t.Fatal(err)
	}
	peer := hex.EncodeToString(attest.TLSKeyDigest(r.TLS.PeerCertificates[0]))
	res := verify.Verify(&ev, verify.Expect{Nonce: nonce, AllowNoPlatform: true, TLSKey: peer})
	if !res.OK() {
		t.Fatalf("evidence: %+v", res.Checks)
	}
	other := strings.Repeat("ab", 32)
	if verify.Verify(&ev, verify.Expect{Nonce: nonce, AllowNoPlatform: true, TLSKey: other}).OK() {
		t.Fatal("evidence verified against another TLS key")
	}

	for _, body := range []string{
		`{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}`,
		`{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true}`,
	} {
		resp, err := c.Post(f.url+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		buf.ReadFrom(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK || strings.Contains(buf.String(), "receipt") {
			t.Fatalf("%d %s", resp.StatusCode, buf.String())
		}
	}
}
