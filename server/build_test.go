package main

import (
	"io"
	"net/http"
	"os"
	"path/filepath"
	"testing"
)

func TestBuildManifest(t *testing.T) {
	dir := t.TempDir()
	if b, err := loadBuildManifest(filepath.Join(dir, "none.json")); err != nil || b != nil {
		t.Fatalf("missing file: %q, %v", b, err)
	}
	bad := filepath.Join(dir, "bad.json")
	os.WriteFile(bad, []byte("[1,2]"), 0o644)
	if _, err := loadBuildManifest(bad); err == nil {
		t.Fatal("a JSON array was taken")
	}
	big := filepath.Join(dir, "big.json")
	os.WriteFile(big, make([]byte, maxBuildManifest+1), 0o644)
	if _, err := loadBuildManifest(big); err == nil {
		t.Fatal("an oversized file was taken")
	}
	good := filepath.Join(dir, "BUILD.JSON")
	body := `{"schema":"tie-build/v1","model":{"sha256":"ab"}}` + "\n"
	os.WriteFile(good, []byte(body), 0o644)
	b, err := loadBuildManifest(good)
	if err != nil {
		t.Fatal(err)
	}

	s, ts := newTestServer(t, newFake("x"), nil)
	r, err := http.Get(ts.URL + "/v1/build")
	if err != nil {
		t.Fatal(err)
	}
	r.Body.Close()
	if r.StatusCode != http.StatusNotFound {
		t.Fatalf("no manifest: status %d", r.StatusCode)
	}
	s.build = b
	r, err = http.Get(ts.URL + "/v1/build")
	if err != nil {
		t.Fatal(err)
	}
	got, _ := io.ReadAll(r.Body)
	r.Body.Close()
	if r.StatusCode != http.StatusOK || string(got) != body || r.Header.Get("Content-Type") != "application/json" {
		t.Fatalf("status %d, %q, %q", r.StatusCode, got, r.Header.Get("Content-Type"))
	}
	r, _ = http.Post(ts.URL+"/v1/build", "application/json", nil)
	r.Body.Close()
	if r.StatusCode != http.StatusMethodNotAllowed && r.StatusCode != http.StatusNotFound {
		t.Fatalf("POST: status %d", r.StatusCode)
	}
}

func TestBuildManifestNeedsToken(t *testing.T) {
	s, ts := newTestServer(t, newFake("x"), func(c *Config) { c.APIKey = "k" })
	s.build = []byte(`{}`)
	r, err := http.Get(ts.URL + "/v1/build")
	if err != nil {
		t.Fatal(err)
	}
	r.Body.Close()
	if r.StatusCode != http.StatusUnauthorized {
		t.Fatalf("without the token: status %d", r.StatusCode)
	}
}
