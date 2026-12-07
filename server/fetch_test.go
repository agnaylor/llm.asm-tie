package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

var fetchBody = []byte(strings.Repeat("GGUF model bytes ", 100000)) // 1.7 MB

func fetchSum(b []byte) string { s := sha256.Sum256(b); return hex.EncodeToString(s[:]) }

// fileServer: serves body; cutAt > 0 cuts the first full answer after that
// many bytes; noRange ignores Range headers
func fileServer(t *testing.T, body []byte, cutAt int, noRange bool) (*httptest.Server, *atomic.Int32, *atomic.Int32) {
	var gets, ranges atomic.Int32
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/model.gguf" {
			http.NotFound(w, r)
			return
		}
		n := gets.Add(1)
		from := 0
		if rg := r.Header.Get("Range"); rg != "" && !noRange {
			ranges.Add(1)
			fmt.Sscanf(rg, "bytes=%d-", &from)
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", from, len(body)-1, len(body)))
			w.Header().Set("Content-Length", fmt.Sprint(len(body)-from))
			w.WriteHeader(http.StatusPartialContent)
			w.Write(body[from:])
			return
		}
		w.Header().Set("Content-Length", fmt.Sprint(len(body)))
		if cutAt > 0 && n == 1 {
			w.Write(body[:cutAt])
			if hj, ok := w.(http.Hijacker); ok {
				if c, _, err := hj.Hijack(); err == nil {
					c.Close()
				}
			}
			return
		}
		w.Write(body)
	}))
	t.Cleanup(srv.Close)
	return srv, &gets, &ranges
}

func quietLog() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

func TestFetchDownloadsAndChecks(t *testing.T) {
	srv, gets, _ := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	var p fetchProgress
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &p); err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(fetchBody) {
		t.Fatal("file differs")
	}
	if _, err := os.Stat(path + ".part"); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("part left behind")
	}
	// second start: the marker matches, nothing downloaded
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &p); err != nil {
		t.Fatal(err)
	}
	if gets.Load() != 1 {
		t.Fatalf("%d GETs", gets.Load())
	}
}

func TestFetchContinuesCutDownload(t *testing.T) {
	srv, gets, ranges := fileServer(t, fetchBody, 700000, false)
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: int64(len(fetchBody)), Path: path}
	var p fetchProgress
	if err := download(context.Background(), s, srv.Client(), quietLog(), &p); err == nil {
		t.Fatal("cut download reported done")
	}
	if st, err := os.Stat(path + ".part"); err != nil || st.Size() == 0 {
		t.Fatalf("no part kept: %v", err)
	}
	if err := download(context.Background(), s, srv.Client(), quietLog(), &p); err != nil {
		t.Fatal(err)
	}
	if gets.Load() != 2 || ranges.Load() != 1 {
		t.Fatalf("%d GETs, %d with Range", gets.Load(), ranges.Load())
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(fetchBody) {
		t.Fatal("file differs")
	}
}

func TestFetchStartsOverWithoutRange(t *testing.T) {
	srv, _, _ := fileServer(t, fetchBody, 0, true)
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path+".part", []byte("stale bytes"), 0o644)
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Path: path}
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{}); err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(fetchBody) {
		t.Fatal("file differs")
	}
}

func TestFetchRefusesWrongHash(t *testing.T) {
	srv, gets, _ := fileServer(t, fetchBody, 0, false)
	path := filepath.Join(t.TempDir(), "m.gguf")
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum([]byte("other")), Path: path}
	err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{})
	if err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("err %v", err)
	}
	if gets.Load() != 1 {
		t.Fatalf("retried a wrong file: %d GETs", gets.Load())
	}
	for _, f := range []string{path, path + ".part"} {
		if _, err := os.Stat(f); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s left behind", f)
		}
	}
}

func TestFetchRefusesWrongSizeAnd404(t *testing.T) {
	srv, _, _ := fileServer(t, fetchBody, 0, false)
	dir := t.TempDir()
	s := fetchSpec{URL: srv.URL + "/model.gguf", SHA256: fetchSum(fetchBody), Size: 1000, Path: filepath.Join(dir, "a")}
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{}); !errors.Is(err, errFatal) {
		t.Fatalf("too long: %v", err)
	}
	s = fetchSpec{URL: srv.URL + "/nothing", SHA256: fetchSum(fetchBody), Path: filepath.Join(dir, "b")}
	if err := ensureModel(context.Background(), s, srv.Client(), quietLog(), &fetchProgress{}); !errors.Is(err, errFatal) {
		t.Fatalf("404: %v", err)
	}
}

func TestFetchExistingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(path, fetchBody, 0o644)
	s := fetchSpec{URL: "https://unused.invalid/m.gguf", SHA256: fetchSum(fetchBody), Path: path}
	if err := ensureModel(context.Background(), s, nil, quietLog(), &fetchProgress{}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path + ".sha256"); err != nil {
		t.Fatal("no marker")
	}
	// another file under the name: refused, left alone; the old marker no longer matches
	os.WriteFile(path, []byte("something else entirely"), 0o644)
	err := ensureModel(context.Background(), s, nil, quietLog(), &fetchProgress{})
	if err == nil || !strings.Contains(err.Error(), "not the pinned") {
		t.Fatalf("err %v", err)
	}
	if b, _ := os.ReadFile(path); string(b) != "something else entirely" {
		t.Fatal("file was touched")
	}
}

func TestFetchSpecChecks(t *testing.T) {
	good := fetchSum(nil)
	for _, s := range []fetchSpec{
		{URL: "http://example.com/m", SHA256: good, Path: "/m"},
		{URL: "https://example.com/m", SHA256: "abc", Path: "/m"},
		{URL: "https://example.com/m", SHA256: strings.ToUpper(good), Path: "/m"},
		{URL: "https://example.com/m", SHA256: good, Path: "/m", Size: -1},
	} {
		if s.check() == nil {
			t.Errorf("accepted %+v", s)
		}
	}
}

func TestFetchHandler(t *testing.T) {
	var p fetchProgress
	p.want.Store(200)
	p.have.Store(50)
	h := fetchHandler(&p)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/healthz", nil))
	if rec.Code != 200 {
		t.Fatal(rec.Code)
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/readyz", nil))
	if rec.Code != 503 || !strings.Contains(rec.Body.String(), "25.0%") {
		t.Fatal(rec.Code, rec.Body.String())
	}
}
