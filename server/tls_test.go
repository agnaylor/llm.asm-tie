package main

// TLS tests. Every certificate is generated here and lives in the test's
// temporary directory.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/json"
	"encoding/pem"
	"io"
	"log/slog"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type testCA struct {
	cert *x509.Certificate
	key  *ecdsa.PrivateKey
	pem  []byte
}

var testSerial int64

func newTestCA(t *testing.T, name string) *testCA {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	testSerial++
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(testSerial), Subject: pkix.Name{CommonName: name},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	cert, _ := x509.ParseCertificate(der)
	return &testCA{cert, key, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})}
}

// issue -> (certificate PEM, key PEM) of a leaf for 127.0.0.1, usable as a
// server and as a client certificate.
func (ca *testCA) issue(t *testing.T, name string) ([]byte, []byte) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	return ca.issueFor(t, name, key)
}

// issueFor: the same for a given key (a renewal).
func (ca *testCA) issueFor(t *testing.T, name string, key *ecdsa.PrivateKey) ([]byte, []byte) {
	t.Helper()
	testSerial++
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(testSerial), Subject: pkix.Name{CommonName: name},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		KeyUsage:    x509.KeyUsageDigitalSignature,
		ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		IPAddresses: []net.IP{net.IPv4(127, 0, 0, 1)},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca.cert, &key.PublicKey, ca.key)
	if err != nil {
		t.Fatal(err)
	}
	keyDER, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER})
}

func writeFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
}

type lockedBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *lockedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *lockedBuffer) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

type tlsFixture struct {
	srv      *Server
	hs       *http.Server
	cfg      Config
	url      string
	ca       *testCA
	reloader *certReloader
	logs     *lockedBuffer
}

// startTLS runs the server the way main does (newTLSConfig, newHTTPServer,
// serve) on a loopback port, with a certificate from a new CA.
func startTLS(t *testing.T, eng Engine, mod func(*Config), tune func(*http.Server)) *tlsFixture {
	t.Helper()
	dir := t.TempDir()
	f := &tlsFixture{ca: newTestCA(t, "server CA"), logs: &lockedBuffer{}}
	certPEM, keyPEM := f.ca.issue(t, "server")
	cfg := testConfig()
	cfg.TLSCert, cfg.TLSKey = filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key")
	cfg.TLSReload = 20 * time.Millisecond
	writeFile(t, cfg.TLSCert, certPEM)
	writeFile(t, cfg.TLSKey, keyPEM)
	if mod != nil {
		mod(&cfg)
	}
	log := slog.New(slog.NewTextHandler(f.logs, nil))
	tc, r, err := newTLSConfig(cfg, log)
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	cfg.Listen = ln.Addr().String()
	f.srv = NewServer(cfg, eng, log)
	ctx, cancel := context.WithCancel(context.Background())
	f.hs = newHTTPServer(cfg, f.srv.Handler(), tc, ctx, log)
	if tune != nil {
		tune(f.hs)
	}
	go serve(f.hs, ln)
	t.Cleanup(func() {
		cancel()
		f.hs.Close()
	})
	f.cfg, f.reloader, f.url = cfg, r, "https://"+cfg.Listen
	return f
}

// client -> an HTTP client that trusts the fixture's CA; h2 selects HTTP/2
// or HTTP/1.1; clientCert, if any, is presented to the server.
func (f *tlsFixture) client(h2 bool, clientCert *tls.Certificate) *http.Client {
	pool := x509.NewCertPool()
	pool.AddCert(f.ca.cert)
	tc := &tls.Config{RootCAs: pool}
	if clientCert != nil {
		tc.Certificates = []tls.Certificate{*clientCert}
	}
	return &http.Client{Timeout: 10 * time.Second, Transport: &http.Transport{TLSClientConfig: tc, ForceAttemptHTTP2: h2}}
}

func closeIdle(c *http.Client) { c.Transport.(*http.Transport).CloseIdleConnections() }

func getBody(t *testing.T, c *http.Client, url string) (*http.Response, string) {
	t.Helper()
	resp, err := c.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp, string(b)
}

const chatBody = `{"messages":[{"role":"user","content":"hi"}]}`
const streamBody = `{"messages":[{"role":"user","content":"hi"}],"stream":true}`

func protoName(h2 bool) string {
	if h2 {
		return "HTTP/2"
	}
	return "HTTP/1.1"
}

func TestTLSRequests(t *testing.T) {
	eng := newFake("Hel", "lo")
	f := startTLS(t, eng, nil, nil)
	for _, h2 := range []bool{false, true} {
		c := f.client(h2, nil)
		resp, body := getBody(t, c, f.url+"/healthz")
		if resp.StatusCode != 200 || body != "ok\n" {
			t.Errorf("%s healthz %d %q", protoName(h2), resp.StatusCode, body)
		}
		if resp.TLS == nil || resp.TLS.Version != tls.VersionTLS13 {
			t.Errorf("%s: not TLS 1.3: %+v", protoName(h2), resp.TLS)
		}
		if (resp.ProtoMajor == 2) != h2 {
			t.Errorf("want %s, got %s", protoName(h2), resp.Proto)
		}
		if resp, body = getBody(t, c, f.url+"/readyz"); resp.StatusCode != 200 || body != "ready\n" {
			t.Errorf("%s readyz %d %q", protoName(h2), resp.StatusCode, body)
		}
		eng.ready.Store(false)
		if resp, _ = getBody(t, c, f.url+"/readyz"); resp.StatusCode != 503 {
			t.Errorf("%s readyz %d while engine down", protoName(h2), resp.StatusCode)
		}
		eng.ready.Store(true)
		if resp, body = getBody(t, c, f.url+"/v1/models"); resp.StatusCode != 200 || !strings.Contains(body, `"qwen3-0.6b"`) {
			t.Errorf("%s models %d %q", protoName(h2), resp.StatusCode, body)
		}
		if resp, body = getBody(t, c, f.url+"/metrics"); resp.StatusCode != 200 || !strings.Contains(body, "asmllm_engine_up 1") {
			t.Errorf("%s metrics %d", protoName(h2), resp.StatusCode)
		}
		resp, err := c.Post(f.url+"/v1/chat/completions", "application/json", strings.NewReader(chatBody))
		if err != nil {
			t.Fatal(err)
		}
		var m map[string]any
		json.NewDecoder(resp.Body).Decode(&m)
		resp.Body.Close()
		if resp.StatusCode != 200 || m["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)["content"] != "Hello" {
			t.Errorf("%s chat %d %v", protoName(h2), resp.StatusCode, m)
		}
		closeIdle(c)
	}

	// TLS 1.2 is accepted, TLS 1.1 is not
	for _, v := range []uint16{tls.VersionTLS12, tls.VersionTLS11} {
		c := f.client(false, nil)
		tc := c.Transport.(*http.Transport).TLSClientConfig
		tc.MinVersion, tc.MaxVersion = tls.VersionTLS10, v
		resp, err := c.Get(f.url + "/healthz")
		if err == nil {
			resp.Body.Close()
		}
		if (err == nil) != (v == tls.VersionTLS12) {
			t.Errorf("TLS version %#x: err %v", v, err)
		}
		closeIdle(c)
	}

	// a client that does not trust the CA refuses the certificate
	if resp, err := (&http.Client{Transport: &http.Transport{}}).Get(f.url + "/healthz"); err == nil {
		resp.Body.Close()
		t.Error("certificate of an unknown CA accepted")
	}
	// plain HTTP on the TLS port gets no API answer
	if resp, err := http.Get("http://" + f.cfg.Listen + "/healthz"); err == nil {
		resp.Body.Close()
		if resp.StatusCode == 200 {
			t.Error("plain HTTP answered on the TLS port")
		}
	}
}

// Streaming over TLS, HTTP/1.1 and HTTP/2: chunks arrive while the engine is
// still generating, a stream may last longer than the server's ReadTimeout,
// and a client that goes away cancels the engine request.
func TestTLSStreaming(t *testing.T) {
	for _, h2 := range []bool{false, true} {
		eng := newFake(strings.Split(strings.Repeat("y", 12), "")...)
		eng.delay = 50 * time.Millisecond
		f := startTLS(t, eng, nil, func(hs *http.Server) { hs.ReadTimeout = 200 * time.Millisecond })
		c := f.client(h2, nil)
		t0 := time.Now()
		resp, err := c.Post(f.url+"/v1/chat/completions", "application/json", strings.NewReader(streamBody))
		if err != nil {
			t.Fatal(err)
		}
		if (resp.ProtoMajor == 2) != h2 {
			t.Errorf("want %s, got %s", protoName(h2), resp.Proto)
		}
		if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
			t.Errorf("%s content type %q", protoName(h2), ct)
		}
		br := bufio.NewReader(resp.Body)
		var events []string
		var third time.Duration
		for {
			line, err := br.ReadString('\n')
			if line = strings.TrimSpace(line); strings.HasPrefix(line, "data: ") {
				events = append(events, strings.TrimPrefix(line, "data: "))
				if len(events) == 3 {
					third = time.Since(t0)
				}
			}
			if err != nil {
				break
			}
		}
		total := time.Since(t0)
		resp.Body.Close()
		// role chunk + 12 tokens + finish chunk + [DONE]
		if len(events) != 15 || events[len(events)-1] != "[DONE]" || !strings.Contains(events[len(events)-2], `"finish_reason":"stop"`) {
			t.Fatalf("%s: events %q", protoName(h2), events)
		}
		if total < 600*time.Millisecond {
			t.Errorf("%s: stream took %s, expected at least 600ms", protoName(h2), total)
		}
		if third > total/2 {
			t.Errorf("%s: third event after %s of %s: not streamed", protoName(h2), third, total)
		}

		// client goes away mid-stream
		ctx, cancel := context.WithCancel(context.Background())
		req, _ := http.NewRequestWithContext(ctx, "POST", f.url+"/v1/chat/completions", strings.NewReader(streamBody))
		resp, err = c.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		br = bufio.NewReader(resp.Body)
		for i := 0; i < 4; i++ {
			if _, err := br.ReadString('\n'); err != nil {
				t.Fatal(err)
			}
		}
		cancel()
		resp.Body.Close()
		deadline := time.Now().Add(5 * time.Second)
		var mb strings.Builder
		for time.Now().Before(deadline) {
			mb.Reset()
			f.srv.metrics.Write(&mb)
			if f.srv.queue.InFlight() == 0 && strings.Contains(mb.String(), "asmllm_cancelled_total 1") {
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		if f.srv.queue.InFlight() != 0 || !strings.Contains(mb.String(), "asmllm_cancelled_total 1") {
			t.Errorf("%s: request not cancelled after the client left", protoName(h2))
		}
		eng.mu.Lock()
		calls := eng.calls
		eng.mu.Unlock()
		if calls != 2 {
			t.Errorf("%s: %d engine calls", protoName(h2), calls)
		}
		closeIdle(c)
	}
}

func TestTLSClientCert(t *testing.T) {
	clientCA := newTestCA(t, "client CA")
	otherCA := newTestCA(t, "other CA")
	pair := func(ca *testCA) *tls.Certificate {
		c, k := ca.issue(t, "client")
		cert, err := tls.X509KeyPair(c, k)
		if err != nil {
			t.Fatal(err)
		}
		return &cert
	}
	eng := newFake("Hel", "lo")
	f := startTLS(t, eng, func(c *Config) {
		c.TLSClientCA = filepath.Join(filepath.Dir(c.TLSCert), "clients.pem")
		writeFile(t, c.TLSClientCA, clientCA.pem)
	}, nil)
	for _, h2 := range []bool{false, true} {
		// no certificate: health endpoints only
		c := f.client(h2, nil)
		if resp, body := getBody(t, c, f.url+"/healthz"); resp.StatusCode != 200 || body != "ok\n" {
			t.Errorf("%s healthz without a certificate: %d", protoName(h2), resp.StatusCode)
		}
		if resp, body := getBody(t, c, f.url+"/readyz"); resp.StatusCode != 200 || body != "ready\n" {
			t.Errorf("%s readyz without a certificate: %d", protoName(h2), resp.StatusCode)
		}
		for _, path := range []string{"/v1/models", "/metrics", "/nothing"} {
			if resp, body := getBody(t, c, f.url+path); resp.StatusCode != 401 || !strings.Contains(body, "client_certificate_required") {
				t.Errorf("%s %s without a certificate: %d %q", protoName(h2), path, resp.StatusCode, body)
			}
		}
		resp, err := c.Post(f.url+"/v1/chat/completions", "application/json", strings.NewReader(chatBody))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != 401 {
			t.Errorf("%s chat without a certificate: %d", protoName(h2), resp.StatusCode)
		}
		closeIdle(c)

		// certificate of another CA, sent although the server did not ask
		// for that CA: the handshake fails, also for the health endpoints
		c = f.client(h2, nil)
		wrong := pair(otherCA)
		c.Transport.(*http.Transport).TLSClientConfig.GetClientCertificate =
			func(*tls.CertificateRequestInfo) (*tls.Certificate, error) { return wrong, nil }
		if resp, err := c.Get(f.url + "/healthz"); err == nil {
			resp.Body.Close()
			t.Errorf("%s: certificate of another CA accepted (%d)", protoName(h2), resp.StatusCode)
		}
		closeIdle(c)

		// certificate of the configured CA
		c = f.client(h2, pair(clientCA))
		if resp, body := getBody(t, c, f.url+"/v1/models"); resp.StatusCode != 200 || !strings.Contains(body, `"qwen3-0.6b"`) {
			t.Errorf("%s models with a certificate: %d %q", protoName(h2), resp.StatusCode, body)
		}
		resp, err = c.Post(f.url+"/v1/chat/completions", "application/json", strings.NewReader(streamBody))
		if err != nil {
			t.Fatal(err)
		}
		ev := readSSE(t, resp.Body)
		resp.Body.Close()
		if (resp.ProtoMajor == 2) != h2 || len(ev) != 5 || ev[len(ev)-1] != "[DONE]" {
			t.Errorf("%s stream with a certificate: %s %q", protoName(h2), resp.Proto, ev)
		}
		closeIdle(c)
	}
	eng.mu.Lock()
	calls := eng.calls
	eng.mu.Unlock()
	if calls != 2 {
		t.Errorf("engine called %d times, want 2 (the requests with a certificate)", calls)
	}
	// the container health check has no certificate either
	if code := probe(f.cfg); code != 0 {
		t.Errorf("probe with client certificates required: %d", code)
	}
}

func TestTLSReload(t *testing.T) {
	f := startTLS(t, newFake("x"), nil, nil)
	served := func() string {
		t.Helper()
		c := f.client(false, nil)
		defer closeIdle(c)
		resp, err := c.Get(f.url + "/healthz")
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.TLS.PeerCertificates[0].Subject.CommonName
	}
	failures := func() int { return strings.Count(f.logs.String(), "tls certificate reload failed") }
	if cn := served(); cn != "server" {
		t.Fatalf("serving %q", cn)
	}
	oldCert, _ := os.ReadFile(f.cfg.TLSCert)

	// unchanged files: nothing happens, nothing is logged
	f.reloader.check()
	if s := f.logs.String(); strings.Contains(s, "tls certificate") {
		t.Fatalf("log after a check without a change:\n%s", s)
	}

	// a broken certificate file: the old certificate stays, one log line
	writeFile(t, f.cfg.TLSCert, []byte("not a certificate\n"))
	for i := 0; i < 3; i++ {
		f.reloader.check()
	}
	if cn := served(); cn != "server" || failures() != 1 {
		t.Fatalf("after a broken file: serving %q, %d failure lines\n%s", cn, failures(), f.logs.String())
	}

	// a new certificate with the old key (a renewal half written): kept, one more line
	newCert, newKey := f.ca.issue(t, "renewed")
	writeFile(t, f.cfg.TLSCert, newCert)
	for i := 0; i < 3; i++ {
		f.reloader.check()
	}
	if cn := served(); cn != "server" || failures() != 2 {
		t.Fatalf("after a mismatched pair: serving %q, %d failure lines\n%s", cn, failures(), f.logs.String())
	}

	// a missing file: kept, one more line
	if err := os.Remove(f.cfg.TLSKey); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		f.reloader.check()
	}
	if cn := served(); cn != "server" || failures() != 3 {
		t.Fatalf("after a missing key: serving %q, %d failure lines\n%s", cn, failures(), f.logs.String())
	}

	// the matching key arrives: the timer picks the pair up without a restart
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go f.reloader.watch(ctx, f.cfg.TLSReload)
	writeFile(t, f.cfg.TLSKey, newKey)
	deadline := time.Now().Add(5 * time.Second)
	for served() != "renewed" {
		if time.Now().After(deadline) {
			t.Fatalf("new certificate not served\n%s", f.logs.String())
		}
		time.Sleep(10 * time.Millisecond)
	}
	if failures() != 3 || strings.Count(f.logs.String(), "tls certificate reloaded") != 1 {
		t.Fatalf("log after the reload:\n%s", f.logs.String())
	}
	if bytes.Equal(oldCert, newCert) {
		t.Fatal("test certificates are equal")
	}
}

// With attestation the key measured at start is pinned: a renewal for the
// same key is taken, a certificate for another key is not.
func TestTLSReloadPinnedKey(t *testing.T) {
	f := startTLS(t, newFake("x"), nil, nil)
	leaf := f.reloader.pinKey()
	if leaf == nil || !bytes.Equal(tlsKeyDigest(leaf), tlsKeyDigest(f.reloader.cur.Load().Leaf)) {
		t.Fatal("pinKey did not return the serving certificate")
	}
	keyPEM, _ := os.ReadFile(f.cfg.TLSKey)
	b, _ := pem.Decode(keyPEM)
	k, err := x509.ParsePKCS8PrivateKey(b.Bytes)
	if err != nil {
		t.Fatal(err)
	}
	// another key: refused, the measured certificate stays
	c2, k2 := f.ca.issue(t, "other key")
	writeFile(t, f.cfg.TLSCert, c2)
	writeFile(t, f.cfg.TLSKey, k2)
	f.reloader.check()
	if cn := f.reloader.cur.Load().Leaf.Subject.CommonName; cn != "server" || !strings.Contains(f.logs.String(), "reload refused") {
		t.Fatalf("serving %q after a new key\n%s", cn, f.logs.String())
	}
	// a renewal of the measured key: taken
	c3, k3 := f.ca.issueFor(t, "renewed", k.(*ecdsa.PrivateKey))
	writeFile(t, f.cfg.TLSCert, c3)
	writeFile(t, f.cfg.TLSKey, k3)
	f.reloader.check()
	if cn := f.reloader.cur.Load().Leaf.Subject.CommonName; cn != "renewed" {
		t.Fatalf("renewal not taken: serving %q\n%s", cn, f.logs.String())
	}
}

func TestTLSConfigErrors(t *testing.T) {
	for _, name := range []string{"TLS_CERT", "TLS_KEY", "TLS_CLIENT_CA", "TLS_RELOAD"} {
		t.Setenv(name, "")
		os.Unsetenv(name) // restored by t.Setenv's cleanup
	}
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || c.TLSCert != "" || c.TLSKey != "" || c.TLSClientCA != "" || c.TLSReload != 30*time.Second {
		t.Fatalf("defaults: %v %+v", err, c)
	}
	if tc, r, err := newTLSConfig(c, slog.Default()); tc != nil || r != nil || err != nil {
		t.Fatalf("TLS without a certificate: %v %v %v", tc, r, err)
	}
	for _, bad := range [][]string{
		{"-tls-cert", "a.crt"},
		{"-tls-key", "a.key"},
		{"-tls-client-ca", "ca.pem"},
		{"-tls-cert", "a.crt", "-tls-client-ca", "ca.pem"},
		{"-tls-cert", "a.crt", "-tls-key", "a.key", "-tls-reload", "0s"},
		{"-tls-reload", "x"},
	} {
		if _, _, err := parseConfig(bad, io.Discard); err == nil {
			t.Errorf("accepted %v", bad)
		}
	}
	c, _, err = parseConfig([]string{"-tls-cert", "a.crt", "-tls-key", "a.key", "-tls-client-ca", "ca.pem", "-tls-reload", "5s"}, io.Discard)
	if err != nil || c.TLSCert != "a.crt" || c.TLSKey != "a.key" || c.TLSClientCA != "ca.pem" || c.TLSReload != 5*time.Second {
		t.Fatalf("flags: %v %+v", err, c)
	}
	t.Setenv("TLS_KEY", "env.key")
	if _, _, err := parseConfig(nil, io.Discard); err == nil {
		t.Error("TLS_KEY without TLS_CERT accepted")
	}
	t.Setenv("TLS_CERT", "env.crt")
	t.Setenv("TLS_RELOAD", "2m")
	c, _, err = parseConfig([]string{"-tls-cert", "flag.crt"}, io.Discard)
	if err != nil || c.TLSCert != "flag.crt" || c.TLSKey != "env.key" || c.TLSReload != 2*time.Minute {
		t.Fatalf("environment: %v %+v", err, c)
	}

	// files that are missing or hold no usable material stop the start
	dir := t.TempDir()
	ca := newTestCA(t, "CA")
	certPEM, keyPEM := ca.issue(t, "server")
	_, otherKey := ca.issue(t, "other")
	crt, key, empty := filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key"), filepath.Join(dir, "empty.pem")
	other := filepath.Join(dir, "other.key")
	writeFile(t, crt, certPEM)
	writeFile(t, key, keyPEM)
	writeFile(t, other, otherKey)
	writeFile(t, empty, []byte("nothing\n"))
	for _, bad := range []Config{
		{TLSCert: filepath.Join(dir, "missing.crt"), TLSKey: key},
		{TLSCert: crt, TLSKey: filepath.Join(dir, "missing.key")},
		{TLSCert: crt, TLSKey: other},
		{TLSCert: empty, TLSKey: key},
		{TLSCert: crt, TLSKey: key, TLSClientCA: filepath.Join(dir, "missing.pem")},
		{TLSCert: crt, TLSKey: key, TLSClientCA: empty},
	} {
		if _, _, err := newTLSConfig(bad, slog.Default()); err == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	tc, r, err := newTLSConfig(Config{TLSCert: crt, TLSKey: key, TLSClientCA: crt}, slog.Default())
	if err != nil || r == nil || tc.MinVersion != tls.VersionTLS12 || tc.CipherSuites != nil || tc.ClientCAs == nil {
		t.Fatalf("valid files: %v %+v", err, tc)
	}
}

func TestProbeTLS(t *testing.T) {
	eng := newFake("x")
	f := startTLS(t, eng, nil, nil)
	if code := probe(f.cfg); code != 0 {
		t.Errorf("probe of a ready server: %d", code)
	}
	eng.ready.Store(false)
	if code := probe(f.cfg); code != 1 {
		t.Errorf("probe while the engine is down: %d", code)
	}
	plain := f.cfg
	plain.TLSCert, plain.TLSKey = "", ""
	if code := probe(plain); code != 1 {
		t.Errorf("plain HTTP probe of a TLS port: %d", code)
	}
}
