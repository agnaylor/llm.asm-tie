package main

import (
	"bytes"
	"fmt"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"
)

// A streaming client that stops reading must not hold the engine: the next
// request is served at once, not after WRITE_TIMEOUT.
func TestStalledStreamReaderDoesNotHoldEngine(t *testing.T) {
	big := strings.Repeat("x", 2048)
	toks := make([]string, 4000) // about 8 MB of events: more than the socket buffers hold
	for i := range toks {
		toks[i] = big
	}
	f := newFake(toks...)
	s, ts := newTestServer(t, f, func(c *Config) { c.WriteTimeout = 30 * time.Second })
	_ = s

	conn, err := net.Dial("tcp", strings.TrimPrefix(ts.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	conn.(*net.TCPConn).SetReadBuffer(4096)
	body := `{"messages":[{"role":"user","content":"hi"}],"max_tokens":4000,"stream":true}`
	fmt.Fprintf(conn, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", len(body), body)
	deadline := time.Now().Add(5 * time.Second)
	for { // wait until the stalled request has the engine
		f.mu.Lock()
		n := f.calls
		f.mu.Unlock()
		if n >= 1 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("first request never reached the engine")
		}
		time.Sleep(10 * time.Millisecond)
	}

	f2 := `{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}`
	t0 := time.Now()
	resp, err := (&http.Client{Timeout: 20 * time.Second}).Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader([]byte(f2)))
	if err != nil {
		t.Fatalf("second request: %v after %v", err, time.Since(t0))
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("second request: status %d", resp.StatusCode)
	}
	if d := time.Since(t0); d > 5*time.Second {
		t.Fatalf("second request waited %v behind a client that stopped reading", d)
	}
}
