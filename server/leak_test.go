package main

import (
	"bufio"
	"context"
	"errors"
	"net/http"
	"runtime"
	"strings"
	"testing"
	"time"
)

// Clients that hang up in the middle of a stream, while queued and in the
// middle of a non-streamed answer leave no goroutine behind: not the
// stream's writer, not the engine's frame loop, not the connection.
func TestNoGoroutineLeakOnDisconnect(t *testing.T) {
	sup, pool := newSlotSupervisor(t, "slots:2", 2)
	s, ts := newTestServer(t, pool, func(c *Config) { c.QueueSize = 4 })
	tr := &http.Transport{DisableKeepAlives: true}
	client := &http.Client{Transport: tr}
	settle := func() int {
		for deadline := time.Now().Add(5 * time.Second); ; {
			if s.queue.InFlight() == 0 && s.queue.Depth() == 0 && sup.SlotsBusy() == 0 {
				break
			}
			if time.Now().After(deadline) {
				t.Fatalf("not idle: in flight %d, waiting %d, busy %d", s.queue.InFlight(), s.queue.Depth(), sup.SlotsBusy())
			}
			time.Sleep(5 * time.Millisecond)
		}
		tr.CloseIdleConnections()
		time.Sleep(100 * time.Millisecond)
		return runtime.NumGoroutine()
	}
	do := func(stream bool, after time.Duration) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		body := `{"messages":[{"role":"user","content":"hi"}],"max_tokens":400,"stream":false}`
		if stream {
			body = strings.Replace(body, `"stream":false`, `"stream":true`, 1)
		}
		req, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		go func() {
			time.Sleep(after)
			cancel()
		}()
		resp, err := client.Do(req)
		if err != nil {
			return
		}
		defer resp.Body.Close()
		r := bufio.NewReader(resp.Body)
		for {
			if _, err := r.ReadString('\n'); err != nil {
				return
			}
		}
	}
	base := settle()
	for round := range 3 {
		done := make(chan struct{})
		for i := range 6 { // two run, four wait in the queue; all hang up
			go func() {
				defer func() { done <- struct{}{} }()
				do(i%2 == 0, time.Duration(50+20*i)*time.Millisecond)
			}()
		}
		for range 6 {
			<-done
		}
		if n := settle(); n > base+2 {
			buf := make([]byte, 1<<20)
			t.Fatalf("round %d: %d goroutines, %d before\n%s", round, n, base, buf[:runtime.Stack(buf, true)])
		}
	}
}

// A request whose context ended before it got its slot is not sent to the
// engine at all.
func TestEndedRequestNotStarted(t *testing.T) {
	sup, _ := newSlotSupervisor(t, "slots:2", 2)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	d, err := sup.View(0).Generate(ctx, simpleReq(5), func(uint32, []byte) error {
		t.Error("token from a request that had ended")
		return nil
	})
	if d != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("got %+v %v, want context.Canceled and no DONE", d, err)
	}
}
