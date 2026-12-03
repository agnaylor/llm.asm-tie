package main

// Worker slots against the real engine (integration_test.go's environment):
// chat requests sent at once to the slots of one engine give the answers
// they give one at a time, and a SCORE sent while they run gives the scores
// it gives alone.
// Skipped when the engine runs one slot (x86, or a CPU without i8mm).

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func startRealSlots(t *testing.T, e itEnv, slots int) (*Supervisor, *httptest.Server) {
	t.Helper()
	cfg := testConfig()
	cfg.CtxLen = 512
	cfg.RequestTimeout = 5 * time.Minute
	cfg.MaxBodyBytes = 1 << 20
	cfg.QueueSize = 8
	cfg.Slots = slots
	argv := append(append([]string{}, e.run...), e.engine, "-m", e.model, "-c", "512", "-t", "2",
		"--slots", strconv.Itoa(slots), "--worker")
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	sup := NewSupervisor(SupervisorConfig{Argv: argv, StartupTimeout: time.Minute, CancelTimeout: 30 * time.Second,
		StopTimeout: 10 * time.Second, BackoffMin: 100 * time.Millisecond, BackoffMax: time.Second,
		StableAfter: time.Minute, Slots: slots}, NewReaper(false), log)
	go sup.Run()
	var ws []poolWorker
	for i := range slots {
		ws = append(ws, sup.View(i))
	}
	srv := NewServer(cfg, NewPool(ws), log)
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(func() {
		ts.Close()
		sup.Stop()
	})
	deadline := time.Now().Add(time.Minute)
	for !sup.Ready() {
		if time.Now().After(deadline) {
			t.Fatal("engine not ready within a minute")
		}
		time.Sleep(20 * time.Millisecond)
	}
	return sup, ts
}

func chatOnce(ts *httptest.Server, body string) (string, error) {
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 {
		return "", fmt.Errorf("status %d: %s", resp.StatusCode, raw)
	}
	var m struct {
		Choices []struct {
			Message      struct{ Content string } `json:"message"`
			FinishReason string                   `json:"finish_reason"`
		} `json:"choices"`
		Usage map[string]int `json:"usage"`
	}
	if err := json.Unmarshal(raw, &m); err != nil || len(m.Choices) != 1 {
		return "", fmt.Errorf("body %q: %v", raw, err)
	}
	return fmt.Sprintf("%q %s %d/%d", m.Choices[0].Message.Content, m.Choices[0].FinishReason,
		m.Usage["prompt_tokens"], m.Usage["completion_tokens"]), nil
}

func TestIntegrationSlots(t *testing.T) {
	e := integrationEnv(t)
	sup, ts := startRealSlots(t, e, 4)
	if sup.Slots() < 4 {
		t.Skipf("engine runs %d slot(s)", sup.Slots())
	}
	bodies := []string{
		`{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":12}`,
		`{"messages":[{"role":"user","content":"Write a short poem about the sea."}],"max_tokens":16,"temperature":0.8,"top_p":0.9,"seed":5}`,
		`{"messages":[{"role":"user","content":"Count to ten."}],"max_tokens":10}`,
		`{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Why is the sky blue?"}],"max_tokens":14,"temperature":1.1,"seed":9}`,
		`{"messages":[{"role":"user","content":"x"}],"max_tokens":6}`,
		`{"messages":[{"role":"user","content":"The quick brown fox jumps over the lazy dog, again and again."}],"max_tokens":9}`,
	}
	want := make([]string, len(bodies))
	for i, b := range bodies {
		got, err := chatOnce(ts, b)
		if err != nil {
			t.Fatalf("request %d alone: %v", i, err)
		}
		want[i] = got
	}
	for round := range 2 { // all at once (more requests than slots: some wait)
		got := make([]string, len(bodies))
		errs := make([]error, len(bodies))
		var wg sync.WaitGroup
		for i, b := range bodies {
			wg.Add(1)
			go func() {
				defer wg.Done()
				got[i], errs[i] = chatOnce(ts, b)
			}()
		}
		wg.Wait()
		for i := range bodies {
			if errs[i] != nil || got[i] != want[i] {
				t.Errorf("round %d, request %d: %s %v\nalone: %s", round, i, got[i], errs[i], want[i])
			}
		}
	}
	// a SCORE while slots generate (in a slot beside them, or after them on
	// an engine that runs it only alone) gives the bits it gives alone
	sreq := &ScoreRequest{
		Prefix: []Segment{{Kind: segText, Text: []byte("a b c")}},
		Groups: []ScoreGroup{{Cands: [][]Segment{{{Kind: segTokens, Tokens: []uint32{5}}}, {{Kind: segTokens, Tokens: []uint32{7, 9}}}}}},
	}
	alone, _, err := sup.View(0).Score(context.Background(), sreq)
	if err != nil || len(alone) != 2 {
		t.Fatalf("score alone: %v %v", alone, err)
	}
	t.Logf("engine runs SCORE in a slot: %v", sup.Info().ScoresInSlot())
	var wg sync.WaitGroup
	for _, b := range bodies[:3] {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := chatOnce(ts, b); err != nil {
				t.Error(err)
			}
		}()
	}
	time.Sleep(50 * time.Millisecond)
	sc, d, err := sup.View(3).Score(context.Background(), sreq)
	if err != nil || d == nil || len(sc) != 2 {
		t.Fatalf("score during generation: %v %v %v", sc, d, err)
	}
	for i := range sc {
		if sc[i].LogProb != alone[i].LogProb || sc[i].NTokens != alone[i].NTokens || sc[i].First != alone[i].First {
			t.Fatalf("score during generation %+v, alone %+v", sc[i], alone[i])
		}
	}
	wg.Wait()
}
