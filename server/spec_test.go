package main

import (
	"context"
	"encoding/binary"
	"io"
	"log/slog"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"
	"time"
)

func TestSpecFrames(t *testing.T) {
	r := &SpecRequest{Segments: []Segment{{Kind: segTokens, Tokens: []uint32{7, 9}}}, MaxTokens: 4, Keep: 11,
		Prompt: true, Draft: true, Reset: true}
	b, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	le := binary.LittleEndian
	if b[5] != frameSpec || le.Uint32(b[0:]) != uint32(len(b)-8) || le.Uint32(b[8:]) != flagReset|specPrompt|specDraft ||
		le.Uint32(b[12:]) != 4 || le.Uint32(b[16:]) != 11 || le.Uint32(b[32:]) != 1 || len(b) != 8+32+8+8 {
		t.Fatalf("SPEC frame % x", b)
	}
	p := make([]byte, 24+8)
	for i, v := range []uint32{0, 2, 1, 40, 5, 9, 100, 101} {
		le.PutUint32(p[4*i:], v)
	}
	d, err := parseSpecd(p)
	if err != nil || d.N != 2 || d.Accepted != 1 || d.Pos != 40 || d.Pending != 5 || d.NGen != 9 ||
		!reflect.DeepEqual(d.IDs, []uint32{100, 101}) {
		t.Fatalf("%+v %v", d, err)
	}
	if _, err := parseSpecd(p[:20]); err == nil {
		t.Fatal("short SPECD accepted")
	}
}

func TestSpeculable(t *testing.T) {
	base := GenRequest{Reset: true, MaxTokens: 8}
	if !speculable(&base) {
		t.Fatal("greedy request not speculable")
	}
	for _, mod := range []func(*GenRequest){
		func(r *GenRequest) { r.Temperature = 0.7 },
		func(r *GenRequest) { r.Logprobs = true },
		func(r *GenRequest) { r.Bias = []TokenBias{{ID: 1, Bias: 1}} },
		func(r *GenRequest) { r.Reset = false },
		func(r *GenRequest) { r.Grammar = &Grammar{} },
	} {
		r := base
		mod(&r)
		if speculable(&r) {
			t.Fatalf("speculable: %+v", r)
		}
	}
}

// The server with a draft model writes the target's own text (greedy) and
// usage, streaming or not, with a draft that agrees (the same model) and one
// that does not (another synthetic model of the same vocabulary); sampling
// requests are the target's as before.
func TestIntegrationSpec(t *testing.T) {
	e := integrationEnv(t)
	drafts := []string{e.model}
	if other := filepath.Join(filepath.Dir(e.model), "synth-s3-v2.asmbin"); other != e.model {
		if _, err := os.Stat(other); err == nil {
			drafts = append(drafts, other)
		}
	}
	_, _, plain := startReal(t, e, 512)
	bodies := []string{
		`{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":40}`,
		`{"messages":[{"role":"user","content":"Explain how a CPU cache works."}],"max_tokens":64}`,
		`{"messages":[{"role":"user","content":"List five uses of copper."}],"max_tokens":3}`,
		`{"messages":[{"role":"user","content":"Write a short poem about the sea."}],"max_tokens":20,"temperature":0.8,"top_p":0.9,"seed":5}`,
	}
	want := make([]map[string]any, len(bodies))
	for i, b := range bodies {
		_, want[i] = post(t, plain, b)
	}
	for _, dm := range drafts {
		for _, c := range []struct {
			k     int
			pmin  float64
			adapt bool
		}{{1, 0, false}, {4, 0, false}, {15, 0, false}, {8, 0.6, false}, {8, 0, true}} {
			k := c.k
			ts, stats := startSpec(t, e, dm, k, c.pmin, c.adapt, 512)
			for i, b := range bodies {
				resp, m := post(t, ts, b)
				if resp.StatusCode != 200 {
					t.Fatalf("status %d %v", resp.StatusCode, m)
				}
				gotC, gotF := chatContent(t, m)
				wantC, wantF := chatContent(t, want[i])
				if gotC != wantC || gotF != wantF || !reflect.DeepEqual(m["usage"], want[i]["usage"]) {
					t.Fatalf("draft %s k=%d body %d:\n got %q %s %v\nwant %q %s %v", filepath.Base(dm), k, i,
						gotC, gotF, m["usage"], wantC, wantF, want[i]["usage"])
				}
			}
			if stats.Rounds.Load() == 0 {
				t.Fatalf("draft %s k=%d: no speculative rounds", filepath.Base(dm), k)
			}
			if dm == e.model && !c.adapt && stats.Accepted.Load() == 0 {
				t.Fatalf("draft = target, k=%d: nothing accepted", k)
			}
		}
	}
}

func startSpec(t *testing.T, e itEnv, draft string, k int, pmin float64, adapt bool, ctxLen int) (*httptest.Server, *SpecStats) {
	t.Helper()
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	sup := func(model string) *Supervisor {
		argv := append(append([]string{}, e.run...), e.engine, "-m", model, "-c", strconv.Itoa(ctxLen), "-t", "2", "--worker")
		s := NewSupervisor(SupervisorConfig{Argv: argv, StartupTimeout: time.Minute, CancelTimeout: 30 * time.Second,
			StopTimeout: 10 * time.Second, BackoffMin: 100 * time.Millisecond, BackoffMax: time.Second,
			StableAfter: time.Minute}, NewReaper(false), log)
		go s.Run()
		return s
	}
	target, dsup := sup(e.model), sup(draft)
	stats := &SpecStats{}
	sp := NewSpeculator(target, dsup, k, pmin, adapt, stats, log)
	cfg := testConfig()
	cfg.CtxLen = ctxLen
	cfg.RequestTimeout = 5 * time.Minute
	cfg.MaxBodyBytes = 1 << 20
	srv := NewServer(cfg, sp, log)
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(func() {
		ts.Close()
		target.Stop()
		dsup.Stop()
	})
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	for !target.Ready() || !dsup.Ready() {
		if ctx.Err() != nil {
			t.Fatal("engines not ready within a minute")
		}
		time.Sleep(20 * time.Millisecond)
	}
	return ts, stats
}

func TestAdaptK(t *testing.T) {
	a := &adaptK{}
	seen := map[int]bool{}
	// every candidate up to kmax is tried twice before any choice
	for i := 0; i < 2*6; i++ {
		k := a.pick(4)
		seen[k] = true
		a.record(k, time.Duration(100+10*k)*time.Millisecond, 1+k) // more drafts: cheaper per token
	}
	for _, k := range []int{0, 1, 2, 3, 4} {
		if !seen[k] {
			t.Fatalf("k=%d never tried: %v", k, seen)
		}
	}
	counts := map[int]int{}
	for i := 0; i < 64; i++ {
		k := a.pick(4)
		counts[k]++
		a.record(k, time.Duration(100+10*k)*time.Millisecond, 1+k)
	}
	if counts[4] < 48 {
		t.Fatalf("cheapest k=4 picked %d of 64 times (%v)", counts[4], counts)
	}
	b := &adaptK{}
	for i := 0; i < 200; i++ { // drafting never pays: the target alone
		k := b.pick(6)
		b.record(k, time.Duration(100+60*k)*time.Millisecond, 1)
	}
	if k := b.pick(6); k != 0 && k != 1 {
		t.Fatalf("picked %d where drafts only cost", k)
	}
}
