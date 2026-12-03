package main

// Worker slots against the real engine (integration_test.go's environment):
// chat requests sent at once to the slots of one engine give the answers
// they give one at a time, and a SCORE sent while they run gives the scores
// it gives alone; with an engine that runs SCORE and POINT in a slot, they
// and /v1/decide run beside generating requests.
// Skipped when the engine runs one slot (no batched decode for the model or CPU).

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func startRealSlots(t *testing.T, e itEnv, slots int) (*Supervisor, *Pool, *httptest.Server) {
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
	pool := NewPool(ws)
	srv := NewServer(cfg, pool, log)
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
	return sup, pool, ts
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
	sup, _, ts := startRealSlots(t, e, 4)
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

// An engine that says in READY that it runs SCORE and POINT in a slot gets
// them in a free slot while the other slots generate: a SCORE, a POINT and a
// /v1/decide request sent through the pool while two long requests run end
// before those do, with the answers they give alone. Skipped for an engine
// without the feature (it is tested above, waiting for the slots to be free).
func TestIntegrationDecideInSlot(t *testing.T) {
	e := integrationEnv(t)
	sup, pool, ts := startRealSlots(t, e, 4)
	if sup.Slots() < 4 {
		t.Skipf("engine runs %d slot(s)", sup.Slots())
	}
	if !sup.Info().ScoresInSlot() {
		t.Skipf("engine runs SCORE and POINT only alone (READY features %#x)", sup.Info().Features)
	}
	words := []byte(strings.Repeat("alpha beta gamma delta epsilon zeta eta theta ", 6))
	sreq := &ScoreRequest{
		Prefix: []Segment{{Kind: segText, Text: words}},
		Groups: []ScoreGroup{
			{Own: []Segment{{Kind: segText, Text: []byte(" iota kappa")}},
				Cands: [][]Segment{{{Kind: segTokens, Tokens: []uint32{5}}}, {{Kind: segTokens, Tokens: []uint32{7, 9, 11, 13}}}}},
			{Own: []Segment{{Kind: segTokens, Tokens: []uint32{42, 43}}},
				Cands: [][]Segment{{{Kind: segTokens, Tokens: []uint32{6, 8}}}}},
		},
	}
	preq := &PointRequest{
		Prefix: []Segment{{Kind: segText, Text: words}},
		Groups: [][][]Segment{{{{Kind: segText, Text: words}}, {{Kind: segTokens, Tokens: []uint32{3}}}},
			{{{Kind: segTokens, Tokens: []uint32{4, 5, 6}}}}},
	}
	decideBody := `{"input":"The parcel arrived two weeks late and damaged.","questions":[` +
		`{"id":"sent","prompt":"What is the sentiment?","options":["positive","negative","neutral"]},` +
		`{"id":"late","prompt":"Was it late?","type":"bool"}]}`
	decide := func() (string, error) {
		resp, err := http.Post(ts.URL+"/v1/decide", "application/json", strings.NewReader(decideBody))
		if err != nil {
			return "", err
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		var m struct {
			Decisions []struct {
				Choice   string             `json:"choice"`
				Logprobs map[string]float64 `json:"logprobs"`
			} `json:"decisions"`
			Usage map[string]int `json:"usage"`
		}
		if resp.StatusCode != 200 || json.Unmarshal(raw, &m) != nil || len(m.Decisions) != 2 {
			return "", fmt.Errorf("status %d: %s", resp.StatusCode, raw)
		}
		return fmt.Sprintf("%+v %v", m.Decisions, m.Usage), nil
	}
	strip := func(sc []Scored) []Scored {
		out := append([]Scored(nil), sc...)
		for i := range out {
			out[i].At = 0
		}
		return out
	}
	sAlone, _, err := pool.Score(context.Background(), sreq)
	if err != nil || len(sAlone) != 3 {
		t.Fatalf("score alone: %v %v", sAlone, err)
	}
	pAlone, _, err := pool.Point(context.Background(), preq)
	if err != nil || len(pAlone) != 3 {
		t.Fatalf("point alone: %v %v", pAlone, err)
	}
	dAlone, err := decide()
	if err != nil {
		t.Fatalf("decide alone: %v", err)
	}

	// two long requests (EOS biased away), then the decisions on the free slots
	long := func() *GenRequest {
		return &GenRequest{Segments: []Segment{{Kind: segTokens, Tokens: []uint32{1}}}, MaxTokens: 300, TopP: 1,
			Reset: true, Bias: []TokenBias{{ID: 151645, Bias: -100}, {ID: 151643, Bias: -100}}}
	}
	var mu sync.Mutex
	toks := [2]int{}
	var longEnd [2]time.Time
	var wg sync.WaitGroup
	for i := range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			d, err := pool.Generate(context.Background(), long(), func(uint32, []byte) error {
				mu.Lock()
				toks[i]++
				mu.Unlock()
				return nil
			})
			if err != nil || d == nil || d.NGen != 300 {
				t.Errorf("long request %d: %+v %v", i, d, err)
			}
			mu.Lock()
			longEnd[i] = time.Now()
			mu.Unlock()
		}()
	}
	deadline := time.Now().Add(2 * time.Minute)
	for {
		mu.Lock()
		started := toks[0] > 0 && toks[1] > 0
		mu.Unlock()
		if started {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the long requests did not start")
		}
		time.Sleep(10 * time.Millisecond)
	}
	sc, _, err := pool.Score(context.Background(), sreq)
	if err != nil || !reflect.DeepEqual(strip(sc), strip(sAlone)) {
		t.Errorf("score beside two requests %v %v, alone %v", sc, err, sAlone)
	}
	pv, _, err := pool.Point(context.Background(), preq)
	if err != nil || len(pv) != len(pAlone) {
		t.Errorf("point beside two requests: %d vectors %v", len(pv), err)
	} else {
		for i := range pv {
			if pv[i].Group != pAlone[i].Group || pv[i].Mark != pAlone[i].Mark || pv[i].Pos != pAlone[i].Pos ||
				!reflect.DeepEqual(pv[i].Vec, pAlone[i].Vec) {
				t.Errorf("vector %d beside two requests differs from alone", i)
			}
		}
	}
	dSide, err := decide()
	if err != nil || dSide != dAlone {
		t.Errorf("decide beside two requests: %s %v\nalone: %s", dSide, err, dAlone)
	}
	mu.Lock()
	running := longEnd[0].IsZero() && longEnd[1].IsZero()
	n := toks
	mu.Unlock()
	if !running {
		t.Errorf("the decisions waited for the long requests (tokens %v)", n)
	}
	t.Logf("decisions answered while the long requests had sent %v of 300 tokens", n)
	wg.Wait()
}
