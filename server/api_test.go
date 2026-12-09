package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakeEngine emits fixed token byte strings; it honours ctx and onToken
// errors the way the supervisor does (cancel -> Done with stopCancelled).
type fakeEngine struct {
	ready  atomic.Bool
	tokens [][]byte
	stop   uint32
	delay  time.Duration
	err    error
	mu     sync.Mutex
	last   *GenRequest
	calls  int
	// Score: scores(group, candidate) is the candidate's log-probability
	// (default -(candidate + 1)); lastScore is the request.
	scores    func(g, c int) float64
	lastScore *ScoreRequest
	hidden    func(g, m int) []float32
	lastPoint *PointRequest
	dim       int
	started   chan struct{} // closed on first Generate, if set
	once      sync.Once
}

func newFake(tokens ...string) *fakeEngine {
	f := &fakeEngine{stop: stopEOS}
	for _, t := range tokens {
		f.tokens = append(f.tokens, []byte(t))
	}
	f.ready.Store(true)
	return f
}

func (f *fakeEngine) Ready() bool { return f.ready.Load() }
func (f *fakeEngine) Info() ReadyInfo {
	return ReadyInfo{Version: 1, Vocab: 151936, MaxSeq: 2048, MaxPrompt: 8192, MaxGen: 8192}
}

func (f *fakeEngine) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	f.mu.Lock()
	cp := *req
	f.last = &cp
	f.calls++
	f.mu.Unlock()
	if f.started != nil {
		f.once.Do(func() { close(f.started) })
	}
	if f.err != nil {
		return nil, f.err
	}
	d := &Done{Stop: f.stop, NPrompt: 10, PrefillNS: 1e6, DecodeNS: 2e6}
	for i, b := range f.tokens {
		if uint32(i) >= req.MaxTokens {
			d.Stop = stopMaxTokens
			break
		}
		if f.delay > 0 {
			select {
			case <-time.After(f.delay):
			case <-ctx.Done():
				d.Stop = stopCancelled
				return d, nil
			}
		}
		if ctx.Err() != nil {
			d.Stop = stopCancelled
			return d, nil
		}
		d.NGen++
		if req.Logprobs && req.OnLogprobs != nil { // token i: -0.25 * (i + 1); alternatives "alt<k>"
			lp := &TokenLogprob{LogProb: -0.25 * float64(i+1)}
			for k := uint32(0); k < req.TopN; k++ {
				if k == 0 {
					lp.Top = append(lp.Top, TopLogprob{ID: uint32(i), LogProb: lp.LogProb, Bytes: b})
				} else {
					lp.Top = append(lp.Top, TopLogprob{ID: 1000 + k, LogProb: lp.LogProb - float64(k), Bytes: []byte(fmt.Sprintf("alt%d", k))})
				}
			}
			req.OnLogprobs(lp)
		}
		if err := onToken(uint32(i), b); err != nil {
			d.Stop = stopCancelled
			return d, nil
		}
	}
	return d, nil
}

// Point: every part gets the vector hidden(group, mark) (default: zeros with
// a one at index group*8 + mark) and the position of its last token when all
// segments are token ids.
func (f *fakeEngine) Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error) {
	f.mu.Lock()
	cp := *req
	f.lastPoint = &cp
	f.calls++
	f.mu.Unlock()
	if f.err != nil {
		return nil, nil, f.err
	}
	d := &Done{Stop: stopPointed, NPrompt: 33, PrefillNS: 4e6, DecodeNS: 2e6}
	var out []Hidden
	for g, grp := range req.Groups {
		for m := range grp {
			var v []float32
			if f.hidden != nil {
				v = f.hidden(g, m)
			} else {
				v = make([]float32, f.dim)
				v[(g*8+m)%len(v)] = 1
			}
			out = append(out, Hidden{Group: uint32(g), Mark: uint32(m), Vec: v})
		}
	}
	d.NGen = uint32(len(out))
	return out, d, nil
}

func (f *fakeEngine) Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error) {
	f.mu.Lock()
	cp := *req
	f.lastScore = &cp
	f.calls++
	f.mu.Unlock()
	if f.started != nil {
		f.once.Do(func() { close(f.started) })
	}
	if f.err != nil {
		return nil, nil, f.err
	}
	d := &Done{Stop: stopScored, NPrompt: 21, PrefillNS: 4e6, DecodeNS: 2e6}
	if f.delay > 0 {
		select {
		case <-time.After(f.delay):
		case <-ctx.Done():
			d.Stop = stopCancelled
			return nil, d, nil
		}
	}
	var out []Scored
	for g, grp := range req.Groups {
		for c := range grp.Cands {
			lp := -float64(c + 1)
			if f.scores != nil {
				lp = f.scores(g, c)
			}
			out = append(out, Scored{Group: uint32(g), Cand: uint32(c), NTokens: 1, First: 7, LogProb: lp,
				At: time.Duration(5+g) * time.Millisecond})
		}
	}
	d.NGen = uint32(len(out))
	return out, d, nil
}

func testConfig() Config {
	return Config{ModelName: "qwen3-0.6b", QueueSize: 2, RequestTimeout: 5 * time.Second, MaxBodyBytes: 4096,
		MaxMessages: 8, DefaultMaxTokens: 512, DefaultTemperature: 0, DefaultTopP: 0.95, RetryAfter: 3}
}

func newTestServer(t *testing.T, eng Engine, mod func(*Config)) (*Server, *httptest.Server) {
	cfg := testConfig()
	if mod != nil {
		mod(&cfg)
	}
	s := NewServer(cfg, eng, slog.New(slog.NewTextHandler(io.Discard, nil)))
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(ts.Close)
	return s, ts
}

func post(t *testing.T, ts *httptest.Server, body string) (*http.Response, map[string]any) {
	t.Helper()
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var m map[string]any
	raw, _ := io.ReadAll(resp.Body)
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("non-JSON body (%d): %q", resp.StatusCode, raw)
	}
	return resp, m
}

func errCode(m map[string]any) string {
	e, _ := m["error"].(map[string]any)
	c, _ := e["code"].(string)
	return c
}

func TestChatValidation(t *testing.T) {
	_, ts := newTestServer(t, newFake("x"), nil)
	user := `"messages":[{"role":"user","content":"hi"}]`
	cases := []struct {
		name, body string
		status     int
		code       string
	}{
		{"not json", `{`, 400, "invalid_json"},
		{"wrong type", `{"messages":"x"}`, 400, "invalid_json"},
		{"trailing data", `{` + user + `} {}`, 400, "invalid_json"},
		{"too large", `{"messages":[{"role":"user","content":"` + strings.Repeat("a", 5000) + `"}]}`, 413, "body_too_large"},
		{"no messages", `{"messages":[]}`, 400, "invalid_value"},
		{"too many messages", `{"messages":[` + strings.Repeat(`{"role":"user","content":"a"},`, 8) + `{"role":"user","content":"a"}]}`, 400, "invalid_value"},
		{"bad role", `{"messages":[{"role":"tool","content":"x"}]}`, 400, "invalid_value"},
		{"last not user", `{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]}`, 400, "invalid_value"},
		{"null content", `{"messages":[{"role":"user","content":null}]}`, 400, "invalid_value"},
		{"image part", `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}`, 400, "invalid_value"},
		{"content number", `{"messages":[{"role":"user","content":5}]}`, 400, "invalid_value"},
		{"unknown model", `{"model":"gpt-4",` + user + `}`, 404, "model_not_found"},
		{"n=2", `{"n":2,` + user + `}`, 400, "invalid_value"},
		{"stop", `{"stop":["x"],` + user + `}`, 400, "unsupported_parameter"},
		{"tools", `{"tools":[{"type":"function"}],` + user + `}`, 400, "unsupported_parameter"},
		{"top_logprobs without logprobs", `{"top_logprobs":2,` + user + `}`, 400, "invalid_value"},
		{"top_logprobs 21", `{"logprobs":true,"top_logprobs":21,` + user + `}`, 400, "invalid_value"},
		{"top_logprobs -1", `{"logprobs":true,"top_logprobs":-1,` + user + `}`, 400, "invalid_value"},
		{"logit_bias key", `{"logit_bias":{"abc":1},` + user + `}`, 400, "invalid_value"},
		{"logit_bias id past the vocabulary", `{"logit_bias":{"151936":1},` + user + `}`, 400, "invalid_value"},
		{"logit_bias 101", `{"logit_bias":{"5":101},` + user + `}`, 400, "invalid_value"},
		{"logit_bias -100.5", `{"logit_bias":{"5":-100.5},` + user + `}`, 400, "invalid_value"},
		{"logit_bias null value", `{"logit_bias":{"5":null},` + user + `}`, 400, "invalid_value"},
		{"logit_bias not an object", `{"logit_bias":[1],` + user + `}`, 400, "invalid_json"},
		{"max_tokens 0", `{"max_tokens":0,` + user + `}`, 400, "invalid_value"},
		{"max_tokens big", `{"max_tokens":8193,` + user + `}`, 400, "invalid_value"},
		{"max_completion_tokens neg", `{"max_completion_tokens":-1,` + user + `}`, 400, "invalid_value"},
		{"max_tokens float", `{"max_tokens":1.5,` + user + `}`, 400, "invalid_json"},
		{"temperature", `{"temperature":2.5,` + user + `}`, 400, "invalid_value"},
		{"temperature neg", `{"temperature":-0.1,` + user + `}`, 400, "invalid_value"},
		{"top_p 0", `{"top_p":0,` + user + `}`, 400, "invalid_value"},
		{"top_p big", `{"top_p":1.5,` + user + `}`, 400, "invalid_value"},
		{"seed string", `{"seed":"x",` + user + `}`, 400, "invalid_json"},
	}
	for _, c := range cases {
		resp, m := post(t, ts, c.body)
		if resp.StatusCode != c.status || errCode(m) != c.code {
			t.Errorf("%s: status %d code %q, want %d %q (%v)", c.name, resp.StatusCode, errCode(m), c.status, c.code, m)
		}
		if e, ok := m["error"].(map[string]any); !ok || e["message"] == "" || e["type"] == "" {
			t.Errorf("%s: error body %v", c.name, m)
		}
	}
	// accepted variants
	for _, body := range []string{
		`{` + user + `,"stop":null,"tools":[],"n":1,"model":"qwen3-0.6b"}`,
		`{"messages":[{"role":"developer","content":"sys"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}`,
		`{` + user + `,"unknown_field":{"x":1},"presence_penalty":0}`,
	} {
		if resp, m := post(t, ts, body); resp.StatusCode != 200 {
			t.Errorf("rejected %s: %v", body, m)
		}
	}
}

func TestChatRequestMapping(t *testing.T) {
	f := newFake("a")
	_, ts := newTestServer(t, f, nil)
	post(t, ts, `{"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"}],
		"max_tokens":7,"temperature":0.7,"top_p":0.5,"seed":11,"think":true}`)
	r := f.last
	if r.MaxTokens != 7 || r.Temperature != 0.7 || r.TopP != 0.5 || r.Seed != 11 || !r.UseSeed || !r.Reset || !r.Think {
		t.Fatalf("mapping %+v", r)
	}
	want := BuildPrompt([]Message{{"system", "S"}, {"user", "U"}}, true)
	if len(r.Segments) != len(want) || string(r.Segments[1].Text) != "S" {
		t.Fatalf("segments %+v", r.Segments)
	}
	// defaults: CLI-like greedy, top_p 0.95, server max tokens, no think, random seed
	post(t, ts, `{"messages":[{"role":"user","content":"U"}]}`)
	r = f.last
	if r.MaxTokens != 512 || r.Temperature != 0 || r.TopP != 0.95 || r.Think || !r.Reset {
		t.Fatalf("defaults %+v", r)
	}
	post(t, ts, `{"messages":[{"role":"user","content":"U"}],"chat_template_kwargs":{"enable_thinking":true},"max_completion_tokens":3}`)
	if !f.last.Think || f.last.MaxTokens != 3 {
		t.Fatalf("enable_thinking / max_completion_tokens: %+v", f.last)
	}
}

func TestChatNonStreaming(t *testing.T) {
	f := newFake("Hel", "lo", " \xe4\xb8", "\xad!") // a 3-byte rune split across tokens
	_, ts := newTestServer(t, f, nil)
	resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 200 || m["object"] != "chat.completion" || !strings.HasPrefix(m["id"].(string), "chatcmpl-") {
		t.Fatalf("%d %v", resp.StatusCode, m)
	}
	ch := m["choices"].([]any)[0].(map[string]any)
	msg := ch["message"].(map[string]any)
	if msg["content"] != "Hello 中!" || msg["role"] != "assistant" || ch["finish_reason"] != "stop" {
		t.Fatalf("choice %v", ch)
	}
	u := m["usage"].(map[string]any)
	if u["prompt_tokens"] != 10.0 || u["completion_tokens"] != 4.0 || u["total_tokens"] != 14.0 {
		t.Fatalf("usage %v", u)
	}
	_, m = post(t, ts, `{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}`)
	if m["choices"].([]any)[0].(map[string]any)["finish_reason"] != "length" {
		t.Fatalf("max_tokens finish: %v", m)
	}
	f.tokens = [][]byte{[]byte("ok\xff")}
	_, m = post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	if c := m["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)["content"]; c != "ok\uFFFD" {
		t.Fatalf("invalid UTF-8 not replaced: %q", c)
	}
}

func readSSE(t *testing.T, body io.Reader) []string {
	t.Helper()
	var events []string
	sc := bufio.NewScanner(body)
	for sc.Scan() {
		line := sc.Text()
		if line == "" {
			continue
		}
		if !strings.HasPrefix(line, "data: ") {
			t.Fatalf("bad SSE line %q", line)
		}
		events = append(events, strings.TrimPrefix(line, "data: "))
	}
	return events
}

func TestChatStreaming(t *testing.T) {
	f := newFake("Hel", "lo", " \xe4\xb8", "\xad!", "\xe4")
	_, ts := newTestServer(t, f, nil)
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content type %q", ct)
	}
	ev := readSSE(t, resp.Body)
	if ev[len(ev)-1] != "[DONE]" {
		t.Fatalf("last event %q", ev[len(ev)-1])
	}
	var text strings.Builder
	var finish any
	var usage map[string]any
	for i, e := range ev[:len(ev)-1] {
		var c map[string]any
		if err := json.Unmarshal([]byte(e), &c); err != nil {
			t.Fatalf("event %d: %v", i, err)
		}
		if c["object"] != "chat.completion.chunk" {
			t.Fatalf("event %d object %v", i, c["object"])
		}
		choices := c["choices"].([]any)
		if len(choices) == 0 {
			usage = c["usage"].(map[string]any)
			continue
		}
		ch := choices[0].(map[string]any)
		d := ch["delta"].(map[string]any)
		if i == 0 && d["role"] != "assistant" {
			t.Fatalf("first delta %v", d)
		}
		if s, ok := d["content"].(string); ok {
			if strings.ContainsRune(s, '\uFFFD') && i < len(ev)-4 {
				t.Fatalf("split rune emitted early in event %d: %q", i, s)
			}
			text.WriteString(s)
		}
		if ch["finish_reason"] != nil {
			finish = ch["finish_reason"]
		}
	}
	if text.String() != "Hello 中!\uFFFD" || finish != "stop" {
		t.Fatalf("text %q finish %v", text.String(), finish)
	}
	if usage["completion_tokens"] != 5.0 {
		t.Fatalf("usage %v", usage)
	}
}

func TestUTF8Stream(t *testing.T) {
	var u utf8Stream
	if s := u.push([]byte("a\xf0\x9f")); s != "a" {
		t.Fatalf("got %q", s)
	}
	if s := u.push([]byte("\x98")); s != "" {
		t.Fatalf("got %q", s)
	}
	if s := u.push([]byte("\x80b\xffc")); s != "😀b\uFFFDc" {
		t.Fatalf("got %q", s)
	}
	u.push([]byte("\xe2\x82"))
	if s := u.flush(); s != "\uFFFD" {
		t.Fatalf("flush %q", s)
	}
}

func TestQueueFullAndNotReady(t *testing.T) {
	f := newFake("a", "b", "c")
	f.delay = 200 * time.Millisecond
	f.started = make(chan struct{})
	s, ts := newTestServer(t, f, func(c *Config) { c.QueueSize = 0 })
	done := make(chan struct{})
	go func() {
		defer close(done)
		post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	}()
	<-f.started
	resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 503 || errCode(m) != "queue_full" || resp.Header.Get("Retry-After") != "3" {
		t.Fatalf("queue full: %d %v %q", resp.StatusCode, m, resp.Header.Get("Retry-After"))
	}
	<-done
	f.ready.Store(false)
	resp, m = post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 503 || errCode(m) != "engine_unavailable" {
		t.Fatalf("not ready: %d %v", resp.StatusCode, m)
	}
	r, _ := http.Get(ts.URL + "/readyz")
	if r.StatusCode != 503 {
		t.Fatalf("readyz %d while engine down", r.StatusCode)
	}
	f.ready.Store(true)
	r, _ = http.Get(ts.URL + "/readyz")
	if r.StatusCode != 200 {
		t.Fatalf("readyz %d", r.StatusCode)
	}
	s.draining.Store(true)
	r, _ = http.Get(ts.URL + "/readyz")
	if r.StatusCode != 503 {
		t.Fatalf("readyz %d while draining", r.StatusCode)
	}
	resp, m = post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 503 || errCode(m) != "shutting_down" {
		t.Fatalf("draining: %d %v", resp.StatusCode, m)
	}
}

func TestTimeout(t *testing.T) {
	f := newFake("a", "b", "c")
	f.delay = time.Second
	_, ts := newTestServer(t, f, func(c *Config) { c.RequestTimeout = 100 * time.Millisecond })
	resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 504 || errCode(m) != "timeout" {
		t.Fatalf("%d %v", resp.StatusCode, m)
	}
	resp2, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"messages":[{"role":"user","content":"hi"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	ev := readSSE(t, resp2.Body)
	resp2.Body.Close()
	if len(ev) < 2 || !strings.Contains(ev[len(ev)-2], `"timeout"`) || ev[len(ev)-1] != "[DONE]" {
		t.Fatalf("stream timeout events %q", ev)
	}
}

func TestClientDisconnectCancels(t *testing.T) {
	f := newFake(strings.Split(strings.Repeat("x", 200), "")...)
	f.delay = 10 * time.Millisecond
	f.started = make(chan struct{})
	s, ts := newTestServer(t, f, nil)
	for _, stream := range []bool{false, true} {
		f.started = make(chan struct{})
		f.once = sync.Once{}
		ctx, cancel := context.WithCancel(context.Background())
		body := `{"messages":[{"role":"user","content":"hi"}],"stream":` + map[bool]string{false: "false", true: "true"}[stream] + `}`
		req, _ := http.NewRequestWithContext(ctx, "POST", ts.URL+"/v1/chat/completions", strings.NewReader(body))
		go func() {
			<-f.started
			time.Sleep(50 * time.Millisecond)
			cancel()
		}()
		t0 := time.Now()
		if resp, err := http.DefaultClient.Do(req); err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
		// the engine must be released well before the 2 s the full generation takes
		deadline := time.Now().Add(time.Second)
		for s.queue.InFlight() != 0 && time.Now().Before(deadline) {
			time.Sleep(5 * time.Millisecond)
		}
		if s.queue.InFlight() != 0 || time.Since(t0) > 1500*time.Millisecond {
			t.Fatalf("stream=%v: generation not cancelled", stream)
		}
	}
	// the engine is released before the handler returns and counts the request
	var sb strings.Builder
	for deadline := time.Now().Add(time.Second); ; {
		sb.Reset()
		s.metrics.Write(&sb)
		ok := strings.Contains(sb.String(), `asmllm_requests_total{code="499"} 2`) &&
			strings.Contains(sb.String(), "asmllm_cancelled_total 2")
		if ok {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("metrics:\n%s", sb.String())
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestEngineErrors(t *testing.T) {
	f := newFake()
	_, ts := newTestServer(t, f, nil)
	for _, c := range []struct {
		err    error
		status int
		code   string
	}{
		{&EngineError{Code: errPromptLen, Msg: "prompt too long"}, 400, "context_length_exceeded"},
		{&EngineError{Code: errToken, Msg: "token id out of range"}, 400, "invalid_value"},
		{&EngineError{Code: errProtocol, Msg: "x"}, 500, "engine_error"},
		{errEngineDied, 500, "engine_error"},
		{errEngineUnavailable, 503, "engine_unavailable"},
	} {
		f.err = c.err
		resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
		if resp.StatusCode != c.status || errCode(m) != c.code {
			t.Errorf("%v: %d %v", c.err, resp.StatusCode, m)
		}
	}
}

func TestOtherEndpoints(t *testing.T) {
	s, ts := newTestServer(t, newFake("a", "b"), nil)
	post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	post(t, ts, `{"messages":[]}`)
	get := func(path string) (int, string) {
		r, err := http.Get(ts.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		b, _ := io.ReadAll(r.Body)
		return r.StatusCode, string(b)
	}
	if c, b := get("/healthz"); c != 200 || b != "ok\n" {
		t.Errorf("healthz %d %q", c, b)
	}
	c, b := get("/v1/models")
	var m map[string]any
	json.Unmarshal([]byte(b), &m)
	if c != 200 || m["data"].([]any)[0].(map[string]any)["id"] != "qwen3-0.6b" {
		t.Errorf("models %d %s", c, b)
	}
	if d := m["data"].([]any)[0].(map[string]any); d["context_length"] != 2048.0 || d["max_model_len"] != 2048.0 {
		t.Errorf("models: context_length / max_model_len %v / %v, want the engine's 2048", d["context_length"], d["max_model_len"])
	}
	if c, b := get("/nope"); c != 404 || !strings.Contains(b, `"not_found"`) {
		t.Errorf("404: %d %s", c, b)
	}
	if r, _ := http.Get(ts.URL + "/v1/chat/completions"); r.StatusCode != 405 {
		t.Errorf("GET chat: %d", r.StatusCode)
	}
	_, metrics := get("/metrics")
	for _, want := range []string{
		`asmllm_requests_total{code="200"} 1`, `asmllm_requests_total{code="400"} 1`,
		"asmllm_requests_in_flight 0", "asmllm_queue_depth 0", "asmllm_engine_up 1",
		"asmllm_engine_restarts_total 0", "asmllm_prompt_tokens_total 10", "asmllm_generated_tokens_total 2",
		`asmllm_prefill_seconds_bucket{le="0.05"} 1`, "asmllm_prefill_seconds_count 1",
		`asmllm_decode_tokens_per_second_bucket{le="+Inf"} 1`, "asmllm_decode_tokens_per_second_sum 500",
		"# TYPE asmllm_decode_seconds histogram",
	} {
		if !strings.Contains(metrics, want) {
			t.Errorf("metrics missing %q", want)
		}
	}
	_ = s
}

func TestConfigEnvAndFlags(t *testing.T) {
	for _, name := range []string{"LISTEN", "ENGINE_PATH", "ENGINE_RUN", "MODEL_NAME", "LOG_FORMAT", "THREADS",
		"CTX_LEN", "MAX_BODY_BYTES", "MAX_MESSAGES", "DEFAULT_MAX_TOKENS", "RETRY_AFTER", "DEFAULT_TEMPERATURE",
		"SHUTDOWN_TIMEOUT", "ENGINE_STARTUP_TIMEOUT", "ENGINE_CANCEL_TIMEOUT"} {
		t.Setenv(name, "")
		os.Unsetenv(name) // restored by t.Setenv's cleanup
	}
	t.Setenv("QUEUE_SIZE", "9")
	t.Setenv("REQUEST_TIMEOUT", "7s")
	t.Setenv("MODEL_PATH", "/m.asmbin")
	t.Setenv("DEFAULT_TOP_P", "0.5")
	c, hc, err := parseConfig([]string{"-queue", "3", "-threads", "16"}, io.Discard)
	if err != nil || hc {
		t.Fatal(err)
	}
	if c.QueueSize != 3 || c.Threads != 16 || c.RequestTimeout != 7*time.Second || c.ModelPath != "/m.asmbin" || c.DefaultTopP != 0.5 {
		t.Fatalf("%+v", c)
	}
	if a := strings.Join(engineArgv(c), " "); a != "/asm-llm -m /m.asmbin -c 2048 -t 16 --slots 4 --worker" {
		t.Fatalf("argv %q", a)
	}
	c.EngineArgs = "--fast-prompt"
	if a := strings.Join(engineArgv(c), " "); a != "/asm-llm -m /m.asmbin -c 2048 -t 16 --fast-prompt --slots 4 --worker" {
		t.Fatalf("argv %q", a)
	}
	c.EngineArgs = ""
	c.EngineRun, c.Threads, c.Slots = "qemu-aarch64 -cpu max", 0, 1
	want := fmt.Sprintf("qemu-aarch64 -cpu max /asm-llm -m /m.asmbin -c 2048 -t %d --worker", defaultThreads(cpuCount()))
	if a := strings.Join(engineArgv(c), " "); a != want {
		t.Fatalf("argv %q", a)
	}
	for _, bad := range [][]string{{"-threads", "65"}, {"-slots", "0"}, {"-slots", "17"}, {"-queue", "-1"}, {"-default-top-p", "0"}, {"extra"}, {"-ctx", "x"}} {
		if _, _, err := parseConfig(bad, io.Discard); err == nil {
			t.Errorf("accepted %v", bad)
		}
	}
	t.Setenv("CTX_LEN", "abc")
	if _, _, err := parseConfig(nil, io.Discard); err == nil {
		t.Error("bad env accepted")
	}
	// CTX_LEN=auto: the engine's -c auto; several workers share the memory (--mem-share)
	t.Setenv("CTX_LEN", "auto")
	c, _, err = parseConfig([]string{"-threads", "4", "-slots", "1", "-workers", "2"}, io.Discard)
	if err != nil || c.CtxLen != 0 {
		t.Fatalf("CTX_LEN=auto: %v %d", err, c.CtxLen)
	}
	c.EngineRun = ""
	if a := strings.Join(engineArgv(c), " "); a != "/asm-llm -m /m.asmbin -c auto -t 4 --mem-share 2 --worker" {
		t.Fatalf("argv %q", a)
	}
	if _, _, err := parseConfig([]string{"-ctx", "-1"}, io.Discard); err == nil {
		t.Error("-ctx -1 accepted")
	}
}

func TestShutdownCancelsInFlight(t *testing.T) {
	f := newFake(strings.Split(strings.Repeat("y", 100), "")...)
	f.delay = 20 * time.Millisecond
	s := NewServer(testConfig(), f, slog.New(slog.NewTextHandler(io.Discard, nil)))
	for _, stream := range []bool{true, false} {
		base, cancelBase := context.WithCancel(context.Background())
		ts := httptest.NewUnstartedServer(s.Handler())
		ts.Config.BaseContext = func(net.Listener) context.Context { return base }
		ts.Start()
		f.started = make(chan struct{})
		f.once = sync.Once{}
		s.draining.Store(false)
		go func() {
			<-f.started
			time.Sleep(60 * time.Millisecond)
			s.draining.Store(true) // what main does on SIGTERM, then at the deadline:
			cancelBase()
		}()
		body := `{"messages":[{"role":"user","content":"hi"}],"stream":` + map[bool]string{false: "false", true: "true"}[stream] + `}`
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		if stream {
			ev := readSSE(t, resp.Body)
			if len(ev) < 2 || !strings.Contains(ev[len(ev)-2], `"shutting_down"`) || ev[len(ev)-1] != "[DONE]" {
				t.Fatalf("stream events %q", ev)
			}
		} else {
			var m map[string]any
			json.NewDecoder(resp.Body).Decode(&m)
			if resp.StatusCode != 503 || errCode(m) != "shutting_down" {
				t.Fatalf("non-stream: %d %v", resp.StatusCode, m)
			}
		}
		resp.Body.Close()
		ts.Close()
	}
}
