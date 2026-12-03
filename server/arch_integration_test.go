package main

// Real Llama 3.x, Qwen2 / Qwen2.5 and Phi-4-mini GGUF files through the
// server and the ARM64 engine. Skipped unless ASMLLM_ARCH_GGUF names the files (separated
// by blanks); engine and runner as for TestIntegrationEngine (ASMLLM_ENGINE,
// ENGINE_RUN). Under emulation each request takes minutes.
//
//   make test-server-arch-a64 ARCH_GGUF="Llama-3.2-1B-Instruct-Q8_0.gguf qwen2.5-0.5b-instruct-q8_0.gguf"

import (
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestIntegrationArchGGUF(t *testing.T) {
	files := strings.Fields(os.Getenv("ASMLLM_ARCH_GGUF"))
	if len(files) == 0 {
		t.Skip("set ASMLLM_ARCH_GGUF to Llama 3.x / Qwen2.5 / Phi-4-mini GGUF files")
	}
	for _, f := range files {
		t.Run(filepath.Base(f), func(t *testing.T) {
			if _, err := os.Stat(f); err != nil {
				t.Skipf("%s: %v", f, err)
			}
			t.Setenv("ASMLLM_MODEL", f)
			e := integrationEnv(t)
			archFile(t, e)
		})
	}
}

// startArch: the server on one engine process, with --slots when slots > 1.
func startArch(t *testing.T, e itEnv, slots int) (*Supervisor, *httptest.Server) {
	t.Helper()
	cfg := testConfig()
	cfg.ModelName = modelNameFor(e.model)
	cfg.CtxLen, cfg.Slots = 512, slots
	cfg.RequestTimeout = 20 * time.Minute
	cfg.MaxBodyBytes = 1 << 20
	argv := append(append([]string{}, e.run...), e.engine, "-m", e.model, "-c", "512", "-t", "2", "--worker")
	if slots > 1 {
		argv = append(argv, "--slots", strconv.Itoa(slots))
	}
	sup := NewSupervisor(SupervisorConfig{Argv: argv, StartupTimeout: 5 * time.Minute, CancelTimeout: time.Minute,
		StopTimeout: 10 * time.Second, BackoffMin: 100 * time.Millisecond, BackoffMax: time.Second,
		StableAfter: time.Hour, Slots: slots}, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
	go sup.Run()
	var eng Engine = sup
	if slots > 1 {
		var ws []poolWorker
		for i := range slots {
			ws = append(ws, sup.View(i))
		}
		eng = NewPool(ws)
	}
	srv := NewServer(cfg, eng, slog.New(slog.NewTextHandler(io.Discard, nil)))
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(func() {
		ts.Close()
		sup.Stop()
	})
	deadline := time.Now().Add(5 * time.Minute)
	for !sup.Ready() {
		if time.Now().After(deadline) {
			t.Fatal("engine not ready within 5 minutes")
		}
		time.Sleep(50 * time.Millisecond)
	}
	return sup, ts
}

func archFile(t *testing.T, e itEnv) {
	const q = "What is the capital of France?"
	n := 24
	want, wantPrompt, wantGen := e.cli(t, "-p", q, "-n", strconv.Itoa(n))
	if wantGen >= n && !strings.Contains(want, "Paris") {
		// a reasoning model (DeepSeek-R1 distill) thinks first, and under
		// greedy decoding may not reach an answer: compare a longer run cut at
		// the limit
		n = 256
		want, wantPrompt, wantGen = e.cli(t, "-p", q, "-n", strconv.Itoa(n))
	}
	t.Logf("CLI: %q (%d prompt, %d generated tokens)", want, wantPrompt, wantGen)
	finished := wantGen < n
	wantFinish := "length"
	if finished {
		wantFinish = "stop"
		if !strings.Contains(want, "Paris") {
			t.Fatalf("CLI answer %q, %d tokens", want, wantGen)
		}
	}

	// without slots: the CLI's tokens and answer, ended at the end of turn
	sup, ts := startArch(t, e, 1)
	if sup.Info().Arch == nil {
		t.Fatalf("READY without a template: %+v", sup.Info())
	}
	r, err := http.Get(ts.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	var models struct {
		Data []struct{ ID string } `json:"data"`
	}
	json.NewDecoder(r.Body).Decode(&models)
	r.Body.Close()
	if id := strings.TrimSuffix(filepath.Base(e.model), ".gguf"); len(models.Data) != 1 || models.Data[0].ID != id {
		t.Fatalf("/v1/models %+v, want %q", models, id)
	}
	resp, m := post(t, ts, `{"messages":[{"role":"user","content":"`+q+`"}],"max_tokens":`+strconv.Itoa(n)+`}`)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d %v", resp.StatusCode, m)
	}
	got, finish := chatContent(t, m)
	u := m["usage"].(map[string]any)
	t.Logf("server: %q %s %v", got, finish, u)
	if got != validUTF8([]byte(want)) || finish != wantFinish {
		t.Fatalf("content %q finish %s\nCLI     %q", got, finish, want)
	}
	if int(u["prompt_tokens"].(float64)) != wantPrompt || int(u["completion_tokens"].(float64)) != wantGen {
		t.Fatalf("usage %v, CLI prompt %d gen %d", u, wantPrompt, wantGen)
	}
	sup.Stop()

	// with slots (batched decoding, as the server runs by default), streaming,
	// with a stop naming the model's end of turn
	sup, ts = startArch(t, e, 2)
	stop, _ := json.Marshal(sup.Info().Arch.EndTexts())
	r, err = http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(
		`{"messages":[{"role":"user","content":"`+q+`"}],"max_tokens":`+strconv.Itoa(n)+
			`,"stream":true,"stream_options":{"include_usage":true},"stop":`+string(stop)+`}`))
	if err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	finish = ""
	var usage map[string]any
	for _, ev := range readSSE(t, r.Body) {
		var c struct {
			Choices []struct {
				Delta        map[string]string `json:"delta"`
				FinishReason *string           `json:"finish_reason"`
			} `json:"choices"`
			Usage map[string]any `json:"usage"`
		}
		if ev == "[DONE]" || json.Unmarshal([]byte(ev), &c) != nil {
			continue
		}
		if c.Usage != nil {
			usage = c.Usage
		}
		if len(c.Choices) == 0 {
			continue
		}
		text.WriteString(c.Choices[0].Delta["content"])
		if c.Choices[0].FinishReason != nil {
			finish = *c.Choices[0].FinishReason
		}
	}
	r.Body.Close()
	t.Logf("server, 2 slots, streaming: %q %s %v", text.String(), finish, usage)
	if r.StatusCode != 200 || finish != wantFinish || finished && !strings.Contains(text.String(), "Paris") {
		t.Fatalf("stream: %d %q finish %q", r.StatusCode, text.String(), finish)
	}
	if usage == nil || int(usage["prompt_tokens"].(float64)) != wantPrompt ||
		finished && int(usage["completion_tokens"].(float64)) >= n ||
		!finished && int(usage["completion_tokens"].(float64)) != n {
		t.Fatalf("stream usage %v, CLI prompt %d", usage, wantPrompt)
	}
}
