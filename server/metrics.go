package main

// Prometheus text exposition (format 0.0.4), written by hand to stay within
// the standard library.

import (
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"sync"
)

type histogram struct {
	bounds []float64
	counts []uint64 // per bucket, not cumulative
	sum    float64
	count  uint64
}

func newHistogram(bounds ...float64) *histogram {
	return &histogram{bounds: bounds, counts: make([]uint64, len(bounds)+1)}
}

func (h *histogram) observe(v float64) {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return
	}
	i := sort.SearchFloat64s(h.bounds, v) // first bound >= v (le semantics)
	h.counts[i]++
	h.sum += v
	h.count++
}

func (h *histogram) write(w io.Writer, name, help string) {
	fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name)
	var cum uint64
	for i, b := range h.bounds {
		cum += h.counts[i]
		fmt.Fprintf(w, "%s_bucket{le=\"%s\"} %d\n", name, strconv.FormatFloat(b, 'g', -1, 64), cum)
	}
	cum += h.counts[len(h.bounds)]
	fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %s\n%s_count %d\n", name, cum, name,
		strconv.FormatFloat(h.sum, 'g', -1, 64), name, h.count)
}

// Metrics holds the server's counters; gauges are read from callbacks at scrape time.
type Metrics struct {
	mu           sync.Mutex
	requests     map[string]uint64 // by HTTP status code
	promptTokens uint64
	genTokens    uint64
	cancelled    uint64
	prefill      *histogram
	decode       *histogram
	tps          *histogram
	decisions    uint64
	decide       *histogram
	joins        uint64
	step         *histogram
	slotWait     *histogram

	InFlight   func() int
	QueueDepth func() int
	EngineUp   func() bool
	Restarts   func() uint64
	Workers    int        // engine workers configured (with slots: workers x slots)
	WorkersUp  func() int // workers (slots) running with the model loaded
	SlotsBusy  func() int // requests running in the engines (nil: InFlight)
	PromptMode string     // exact, fast, fast-prompt or fast-native ("" not shown)
	Spec       *SpecStats // speculative decoding (nil: off, not shown)
}

func NewMetrics() *Metrics {
	secs := []float64{0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300}
	return &Metrics{
		requests: map[string]uint64{},
		prefill:  newHistogram(secs...),
		decode:   newHistogram(secs...),
		tps:      newHistogram(1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500),
		decide:   newHistogram(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
		step:     newHistogram(0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1),
		slotWait: newHistogram(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
	}
}

func (m *Metrics) Request(status int) {
	m.mu.Lock()
	m.requests[strconv.Itoa(status)]++
	m.mu.Unlock()
}

// Generation records one finished engine request.
func (m *Metrics) Generation(d *Done) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.promptTokens += uint64(d.NPrompt)
	m.genTokens += uint64(d.NGen)
	if d.Stop == stopCancelled {
		m.cancelled++
	}
	pre, dec := float64(d.PrefillNS)/1e9, float64(d.DecodeNS)/1e9
	m.prefill.observe(pre)
	m.decode.observe(dec)
	if d.NGen > 1 && dec > 0 { // same definition as the CLI: decode passes / decode time
		m.tps.observe(float64(d.NGen-1) / dec)
	}
}

// Decision records one finished /v1/decide or /v1/systemone engine request.
func (m *Metrics) Decision(d *Done, questions int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.promptTokens += uint64(d.NPrompt)
	if d.Stop != stopScored && d.Stop != stopPointed {
		m.cancelled++
		return
	}
	m.decisions += uint64(questions)
	m.decide.observe(float64(d.PrefillNS+d.DecodeNS) / 1e9)
}

// SlotJoin counts a request that started while another slot of its engine
// was busy: it joined a running batch.
func (m *Metrics) SlotJoin() {
	m.mu.Lock()
	m.joins++
	m.mu.Unlock()
}

// Step records the time between two tokens of one request: the time of the
// engine's step, which with slots advances every generating slot by one.
func (m *Metrics) Step(secs float64) {
	m.mu.Lock()
	m.step.observe(secs)
	m.mu.Unlock()
}

// SlotWait records how long a request on an engine with slots waited for
// its turn after it had a slot: behind a decision that runs alone, or, for
// such a decision, for the other slots to finish.
func (m *Metrics) SlotWait(secs float64) {
	m.mu.Lock()
	m.slotWait.observe(secs)
	m.mu.Unlock()
}

func (m *Metrics) Write(w io.Writer) {
	m.mu.Lock()
	defer m.mu.Unlock()
	fmt.Fprintf(w, "# HELP asmllm_requests_total Chat completion and decide requests by HTTP status.\n# TYPE asmllm_requests_total counter\n")
	codes := make([]string, 0, len(m.requests))
	for c := range m.requests {
		codes = append(codes, c)
	}
	sort.Strings(codes)
	for _, c := range codes {
		fmt.Fprintf(w, "asmllm_requests_total{code=%q} %d\n", c, m.requests[c])
	}
	gauge := func(name, help string, v float64) {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s gauge\n%s %s\n", name, help, name, name, strconv.FormatFloat(v, 'g', -1, 64))
	}
	counter := func(name, help string, v uint64) {
		fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s counter\n%s %d\n", name, help, name, name, v)
	}
	b2f := func(b bool) float64 {
		if b {
			return 1
		}
		return 0
	}
	gauge("asmllm_requests_in_flight", "Requests admitted to the engines (at most the slots the running engines report).", float64(m.InFlight()))
	gauge("asmllm_queue_depth", "Requests waiting for the engine.", float64(m.QueueDepth()))
	if m.PromptMode != "" {
		fmt.Fprintf(w, "# HELP asmllm_prompt_mode The engine's arithmetic: exact, fast, fast-prompt (fast kernels while reading a prompt) or fast-native (fast-prompt, and generating reads Q6_K rows as the file has them).\n# TYPE asmllm_prompt_mode gauge\nasmllm_prompt_mode{mode=%q} 1\n", m.PromptMode)
	}
	gauge("asmllm_engine_up", "1 if at least one engine worker is running and has loaded the model.", b2f(m.EngineUp()))
	if m.WorkersUp != nil {
		gauge("asmllm_workers", "Engine workers configured (with slots: workers x slots).", float64(m.Workers))
		gauge("asmllm_workers_up", "Engine workers (slots) running with the model loaded.", float64(m.WorkersUp()))
	}
	busy := m.InFlight
	if m.SlotsBusy != nil {
		busy = m.SlotsBusy
	}
	gauge("asmllm_slots_busy", "Requests running in the engines' slots now (with one slot per engine: requests running).", float64(busy()))
	counter("asmllm_slot_joins_total", "Requests that started while another slot of their engine was busy (joined a running batch).", m.joins)
	counter("asmllm_engine_restarts_total", "Engine worker restarts.", m.Restarts())
	counter("asmllm_prompt_tokens_total", "Prompt tokens processed.", m.promptTokens)
	counter("asmllm_generated_tokens_total", "Tokens generated.", m.genTokens)
	counter("asmllm_cancelled_total", "Engine requests stopped by cancellation (client gone or timeout).", m.cancelled)
	m.prefill.write(w, "asmllm_prefill_seconds", "Prefill time per request.")
	m.decode.write(w, "asmllm_decode_seconds", "Decode time per request.")
	m.tps.write(w, "asmllm_decode_tokens_per_second", "Decode throughput per request (requests with at least 2 tokens).")
	counter("asmllm_decisions_total", "Questions answered by /v1/decide and /v1/systemone.", m.decisions)
	m.decide.write(w, "asmllm_decide_seconds", "Engine time per /v1/decide or /v1/systemone request (all its questions).")
	m.step.write(w, "asmllm_step_seconds", "Time between two generated tokens of a request, as the server receives them: one engine step.")
	m.slotWait.write(w, "asmllm_slot_wait_seconds", "Engines with slots: time a request waited for its turn behind a decision that runs alone, or a decision waited for the slots to finish.")
	if sp := m.Spec; sp != nil {
		counter("asmllm_spec_requests_total", "Requests generated with the draft model (speculative decoding).", sp.Requests.Load())
		counter("asmllm_spec_rounds_total", "Verify passes of the target model.", sp.Rounds.Load())
		counter("asmllm_spec_drafted_total", "Tokens the draft model proposed.", sp.Drafted.Load())
		counter("asmllm_spec_accepted_total", "Proposed tokens the target model kept (its own next tokens).", sp.Accepted.Load())
		counter("asmllm_spec_emitted_total", "Tokens written by verify passes.", sp.Emitted.Load())
	}
}
