// loadgen drives the server with concurrent clients and reports what came
// back: answers, rejections, errors, latency, tokens per second, and how the
// health endpoint held up meanwhile. Standard library only.
//
//	loadgen -url http://host:8080 -c 1,2,4,8,16 -d 60s -mode chat
//	loadgen -url ... -scenario abort      # client hangs up mid-stream: how soon is the engine free?
//	loadgen -url ... -scenario slowread -max-tokens 256  # client stops reading: does it hold the engine?
//
// Every step prints one summary line; -json writes all steps as JSON and
// -timeline writes per-second outcome counts as CSV.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"net"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type opts struct {
	url, key, mode, prompt, scenario, jsonOut, timeline string
	conc                                                []int
	dur, probe, timeout, hold                           time.Duration
	maxTokens, abortAfter, repeat                       int
	insecure, retry                                     bool
}

func main() {
	var o opts
	var conc string
	flag.StringVar(&o.url, "url", "http://127.0.0.1:8080", "server base URL")
	flag.StringVar(&o.key, "key", os.Getenv("API_KEY"), "bearer token (default $API_KEY)")
	flag.StringVar(&o.mode, "mode", "chat", "chat | stream | decide | mix")
	flag.StringVar(&o.prompt, "prompt", "Write two sentences about the sea.", "user message for chat and stream")
	flag.StringVar(&o.scenario, "scenario", "", "abort | slowread (instead of the concurrency steps)")
	flag.StringVar(&conc, "c", "1,2,4,8", "concurrency steps, comma-separated")
	flag.DurationVar(&o.dur, "d", 60*time.Second, "length of each step")
	flag.DurationVar(&o.probe, "probe", 250*time.Millisecond, "interval of the /readyz probe during steps (0: off)")
	flag.DurationVar(&o.timeout, "timeout", 10*time.Minute, "client timeout per request")
	flag.DurationVar(&o.hold, "hold", 60*time.Second, "slowread: how long the stalled client holds its connection")
	flag.IntVar(&o.maxTokens, "max-tokens", 64, "max_tokens of chat and stream requests")
	flag.IntVar(&o.abortAfter, "abort-after", 1, "abort: chunks read before hanging up")
	flag.IntVar(&o.repeat, "n", 10, "abort: rounds")
	flag.BoolVar(&o.insecure, "insecure", false, "skip TLS certificate checks")
	flag.BoolVar(&o.retry, "retry", false, "on 503, wait Retry-After and try again (counted as retries)")
	flag.StringVar(&o.jsonOut, "json", "", "write every step's results to this file")
	flag.StringVar(&o.timeline, "timeline", "", "write per-second outcome counts to this CSV file")
	flag.Parse()
	for _, s := range strings.Split(conc, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || n < 1 {
			fatal("bad -c value %q", s)
		}
		o.conc = append(o.conc, n)
	}
	o.url = strings.TrimRight(o.url, "/")
	c := newClient(o)
	switch o.scenario {
	case "":
		runSteps(c, o)
	case "abort":
		scenarioAbort(c, o)
	case "slowread":
		scenarioSlowRead(c, o)
	default:
		fatal("unknown -scenario %q", o.scenario)
	}
}

func fatal(f string, a ...any) { fmt.Fprintf(os.Stderr, "loadgen: "+f+"\n", a...); os.Exit(2) }

type client struct {
	o    opts
	http *http.Client
}

func newClient(o opts) *client {
	tr := &http.Transport{
		MaxIdleConns: 1024, MaxIdleConnsPerHost: 1024, IdleConnTimeout: 90 * time.Second,
		DialContext:     (&net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		TLSClientConfig: &tls.Config{InsecureSkipVerify: o.insecure},
	}
	return &client{o: o, http: &http.Client{Transport: tr, Timeout: o.timeout}}
}

// ---------------------------------------------------------------- requests

type result struct {
	start      time.Time
	outcome    string // ok, queue_full, unavailable, http_4xx, http_5xx, neterr, timeout, aborted, bad_body
	status     int
	latency    time.Duration
	ttft       time.Duration // stream: time to the first content chunk
	tokens     int           // completion tokens reported by the server
	retries    int
	retryAfter string
}

func (c *client) body(kind string) []byte {
	var v any
	switch kind {
	case "decide":
		v = map[string]any{
			"input": "My card was charged twice for the same order and nobody answers my emails. I want my money back.",
			"questions": []map[string]any{
				{"id": "refund", "prompt": "Is the customer asking for a refund?", "type": "bool"},
				{"id": "team", "prompt": "Which team should handle this ticket?", "options": []string{"billing", "shipping", "technical"}},
			},
		}
	default:
		v = map[string]any{
			"messages":   []map[string]string{{"role": "user", "content": c.o.prompt}},
			"max_tokens": c.o.maxTokens, "stream": kind == "stream",
			"stream_options": map[string]bool{"include_usage": kind == "stream"},
		}
	}
	b, _ := json.Marshal(v)
	return b
}

func (c *client) newReq(ctx context.Context, kind string) *http.Request {
	path := "/v1/chat/completions"
	if kind == "decide" {
		path = "/v1/decide"
	}
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, c.o.url+path, bytes.NewReader(c.body(kind)))
	req.Header.Set("Content-Type", "application/json")
	if c.o.key != "" {
		req.Header.Set("Authorization", "Bearer "+c.o.key)
	}
	return req
}

func classifyErr(err error) string {
	var ne net.Error
	if errors.Is(err, context.DeadlineExceeded) || (errors.As(err, &ne) && ne.Timeout()) {
		return "timeout"
	}
	return "neterr"
}

// do runs one request to completion (or abortAfter chunks for streams, if > 0).
func (c *client) do(ctx context.Context, kind string, abortAfter int) result {
	r := result{start: time.Now()}
	for {
		r1 := c.once(ctx, kind, abortAfter, r.start)
		r1.retries = r.retries
		if c.o.retry && r1.status == http.StatusServiceUnavailable && ctx.Err() == nil {
			wait := time.Second
			if s, err := strconv.Atoi(r1.retryAfter); err == nil && s > 0 {
				wait = time.Duration(s) * time.Second
			}
			r.retries++
			select {
			case <-time.After(wait):
				continue
			case <-ctx.Done():
			}
		}
		return r1
	}
}

func (c *client) once(ctx context.Context, kind string, abortAfter int, start time.Time) result {
	r := result{start: start}
	rctx, cancel := context.WithCancel(ctx)
	defer cancel()
	resp, err := c.http.Do(c.newReq(rctx, kind))
	if err != nil {
		r.outcome, r.latency = classifyErr(err), time.Since(start)
		return r
	}
	defer resp.Body.Close()
	r.status = resp.StatusCode
	r.retryAfter = resp.Header.Get("Retry-After")
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		r.latency = time.Since(start)
		switch {
		case resp.StatusCode == http.StatusServiceUnavailable && bytes.Contains(b, []byte("queue_full")):
			r.outcome = "queue_full"
		case resp.StatusCode == http.StatusServiceUnavailable:
			r.outcome = "unavailable"
		case resp.StatusCode >= 500:
			r.outcome = "http_5xx"
		default:
			r.outcome = "http_4xx"
		}
		return r
	}
	if kind != "stream" {
		var v struct {
			Usage struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		err := json.NewDecoder(resp.Body).Decode(&v)
		r.latency = time.Since(start)
		if err != nil {
			r.outcome = classifyErr(err)
			if ctx.Err() == nil && !errors.Is(err, context.DeadlineExceeded) {
				r.outcome = "bad_body"
			}
			return r
		}
		r.outcome, r.tokens = "ok", v.Usage.CompletionTokens
		return r
	}
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	chunks, sawDone := 0, false
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			sawDone = true
			break
		}
		var ev struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if json.Unmarshal([]byte(data), &ev) != nil {
			continue
		}
		if ev.Usage != nil {
			r.tokens = ev.Usage.CompletionTokens
		}
		if len(ev.Choices) > 0 && ev.Choices[0].Delta.Content != "" {
			chunks++
			if chunks == 1 {
				r.ttft = time.Since(start)
			}
			if abortAfter > 0 && chunks >= abortAfter {
				cancel()
				r.outcome, r.latency = "aborted", time.Since(start)
				return r
			}
		}
	}
	r.latency = time.Since(start)
	switch {
	case sawDone:
		r.outcome = "ok"
	case sc.Err() != nil:
		r.outcome = classifyErr(sc.Err())
	default:
		r.outcome = "bad_body" // stream ended without [DONE]
	}
	return r
}

// ---------------------------------------------------------------- steps

type pct struct {
	N                        int
	P50, P90, P99, Max, Mean float64 // milliseconds
}

func percentiles(d []time.Duration) pct {
	if len(d) == 0 {
		return pct{}
	}
	sort.Slice(d, func(i, j int) bool { return d[i] < d[j] })
	at := func(q float64) float64 {
		i := int(q*float64(len(d)-1) + 0.5)
		return float64(d[i]) / 1e6
	}
	var sum time.Duration
	for _, x := range d {
		sum += x
	}
	return pct{N: len(d), P50: at(.5), P90: at(.9), P99: at(.99), Max: float64(d[len(d)-1]) / 1e6, Mean: float64(sum) / float64(len(d)) / 1e6}
}

type step struct {
	Mode        string
	Concurrency int
	Seconds     float64
	Outcomes    map[string]int
	Latency     pct // ok requests, whole request
	TTFT        pct // ok streams
	Tokens      int
	TokPerSec   float64
	ReqPerSec   float64
	Retries     int
	RetryAfter  map[string]int // values seen on 503
	Probe       pct
	ProbeFail   int
	MetricsHead map[string]string `json:",omitempty"`
}

func runSteps(c *client, o opts) {
	var all []step
	var tl *os.File
	if o.timeline != "" {
		f, err := os.Create(o.timeline)
		if err != nil {
			fatal("%v", err)
		}
		tl = f
		defer f.Close()
		fmt.Fprintln(tl, "unix,concurrency,outcome,count")
	}
	for _, n := range o.conc {
		s := runStep(c, o, n, tl)
		all = append(all, s)
		printStep(s)
	}
	if o.jsonOut != "" {
		b, _ := json.MarshalIndent(all, "", "  ")
		if err := os.WriteFile(o.jsonOut, b, 0o644); err != nil {
			fatal("%v", err)
		}
	}
}

func runStep(c *client, o opts, n int, tl *os.File) step {
	ctx, cancel := context.WithTimeout(context.Background(), o.dur)
	defer cancel()
	var mu sync.Mutex
	var res []result
	var wg sync.WaitGroup
	start := time.Now()
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			rnd := rand.New(rand.NewSource(int64(id) + start.UnixNano()))
			for ctx.Err() == nil {
				kind := o.mode
				if kind == "mix" {
					kind = []string{"chat", "stream", "decide"}[rnd.Intn(3)]
				}
				// in-flight requests finish after the step ends, so the step's
				// numbers include the tail rather than cutting it off
				r := c.do(context.Background(), kind, 0)
				mu.Lock()
				res = append(res, r)
				mu.Unlock()
				// a rejected client does not hammer: back off a little
				if r.outcome != "ok" && !o.retry {
					time.Sleep(100 * time.Millisecond)
				}
			}
		}(i)
	}
	// probe /readyz while the step runs
	var probes []time.Duration
	probeFail := 0
	pdone := make(chan struct{})
	if o.probe > 0 {
		go func() {
			defer close(pdone)
			t := time.NewTicker(o.probe)
			defer t.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case <-t.C:
				}
				t0 := time.Now()
				req, _ := http.NewRequest(http.MethodGet, o.url+"/readyz", nil)
				pc, pcancel := context.WithTimeout(context.Background(), 10*time.Second)
				resp, err := c.http.Do(req.WithContext(pc))
				if err == nil {
					io.Copy(io.Discard, resp.Body)
					resp.Body.Close()
				}
				pcancel()
				if err != nil || resp.StatusCode != 200 {
					probeFail++
					continue
				}
				probes = append(probes, time.Since(t0))
			}
		}()
	} else {
		close(pdone)
	}
	wg.Wait()
	<-pdone
	el := time.Since(start).Seconds()
	s := step{Mode: o.mode, Concurrency: n, Seconds: el, Outcomes: map[string]int{}, RetryAfter: map[string]int{}, ProbeFail: probeFail}
	var lat, ttft []time.Duration
	buckets := map[int64]map[string]int{}
	for _, r := range res {
		s.Outcomes[r.outcome]++
		s.Retries += r.retries
		if r.status == 503 {
			s.RetryAfter[r.retryAfter]++
		}
		if r.outcome == "ok" {
			lat = append(lat, r.latency)
			s.Tokens += r.tokens
			if r.ttft > 0 {
				ttft = append(ttft, r.ttft)
			}
		}
		sec := r.start.Add(r.latency).Unix()
		if buckets[sec] == nil {
			buckets[sec] = map[string]int{}
		}
		buckets[sec][r.outcome]++
	}
	s.Latency, s.TTFT, s.Probe = percentiles(lat), percentiles(ttft), percentiles(probes)
	s.TokPerSec = float64(s.Tokens) / el
	s.ReqPerSec = float64(s.Outcomes["ok"]) / el
	s.MetricsHead = scrapeMetrics(c, o)
	if tl != nil {
		var secs []int64
		for k := range buckets {
			secs = append(secs, k)
		}
		sort.Slice(secs, func(i, j int) bool { return secs[i] < secs[j] })
		for _, k := range secs {
			for oc, cnt := range buckets[k] {
				fmt.Fprintf(tl, "%d,%d,%s,%d\n", k, n, oc, cnt)
			}
		}
	}
	return s
}

// scrapeMetrics keeps the server's plain gauges and counters (not histograms).
func scrapeMetrics(c *client, o opts) map[string]string {
	req, _ := http.NewRequest(http.MethodGet, o.url+"/metrics", nil)
	if o.key != "" {
		req.Header.Set("Authorization", "Bearer "+o.key)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	m := map[string]string{}
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		l := sc.Text()
		if strings.HasPrefix(l, "#") || strings.Contains(l, "_bucket") || strings.Contains(l, "_sum") || strings.Contains(l, "_count") {
			continue
		}
		if f := strings.Fields(l); len(f) == 2 {
			m[f[0]] = f[1]
		}
	}
	return m
}

func printStep(s step) {
	var oc []string
	for k, v := range s.Outcomes {
		oc = append(oc, fmt.Sprintf("%s=%d", k, v))
	}
	sort.Strings(oc)
	fmt.Printf("c=%-3d %5.0fs  %s  | ok p50 %.0f p90 %.0f p99 %.0f max %.0f ms | ttft p50 %.0f p99 %.0f | %.1f tok/s %.2f req/s | readyz p99 %.1f max %.1f ms fail %d | retry-after %v\n",
		s.Concurrency, s.Seconds, strings.Join(oc, " "), s.Latency.P50, s.Latency.P90, s.Latency.P99, s.Latency.Max,
		s.TTFT.P50, s.TTFT.P99, s.TokPerSec, s.ReqPerSec, s.Probe.P99, s.Probe.Max, s.ProbeFail, s.RetryAfter)
}

// ---------------------------------------------------------------- scenarios

// scenarioAbort: a client opens a stream, reads abortAfter chunks and hangs
// up; a second client sends a short request at once. The second client's
// wait is how long the engine stayed busy after the hang-up.
func scenarioAbort(c *client, o opts) {
	o2 := o
	o2.maxTokens = 2048 // long enough that only a working cancel frees the engine early
	c2 := &client{o: o2, http: c.http}
	var waits []time.Duration
	fails := 0
	for i := 0; i < o.repeat; i++ {
		r := c2.do(context.Background(), "stream", o.abortAfter)
		if r.outcome != "aborted" {
			fmt.Printf("round %d: first request %s (status %d), not aborted\n", i, r.outcome, r.status)
			fails++
			continue
		}
		t0 := time.Now()
		short := *c
		short.o.maxTokens = 1
		r2 := short.do(context.Background(), "chat", 0)
		w := time.Since(t0)
		fmt.Printf("round %d: aborted after %v (ttft %v); next request %s in %v\n", i, r.latency.Round(time.Millisecond), r.ttft.Round(time.Millisecond), r2.outcome, w.Round(time.Millisecond))
		if r2.outcome != "ok" {
			fails++
			continue
		}
		waits = append(waits, w)
	}
	p := percentiles(waits)
	fmt.Printf("abort: %d rounds, %d failed; next request served in p50 %.0f p99 %.0f max %.0f ms\n", o.repeat, fails, p.P50, p.P99, p.Max)
}

// scenarioSlowRead: one client starts a long stream and reads nothing; a
// second client then asks for one token. If the server waits on the stalled
// reader the second client is held until the write timeout.
func scenarioSlowRead(c *client, o opts) {
	body, _ := json.Marshal(map[string]any{
		"messages":   []map[string]string{{"role": "user", "content": "Write a very long story about the sea, as long as you can."}},
		// a short generation with a large answer per token (20 alternatives
		// each): it finishes quickly, but outgrows a stalled client's socket
		"max_tokens": o.maxTokens, "stream": true, "logprobs": true, "top_logprobs": 20,
	})
	u := strings.TrimPrefix(strings.TrimPrefix(o.url, "http://"), "https://")
	if strings.HasPrefix(o.url, "https://") {
		fatal("slowread: use plain http (raw socket client)")
	}
	conn, err := net.Dial("tcp", u)
	if err != nil {
		fatal("%v", err)
	}
	defer conn.Close()
	if tc, ok := conn.(*net.TCPConn); ok {
		tc.SetReadBuffer(4096) // keep the client's own buffer small
	}
	auth := ""
	if o.key != "" {
		auth = "Authorization: Bearer " + o.key + "\r\n"
	}
	fmt.Fprintf(conn, "POST /v1/chat/completions HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n%sContent-Length: %d\r\n\r\n%s", u, auth, len(body), body)
	t0 := time.Now()
	time.Sleep(2 * time.Second) // let the stalled request take the engine
	short := *c
	short.o.maxTokens = 1
	done := make(chan result, 1)
	go func() { done <- short.do(context.Background(), "chat", 0) }()
	select {
	case r := <-done:
		fmt.Printf("slowread: second request %s (status %d) after %v while the stalled client held its connection\n", r.outcome, r.status, time.Since(t0).Round(time.Millisecond))
	case <-time.After(o.hold):
		fmt.Printf("slowread: second request not served within %v; releasing the stalled client\n", o.hold)
		conn.Close()
		r := <-done
		fmt.Printf("slowread: second request %s %v after release\n", r.outcome, time.Since(t0).Round(time.Millisecond))
	}
}
