package main

import (
	"bytes"
	"io"
	"net/http"
	"runtime"
	"runtime/metrics"
	"sync"
	"testing"
	"time"
)

func TestCheckShape(t *testing.T) {
	lim := jsonLimits{depth: 4, containers: 5, values: 8, elements: 3}
	for _, c := range []struct {
		body string
		ok   bool
	}{
		{`{"a":[1,2,{"b":"c"}]}`, true},
		{`[[[[1]]]]`, true},
		{`[[[[[1]]]]]`, false},              // depth 5
		{`[{},{},{},{},{}]`, false},         // 6 containers
		{`[1,2,3,4,5,6,7,8]`, true},         // 8 values, all numbers
		{`[1,2,3,4,5,6,7,8,9]`, false},      // 9 values
		{`["a","b","c"]`, true},             // 3 elements
		{`["a","b","c","d"]`, false},        // 4 elements, not numbers
		{`[1,2,3,"d"]`, false},              // 4 elements, not all numbers
		{`[[1],[2],[3],[4]]`, false},        // arrays are not numbers
		{`{"a":1,"b":2,"c":3,"d":4}`, true}, // objects: no element limit
		{`["[[[[[[","{{{{{{"]`, true},       // brackets inside strings do not count
		{`["a\"[[[[[[","b\\"]`, true},       // nor after escaped quotes
		{`{"k":true,"l":null,"m":-1.5e3}`, true},
		{`]]]]]]}}}}`, true}, // unbalanced: left to the decoder
	} {
		err := checkShape([]byte(c.body), lim)
		if (err == nil) != c.ok {
			t.Errorf("%s: err %v, want ok %v", c.body, err, c.ok)
		}
	}
	for _, c := range []struct {
		body string
		n    int
	}{{`[]`, 0}, {` [ ] `, 0}, {`[1]`, 1}, {`["a,b",[1,2],{"x":[3,4]},4]`, 4}, {`"s"`, -1}, {`{}`, -1}, {`[""]`, 1}} {
		if n := arrayLen([]byte(c.body)); n != c.n {
			t.Errorf("arrayLen(%s) = %d, want %d", c.body, n, c.n)
		}
	}
}

// heapPeak samples the live heap until stop is closed and reports the peak.
func heapPeak(stop <-chan struct{}) <-chan uint64 {
	out := make(chan uint64, 1)
	go func() {
		s := []metrics.Sample{{Name: "/memory/classes/heap/objects:bytes"}}
		var peak uint64
		for {
			metrics.Read(s)
			peak = max(peak, s[0].Value.Uint64())
			select {
			case <-stop:
				out <- peak
				return
			case <-time.After(time.Millisecond):
			}
		}
	}()
	return out
}

func repeatBody(pre, el, post string, size int) []byte {
	var b bytes.Buffer
	b.WriteString(pre)
	for b.Len()+len(el)+len(post) <= size {
		b.WriteString(el)
	}
	b.WriteString(post)
	return b.Bytes()
}

// Many connections, each sending a body made to cost far more memory decoded
// than its size, must not be able to grow the heap past a small bound, and
// each must be answered quickly.
func TestPreAdmissionMemoryBounded(t *testing.T) {
	const conns = 120
	const limitMiB = 96
	cases := []struct {
		name, path string
		body       []byte
	}{
		{"empty messages", "/v1/chat/completions", repeatBody(`{"messages":[{}`, `,{}`, `]}`, 1<<20)},
		{"empty messages, 16000", "/v1/chat/completions", repeatBody(`{"messages":[{}`, `,{}`, `]}`, 3*16000)},
		{"empty messages under the limits", "/v1/chat/completions", repeatBody(`{"messages":[{}`, `,{}`, `]}`, 3*4000)},
		{"text parts", "/v1/chat/completions", repeatBody(`{"messages":[{"role":"user","content":[{"type":"text","text":""}`, `,{"type":"text","text":""}`, `]}]}`, 1<<20)},
		{"nesting", "/v1/chat/completions", repeatBody(`{"messages":`, `[`, ``, 1<<20)},
		{"embedding strings", "/v1/embeddings", repeatBody(`{"input":[""`, `,""`, `]}`, 1<<20)},
		{"embedding strings under the limits", "/v1/embeddings", repeatBody(`{"input":[""`, `,""`, `]}`, 3*262000)},
		{"embedding token ids under the limits", "/v1/embeddings", repeatBody(`{"input":[[1`, `,1`, `]]}`, 2*262000)},
		{"rerank documents under the limits", "/v1/rerank", repeatBody(`{"query":"q","documents":[""`, `,""`, `]}`, 3*262000)},
		{"rerank numbers", "/v1/rerank", repeatBody(`{"query":"q","documents":[1`, `,1`, `]}`, 2*262000)},
		{"decide options under the limits", "/v1/decide", repeatBody(`{"questions":[{"question":"q","options":[""`, `,""`, `]}]}`, 3*262000)},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, ts := newTestServer(t, newFake("a"), func(c *Config) {
				c.Workers, c.Slots, c.QueueSize = 1, 4, 4
				c.MaxBodyBytes, c.MaxMessages = 1<<20, 256
			})
			runtime.GC()
			s := []metrics.Sample{{Name: "/memory/classes/heap/objects:bytes"}}
			metrics.Read(s)
			base := s[0].Value.Uint64()
			stop := make(chan struct{})
			peakc := heapPeak(stop)
			tr := &http.Transport{MaxIdleConnsPerHost: conns}
			defer tr.CloseIdleConnections()
			cl := &http.Client{Transport: tr, Timeout: 30 * time.Second}
			var wg sync.WaitGroup
			var mu sync.Mutex
			codes := map[int]int{}
			var slowest time.Duration
			start := make(chan struct{})
			for i := 0; i < conns; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					<-start
					t0 := time.Now()
					resp, err := cl.Post(ts.URL+c.path, "application/json", bytes.NewReader(c.body))
					code := -1
					if err == nil {
						if resp.StatusCode == http.StatusServiceUnavailable && resp.Header.Get("Retry-After") == "" {
							t.Error("503 without Retry-After")
						}
						io.Copy(io.Discard, resp.Body)
						resp.Body.Close()
						code = resp.StatusCode
					}
					mu.Lock()
					codes[code]++
					slowest = max(slowest, time.Since(t0))
					mu.Unlock()
				}()
			}
			close(start)
			wg.Wait()
			close(stop)
			peak := <-peakc
			grew := (int64(peak) - int64(base)) >> 20
			t.Logf("%d bytes x %d: statuses %v, slowest %v, heap grew %d MiB", len(c.body), conns, codes, slowest.Round(time.Millisecond), grew)
			if grew > limitMiB {
				t.Errorf("heap grew %d MiB, want at most %d", grew, limitMiB)
			}
			if slowest > 10*time.Second {
				t.Errorf("slowest answer took %v", slowest)
			}
			if codes[-1] > 0 {
				t.Errorf("%d requests failed without an answer", codes[-1])
			}
			resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
			if resp.StatusCode != http.StatusOK {
				t.Errorf("normal request afterwards: %d %v", resp.StatusCode, m)
			}
		})
	}
}

// With every place taken by requests still sending their bodies, the next
// is answered 503 with Retry-After without its body being read; once the
// places are free requests are served again.
func TestAdmissionBusy(t *testing.T) {
	_, ts := newTestServer(t, newFake("a"), func(c *Config) { c.MaxPending = 2 })
	var writers []*io.PipeWriter
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		pr, pw := io.Pipe()
		writers = append(writers, pw)
		pw2 := pw
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", pr)
			if err == nil {
				io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode != http.StatusOK {
					t.Errorf("held request: %d", resp.StatusCode)
				}
			}
		}()
		pw2.Write([]byte(`{"messages":`))
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
		if resp.StatusCode == http.StatusServiceUnavailable {
			if errCode(m) != "server_busy" || resp.Header.Get("Retry-After") != "3" {
				t.Fatalf("busy answer: %v, Retry-After %q", m, resp.Header.Get("Retry-After"))
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("never busy: %d %v", resp.StatusCode, m)
		}
		time.Sleep(10 * time.Millisecond)
	}
	for _, pw := range writers {
		io.WriteString(pw, `[{"role":"user","content":"hi"}]}`)
		pw.Close()
	}
	wg.Wait()
	if resp, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != http.StatusOK {
		t.Fatalf("after the places were freed: %d %v", resp.StatusCode, m)
	}
}

func TestPendingLimitDefault(t *testing.T) {
	if n := pendingLimit(Config{Workers: 2, Slots: 4, QueueSize: 4}); n != 12 {
		t.Errorf("default %d, want 12", n)
	}
	if n := pendingLimit(Config{Workers: 2, Slots: 4, QueueSize: 4, MaxPending: 3}); n != 3 {
		t.Errorf("MAX_PENDING %d, want 3", n)
	}
}
