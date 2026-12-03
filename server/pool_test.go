package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// countingFake is a fakeEngine that records how many requests run at once.
type countingFake struct {
	*fakeEngine
	now, peak *atomic.Int32
	restarts  uint64
}

func (c *countingFake) Restarts() uint64 { return c.restarts }

func (c *countingFake) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	n := c.now.Add(1)
	for {
		p := c.peak.Load()
		if n <= p || c.peak.CompareAndSwap(p, n) {
			break
		}
	}
	defer c.now.Add(-1)
	return c.fakeEngine.Generate(ctx, req, onToken)
}

func newCountingPool(n int, delay time.Duration) (*Pool, []*countingFake, *atomic.Int32) {
	var now, peak atomic.Int32
	var fakes []*countingFake
	var ws []poolWorker
	for i := range n {
		f := &countingFake{fakeEngine: newFake("a", "b", "c"), now: &now, peak: &peak, restarts: uint64(i)}
		f.delay = delay
		fakes = append(fakes, f)
		ws = append(ws, f)
	}
	return NewPool(ws), fakes, &peak
}

func TestPoolRunsOnePerWorker(t *testing.T) {
	p, fakes, peak := newCountingPool(3, 20*time.Millisecond)
	if p.Slots() != 3 || p.Up() != 3 || !p.Ready() || p.Restarts() != 0+1+2 {
		t.Fatalf("slots %d up %d ready %v restarts %d", p.Slots(), p.Up(), p.Ready(), p.Restarts())
	}
	var wg sync.WaitGroup
	for range 3 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := p.Generate(context.Background(), &GenRequest{MaxTokens: 8}, func(uint32, []byte) error { return nil }); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if peak.Load() != 3 {
		t.Fatalf("peak concurrency %d, want 3", peak.Load())
	}
	for i, f := range fakes {
		if f.calls != 1 {
			t.Fatalf("worker %d ran %d requests, want 1", i, f.calls)
		}
	}
	// a fourth request while all three are busy waits for one to be given back
	for i := range 3 {
		if _, err := p.take(context.Background()); err != nil {
			t.Fatalf("take %d: %v", i, err)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := p.take(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("take with every worker busy: %v", err)
	}
	go func() {
		time.Sleep(30 * time.Millisecond)
		p.give(1)
	}()
	if i, err := p.take(context.Background()); err != nil || i != 1 {
		t.Fatalf("take after a give: %d %v", i, err)
	}
}

func TestPoolSkipsWorkersThatAreDown(t *testing.T) {
	p, fakes, _ := newCountingPool(3, 0)
	fakes[0].ready.Store(false)
	fakes[2].ready.Store(false)
	if p.Up() != 1 || !p.Ready() {
		t.Fatalf("up %d", p.Up())
	}
	for range 4 {
		if _, err := p.Generate(context.Background(), &GenRequest{MaxTokens: 8}, func(uint32, []byte) error { return nil }); err != nil {
			t.Fatal(err)
		}
	}
	if fakes[0].calls != 0 || fakes[1].calls != 4 || fakes[2].calls != 0 {
		t.Fatalf("calls %d %d %d", fakes[0].calls, fakes[1].calls, fakes[2].calls)
	}
	fakes[1].ready.Store(false)
	if p.Ready() {
		t.Fatal("ready with no worker up")
	}
	if _, err := p.Generate(context.Background(), &GenRequest{MaxTokens: 8}, func(uint32, []byte) error { return nil }); !errors.Is(err, errEngineUnavailable) {
		t.Fatalf("with no worker up: %v", err)
	}
}

func TestQueueSlots(t *testing.T) {
	q := NewQueueSlots(2, 3)
	var rel []func()
	for range 3 {
		r, err := q.Acquire(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		rel = append(rel, r)
	}
	if q.InFlight() != 3 || q.Depth() != 0 {
		t.Fatalf("in flight %d depth %d", q.InFlight(), q.Depth())
	}
	got := make(chan func(), 2)
	for range 2 {
		go func() {
			r, err := q.Acquire(context.Background())
			if err != nil {
				t.Error(err)
			}
			got <- r
		}()
	}
	deadline := time.Now().Add(time.Second)
	for q.Depth() != 2 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if _, err := q.Acquire(context.Background()); !errors.Is(err, errQueueFull) {
		t.Fatalf("third waiter: %v", err)
	}
	rel[0]()
	rel[0]() // twice is harmless
	r := <-got
	if q.InFlight() != 3 || q.Depth() != 1 {
		t.Fatalf("after one release: in flight %d depth %d", q.InFlight(), q.Depth())
	}
	r()
	(<-got)()
	rel[1]()
	rel[2]()
	if q.InFlight() != 0 || q.Depth() != 0 {
		t.Fatalf("at the end: in flight %d depth %d", q.InFlight(), q.Depth())
	}
}

func TestServerWithPoolRunsInParallel(t *testing.T) {
	p, _, peak := newCountingPool(2, 30*time.Millisecond)
	s, ts := newTestServer(t, p, nil)
	if s.queue.slots != 2 {
		t.Fatalf("queue slots %d", s.queue.slots)
	}
	var wg sync.WaitGroup
	for range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, _ := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
			if resp.StatusCode != 200 {
				t.Errorf("status %d", resp.StatusCode)
			}
		}()
	}
	wg.Wait()
	if peak.Load() != 2 {
		t.Fatalf("peak %d, want 2", peak.Load())
	}
	var sb strings.Builder
	s.metrics.Write(&sb)
	for _, want := range []string{"asmllm_workers 2", "asmllm_workers_up 2", "asmllm_engine_restarts_total 1"} {
		if !strings.Contains(sb.String(), want) {
			t.Fatalf("metrics lack %q:\n%s", want, sb.String())
		}
	}
}

func TestPlanWorkers(t *testing.T) {
	old := lessOne
	defer func() { lessOne = old }()
	lessOne = func() bool { return false }
	seq := func(a, b int) []int {
		var s []int
		for i := a; i < b; i++ {
			s = append(s, i)
		}
		return s
	}
	for _, c := range []struct {
		n, usable, threads int
		cpus               []int
		want               string
	}{
		{1, 8, 0, seq(0, 8), "[{[] 8}]"},
		{1, 8, 3, seq(0, 8), "[{[] 3}]"},
		{2, 4, 0, seq(0, 4), "[{[0 1] 2} {[2 3] 2}]"},
		{2, 8, 0, seq(0, 8), "[{[0 1 2 3] 4} {[4 5 6 7] 4}]"},
		{3, 8, 0, seq(0, 8), "[{[0 1 2] 3} {[3 4 5] 3} {[6 7] 2}]"},
		{2, 8, 2, seq(0, 8), "[{[0 1 2 3] 2} {[4 5 6 7] 2}]"},
		{2, 4, 0, seq(0, 8), "[{[0 1] 2} {[2 3] 2}]"}, // cgroup quota 4 of an 8-CPU mask
		{9, 4, 0, seq(0, 4), "[{[0] 1} {[1] 1} {[2] 1} {[3] 1}]"},
		{2, 80, 0, seq(0, 80), "[{[0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39] 32} {[40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79] 32}]"},
		{2, 6, 0, nil, "[{[] 3} {[] 3}]"}, // mask unknown: not pinned
		{2, 8, 0, []int{1, 3, 5, 7, 9, 11, 13, 15}, "[{[1 3 5 7] 4} {[9 11 13 15] 4}]"},
	} {
		if got := fmt.Sprint(planWorkers(c.n, c.cpus, c.usable, c.threads)); got != c.want {
			t.Errorf("planWorkers(%d, %v, %d, %d) = %s, want %s", c.n, c.cpus, c.usable, c.threads, got, c.want)
		}
	}
}

func TestCapWorkersByMemory(t *testing.T) {
	const g = int64(1) << 30
	for _, c := range []struct {
		n           int
		size, avail int64
		want        int
	}{
		{4, g, 16 * g, 4},
		{4, 2 * g, 5 * g, 2},
		{4, 8 * g, 4 * g, 1},
		{4, 0, 4 * g, 4},
		{4, g, 0, 4},
	} {
		if got := capWorkersByMemory(c.n, c.size, c.avail); got != c.want {
			t.Errorf("capWorkersByMemory(%d, %d, %d) = %d, want %d", c.n, c.size, c.avail, got, c.want)
		}
	}
}

func TestStartPinned(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("affinity is Linux only")
	}
	cpus := affinityCPUs()
	if len(cpus) < 2 {
		t.Skip("needs two CPUs")
	}
	want := cpus[len(cpus)-1]
	out, err := os.CreateTemp(t.TempDir(), "status")
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("grep", "Cpus_allowed_list", "/proc/self/status")
	cmd.Stdout = out
	if err := startPinned([]int{want}, cmd.Start); err != nil {
		t.Fatal(err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(out.Name())
	if got := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(string(b)), "Cpus_allowed_list:")); got != fmt.Sprint(want) {
		t.Fatalf("child's CPUs %q, want %d", got, want)
	}
	// this process keeps its mask
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if after := affinityCPUs(); !slices.Equal(after, cpus) {
		t.Fatalf("mask after: %v, before %v", after, cpus)
	}
}

// ownedFake is a slot of a fake engine: workers with the same owner are
// slots of one engine.
type ownedFake struct {
	*countingFake
	owner int
}

func (o *ownedFake) Owner() any { return o.owner }

// With several engines of several slots each, requests go to the engine
// with the fewest busy slots: two requests run on two engines, not on two
// slots of the first.
func TestPoolSpreadsOverEngines(t *testing.T) {
	_, fakes, _ := newCountingPool(6, 0)
	var ws []poolWorker
	for i, f := range fakes { // engines 0, 1, 2 with two slots each
		ws = append(ws, &ownedFake{f, i / 2})
	}
	p := NewPool(ws)
	var got []int
	for range 6 {
		i, err := p.take(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, i)
	}
	if want := []int{0, 2, 4, 1, 3, 5}; !slices.Equal(got, want) {
		t.Fatalf("takes %v, want %v", got, want)
	}
	p.give(2)
	p.give(3) // engine 1 idle
	if i, _ := p.take(context.Background()); i != 2 {
		t.Fatalf("take after engine 1 went idle: %d, want 2", i)
	}
}
