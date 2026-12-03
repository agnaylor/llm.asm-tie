package main

// A fake worker with slots (FAKE_WORKER=slots:N, or slots:N:score for an
// engine that runs SCORE and POINT in a slot beside the others), so the
// supervisor, pool and queue can be tested with several slots without the
// engine. It follows the worker protocol's slot rules: frames carry their
// slot, a GENERATE runs in its slot while others run, and a SCORE or POINT
// gets error 13 while any slot is busy unless the engine runs them in a
// slot. Each generated token takes 5 ms.

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"os"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func fakeSlotWorker(mode string) {
	le := binary.LittleEndian
	parts := strings.Split(mode, ":")
	nslots, _ := strconv.Atoi(parts[1])
	inSlot := len(parts) > 2 && parts[2] == "score"
	var wmu sync.Mutex
	out := bufio.NewWriter(os.Stdout)
	send := func(slot int, typ byte, p []byte) {
		wmu.Lock()
		defer wmu.Unlock()
		out.Write(setSlot(frameBytes(typ, p), slot))
		out.Flush()
	}
	ready := make([]byte, 36)
	le.PutUint32(ready[0:], 1)
	le.PutUint32(ready[4:], 151936)
	le.PutUint32(ready[8:], 512)
	le.PutUint32(ready[12:], 8192)
	le.PutUint32(ready[16:], 8192)
	le.PutUint32(ready[32:], 1)
	ready = le.AppendUint32(ready, uint32(nslots))
	if inSlot {
		ready = le.AppendUint32(ready, readyScoreInSlot)
	}
	send(0, frameReady, ready)

	var mu sync.Mutex
	busy := make([]chan struct{}, nslots) // per slot: closed to cancel; nil when free
	var wg sync.WaitGroup
	free := func(slot int) {
		mu.Lock()
		busy[slot] = nil
		mu.Unlock()
	}
	anyBusy := func() bool {
		for _, c := range busy {
			if c != nil {
				return true
			}
		}
		return false
	}
	sendErr := func(slot int, code uint32, msg string) {
		send(slot, frameError, append(le.AppendUint32(le.AppendUint32(nil, code), uint32(len(msg))), msg...))
	}
	// score sends one SCORED per CAND (value -(cand + 1) - group), or one
	// HIDDEN per MARK, after 20 ms per group, then DONE; cancel ends it.
	score := func(slot int, typ byte, payload []byte, cancel chan struct{}) []byte {
		var g, c, n, toks uint32
		started := false
		stop := uint32(stopScored)
		if typ == framePoint {
			stop = stopPointed
		}
	segs:
		for o := 16; o+8 <= len(payload); {
			kind, ln := le.Uint32(payload[o:]), le.Uint32(payload[o+4:])
			o += 8
			switch kind {
			case segTokens:
				o += 4 * int(ln)
				toks += ln
			case segText, segChat:
				o += int(ln)
				toks += ln
			case segGroup:
				select {
				case <-cancel:
					stop = stopCancelled
					break segs
				case <-time.After(20 * time.Millisecond):
				}
				if started {
					g++
				}
				started, c = true, 0
			case segCand:
				sc := le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(nil, g), c), 1), 42)
				sc = le.AppendUint64(sc, math.Float64bits(-float64(c+1)-float64(g)))
				send(slot, frameScored, sc)
				c++
				n++
			case segMark:
				h := le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(nil, g), c), 3), toks-1)
				for _, v := range []float32{float32(g), float32(c), float32(toks)} {
					h = le.AppendUint32(h, math.Float32bits(v))
				}
				send(slot, frameHidden, h)
				c++
				n++
			}
		}
		done := make([]byte, 40)
		le.PutUint32(done[0:], stop)
		le.PutUint32(done[8:], toks)
		le.PutUint32(done[12:], n)
		return done
	}
	generate := func(slot int, payload []byte, cancel chan struct{}) []byte {
		maxTok := le.Uint32(payload[4:])
		stop := uint32(stopMaxTokens)
		var n uint32
	gen:
		for n < maxTok {
			select {
			case <-cancel:
				stop = stopCancelled
				break gen
			case <-time.After(5 * time.Millisecond):
			}
			tok := le.AppendUint32(le.AppendUint32(nil, n), 2)
			send(slot, frameToken, append(tok, 't', byte('0'+n%10)))
			n++
		}
		done := make([]byte, 40)
		le.PutUint32(done[0:], stop)
		le.PutUint32(done[8:], 3)
		le.PutUint32(done[12:], n)
		return done
	}

	r := bufio.NewReader(os.Stdin)
	for {
		var h [8]byte
		if _, err := io.ReadFull(r, h[:]); err != nil {
			break
		}
		p := make([]byte, le.Uint32(h[:]))
		if _, err := io.ReadFull(r, p); err != nil {
			break
		}
		slot := int(le.Uint16(h[6:]))
		if slot >= nslots {
			sendErr(slot, errFrame, "bad slot")
			continue
		}
		typ := h[5]
		mu.Lock()
		switch {
		case typ == frameCancel:
			if c := busy[slot]; c != nil {
				select {
				case <-c:
				default:
					close(c)
				}
			}
			mu.Unlock()
		case busy[slot] != nil, (typ == frameScore || typ == framePoint) && !inSlot && anyBusy():
			mu.Unlock()
			sendErr(slot, 13, "slot busy")
		case (typ == frameScore || typ == framePoint) && !inSlot:
			mu.Unlock()
			send(slot, frameDone, score(slot, typ, p, make(chan struct{}))) // alone, holding the frame loop, as the engine does
		default:
			c := make(chan struct{})
			busy[slot] = c
			mu.Unlock()
			wg.Add(1)
			go func() {
				defer wg.Done()
				var done []byte
				if typ == frameGenerate {
					done = generate(slot, p, c)
				} else {
					done = score(slot, typ, p, c)
				}
				free(slot) // before DONE, as the engine frees a slot when it sends it
				send(slot, frameDone, done)
			}()
		}
	}
	mu.Lock()
	for _, c := range busy {
		if c != nil {
			close(c)
		}
	}
	mu.Unlock()
	wg.Wait()
}

// newSlotSupervisor starts a fake slot worker (mode slots:N[:score]) behind a
// supervisor configured for slots views.
func newSlotSupervisor(t *testing.T, mode string, slots int) (*Supervisor, *Pool) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("FAKE_WORKER", mode)
	s := NewSupervisor(SupervisorConfig{
		Argv: []string{exe, "-test.run=^$"}, StartupTimeout: 5 * time.Second, CancelTimeout: 2 * time.Second,
		StopTimeout: time.Second, BackoffMin: 50 * time.Millisecond, BackoffMax: 200 * time.Millisecond,
		StableAfter: time.Minute, Slots: slots,
	}, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
	var ws []poolWorker
	for i := range slots {
		ws = append(ws, s.View(i))
	}
	go s.Run()
	t.Cleanup(s.Stop)
	waitReady(t, s, true)
	return s, NewPool(ws)
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// An engine that reports one slot when four are configured (the x86 engine
// with the default SLOTS) runs one request; the others wait in the queue,
// where QUEUE_SIZE and the queue depth count them, not in the pool.
func TestQueueFollowsReportedSlots(t *testing.T) {
	sup, pool := newSlotSupervisor(t, "slots:1", 4)
	if sup.Slots() != 1 || pool.Capacity() != 1 {
		t.Fatalf("slots %d capacity %d", sup.Slots(), pool.Capacity())
	}
	s, ts := newTestServer(t, pool, func(c *Config) { c.QueueSize = 2 })
	long := `{"messages":[{"role":"user","content":"hi"}],"max_tokens":60}`
	codes := make(chan int, 3)
	for i := range 3 {
		go func() {
			resp, _ := post(t, ts, long)
			codes <- resp.StatusCode
		}()
		waitFor(t, "request admitted or queued", func() bool { return s.queue.InFlight()+s.queue.Depth() == i+1 })
	}
	if s.queue.InFlight() != 1 || s.queue.Depth() != 2 {
		t.Fatalf("in flight %d, waiting %d; want 1 and 2", s.queue.InFlight(), s.queue.Depth())
	}
	resp, m := post(t, ts, long)
	if resp.StatusCode != 503 || errCode(m) != "queue_full" {
		t.Fatalf("fourth request: %d %v", resp.StatusCode, m)
	}
	for range 3 {
		if c := <-codes; c != 200 {
			t.Fatalf("status %d", c)
		}
	}
}

// A SCORE waiting for the slots to be free (an engine that runs it only
// alone) still ends with its context, and the requests held back behind it
// go on as soon as it gives up, instead of waiting for the long request.
func TestSlotWaitEndsWithContext(t *testing.T) {
	sup, _ := newSlotSupervisor(t, "slots:2", 2)
	long := make(chan error, 1)
	go func() {
		_, err := sup.View(0).Generate(context.Background(), simpleReq(600), func(uint32, []byte) error { return nil })
		long <- err
	}()
	waitFor(t, "the long request to start", func() bool {
		sup.gate.mu.Lock()
		defer sup.gate.mu.Unlock()
		return sup.gate.shared == 1
	})
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	t0 := time.Now()
	sreq := &ScoreRequest{Groups: []ScoreGroup{{Own: []Segment{{Kind: segTokens, Tokens: []uint32{1}}},
		Cands: [][]Segment{{{Kind: segTokens, Tokens: []uint32{2}}}}}}}
	if _, _, err := sup.View(1).Score(ctx, sreq); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("score behind a long request: %v", err)
	}
	if d := time.Since(t0); d > time.Second {
		t.Fatalf("score gave up after %v, its timeout was 200ms", d)
	}
	t0 = time.Now()
	d, err := sup.View(1).Generate(context.Background(), simpleReq(2), func(uint32, []byte) error { return nil })
	if err != nil || d.NGen != 2 {
		t.Fatalf("second request: %v %+v", err, d)
	}
	if d := time.Since(t0); d > time.Second {
		t.Fatalf("second request took %v beside the long one", d)
	}
	select {
	case err := <-long:
		t.Fatalf("long request already ended: %v", err)
	default:
	}
	if err := <-long; err != nil {
		t.Fatal(err)
	}
}

// The time of each question of a decide counts from when the engine got the
// request, not from before its wait for the slots to be free.
func TestDecideTimeExcludesSlotWait(t *testing.T) {
	sup, pool := newSlotSupervisor(t, "slots:2", 2)
	_, ts := newTestServer(t, pool, nil)
	go sup.View(0).Generate(context.Background(), simpleReq(80), func(uint32, []byte) error { return nil })
	waitFor(t, "the chat to start", func() bool {
		sup.gate.mu.Lock()
		defer sup.gate.mu.Unlock()
		return sup.gate.shared == 1
	})
	body := `{"input":"x","questions":[{"id":"a","type":"bool"},{"id":"b","type":"bool"}]}`
	resp, err := http.Post(ts.URL+"/v1/decide", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var m struct {
		Decisions []struct{ Ms float64 } `json:"decisions"`
		Timing    struct {
			TotalMs float64 `json:"total_ms"`
		} `json:"timing"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&m); err != nil || resp.StatusCode != 200 || len(m.Decisions) != 2 {
		t.Fatalf("%d %v %+v", resp.StatusCode, err, m)
	}
	if m.Timing.TotalMs < 300 {
		t.Fatalf("total %.0f ms: the decide did not wait for the chat", m.Timing.TotalMs)
	}
	if ms := m.Decisions[0].Ms; ms > 200 {
		t.Fatalf("first question %.0f ms of a %.0f ms request: it includes the wait", ms, m.Timing.TotalMs)
	}
}

// An engine that runs SCORE and POINT in a slot (READY feature bit 0) gets
// them while another slot generates; they finish before the long request
// and give the same answers as alone. Without the feature they wait.
func TestScoreInSlot(t *testing.T) {
	sreq := &ScoreRequest{Groups: []ScoreGroup{
		{Own: []Segment{{Kind: segTokens, Tokens: []uint32{1}}}, Cands: [][]Segment{{{Kind: segTokens, Tokens: []uint32{2}}}, {{Kind: segTokens, Tokens: []uint32{3}}}}},
		{Own: []Segment{{Kind: segTokens, Tokens: []uint32{4}}}, Cands: [][]Segment{{{Kind: segTokens, Tokens: []uint32{5}}}}},
	}}
	preq := &PointRequest{Groups: [][][]Segment{{{{Kind: segTokens, Tokens: []uint32{1, 2}}}, {{Kind: segTokens, Tokens: []uint32{3}}}}}}
	strip := func(sc []Scored) []Scored {
		out := append([]Scored(nil), sc...)
		for i := range out {
			out[i].At = 0
		}
		return out
	}
	for _, c := range []struct {
		mode   string
		inSlot bool
	}{{"slots:3:score", true}, {"slots:3", false}} {
		t.Run(c.mode, func(t *testing.T) {
			sup, _ := newSlotSupervisor(t, c.mode, 3)
			if got := sup.Info().ScoresInSlot(); got != c.inSlot {
				t.Fatalf("ScoresInSlot %v", got)
			}
			alone, _, err := sup.View(0).Score(context.Background(), sreq)
			if err != nil || len(alone) != 3 {
				t.Fatalf("alone: %v %v", alone, err)
			}
			hAlone, _, err := sup.View(0).Point(context.Background(), preq)
			if err != nil || len(hAlone) != 2 {
				t.Fatalf("point alone: %v %v", hAlone, err)
			}
			longDone := make(chan time.Time, 1)
			go func() {
				sup.View(0).Generate(context.Background(), simpleReq(100), func(uint32, []byte) error { return nil })
				longDone <- time.Now()
			}()
			waitFor(t, "the long request to start", func() bool {
				sup.gate.mu.Lock()
				defer sup.gate.mu.Unlock()
				return sup.gate.shared == 1
			})
			var wg sync.WaitGroup
			var side []Scored
			var hSide []Hidden
			var sErr, pErr error
			var sEnd, pEnd time.Time
			wg.Add(2)
			go func() {
				defer wg.Done()
				side, _, sErr = sup.View(1).Score(context.Background(), sreq)
				sEnd = time.Now()
			}()
			go func() {
				defer wg.Done()
				hSide, _, pErr = sup.View(2).Point(context.Background(), preq)
				pEnd = time.Now()
			}()
			wg.Wait()
			end := <-longDone
			if sErr != nil || pErr != nil {
				t.Fatalf("beside the long request: %v %v", sErr, pErr)
			}
			if !reflect.DeepEqual(strip(side), strip(alone)) {
				t.Fatalf("scores beside a request %v, alone %v", side, alone)
			}
			for i := range hSide {
				if hSide[i].Group != hAlone[i].Group || hSide[i].Mark != hAlone[i].Mark || !reflect.DeepEqual(hSide[i].Vec, hAlone[i].Vec) {
					t.Fatalf("vectors beside a request %v, alone %v", hSide, hAlone)
				}
			}
			if before := sEnd.Before(end) && pEnd.Before(end); before != c.inSlot {
				t.Fatalf("score and point ended before the long request: %v, want %v", before, c.inSlot)
			}
		})
	}
}

func metricValue(t *testing.T, s *Server, name string) float64 {
	t.Helper()
	var sb strings.Builder
	s.metrics.Write(&sb)
	for _, line := range strings.Split(sb.String(), "\n") {
		if v, ok := strings.CutPrefix(line, name+" "); ok {
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				t.Fatal(err)
			}
			return f
		}
	}
	t.Fatalf("no metric %s", name)
	return 0
}

func TestSlotMetrics(t *testing.T) {
	sup, pool := newSlotSupervisor(t, "slots:3", 3)
	s, ts := newTestServer(t, pool, nil)
	var wg sync.WaitGroup
	chat := func(n int) {
		defer wg.Done()
		resp, _ := post(t, ts, fmt.Sprintf(`{"messages":[{"role":"user","content":"hi"}],"max_tokens":%d}`, n))
		if resp.StatusCode != 200 {
			t.Errorf("chat: %d", resp.StatusCode)
		}
	}
	wg.Add(2)
	go chat(60)
	waitFor(t, "the first chat", func() bool { return sup.SlotsBusy() == 1 })
	go chat(40)
	waitFor(t, "the second chat", func() bool { return sup.SlotsBusy() == 2 })
	if v := metricValue(t, s, "asmllm_slots_busy"); v != 2 {
		t.Fatalf("slots busy %v", v)
	}
	if v := metricValue(t, s, "asmllm_slot_joins_total"); v != 1 {
		t.Fatalf("joins %v", v)
	}
	resp, err := http.Post(ts.URL+"/v1/decide", "application/json",
		strings.NewReader(`{"input":"x","questions":[{"id":"a","type":"bool"}]}`))
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("decide: %v %v", resp, err)
	}
	resp.Body.Close()
	wg.Wait()
	if v := metricValue(t, s, "asmllm_slots_busy"); v != 0 {
		t.Fatalf("slots busy at the end %v", v)
	}
	if v := metricValue(t, s, "asmllm_step_seconds_count"); v < 90 {
		t.Fatalf("steps %v, want one per token after the first (98)", v)
	}
	if v := metricValue(t, s, "asmllm_slot_wait_seconds_count"); v != 3 {
		t.Fatalf("slot waits %v, want 3", v)
	}
	if v := metricValue(t, s, "asmllm_slot_wait_seconds_sum"); v < 0.1 {
		t.Fatalf("slot wait %v s: the decide waited for the chats", v)
	}
}
