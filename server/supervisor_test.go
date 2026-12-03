package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"log/slog"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

// The test binary doubles as a fake worker (FAKE_WORKER=mode) so the
// supervisor, reaper and protocol client can be tested without the engine.
func TestMain(m *testing.M) {
	if mode := os.Getenv("FAKE_WORKER"); mode != "" {
		fakeWorker(mode)
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func fakeWorker(mode string) {
	if strings.HasPrefix(mode, "slots:") {
		fakeSlotWorker(mode)
		return
	}
	if strings.HasPrefix(mode, "arch:") {
		fakeArchWorker(mode)
		return
	}
	le := binary.LittleEndian
	out := bufio.NewWriter(os.Stdout)
	send := func(typ byte, p []byte) {
		out.Write(frameBytes(typ, p))
		out.Flush()
	}
	if mode == "noready" {
		time.Sleep(time.Hour)
	}
	ready := make([]byte, 36)
	le.PutUint32(ready[0:], 1)
	le.PutUint32(ready[4:], 151936)
	le.PutUint32(ready[8:], 512)
	le.PutUint32(ready[12:], 8192)
	le.PutUint32(ready[16:], 8192)
	le.PutUint32(ready[32:], 1)
	send(frameReady, ready)
	if mode == "noread" { // hung: never reads its input
		time.Sleep(time.Hour)
	}
	frames := make(chan frame)
	go func() {
		r := bufio.NewReader(os.Stdin)
		for {
			var h [8]byte
			if _, err := io.ReadFull(r, h[:]); err != nil {
				close(frames)
				return
			}
			p := make([]byte, le.Uint32(h[:]))
			if _, err := io.ReadFull(r, p); err != nil {
				close(frames)
				return
			}
			frames <- frame{typ: h[5], payload: p}
		}
	}()
	for f := range frames {
		if f.typ == frameScore { // one SCORED per CAND marker: -(candidate + 1) - group
			var g, c, n uint32
			started := false
			for o := 16; o+8 <= len(f.payload); {
				kind, ln := le.Uint32(f.payload[o:]), le.Uint32(f.payload[o+4:])
				o += 8
				switch kind {
				case segTokens:
					o += 4 * int(ln)
				case segText, segChat:
					o += int(ln)
				case segGroup:
					if started {
						g++
					}
					started, c = true, 0
				case segCand:
					sc := le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(nil, g), c), 1), 42)
					sc = le.AppendUint64(sc, math.Float64bits(-float64(c+1)-float64(g)))
					send(frameScored, sc)
					c++
					n++
				}
			}
			done := make([]byte, 40)
			le.PutUint32(done[0:], stopScored)
			le.PutUint32(done[8:], 9)
			le.PutUint32(done[12:], n)
			send(frameDone, done)
			continue
		}
		if f.typ == framePoint { // one HIDDEN per MARK: {group, mark, tokens so far}
			var g, m, n, toks uint32
			started := false
			for o := 16; o+8 <= len(f.payload); {
				kind, ln := le.Uint32(f.payload[o:]), le.Uint32(f.payload[o+4:])
				o += 8
				switch kind {
				case segTokens:
					o += 4 * int(ln)
					toks += ln
				case segText, segChat:
					o += int(ln)
					toks += ln
				case segGroup:
					if started {
						g++
					}
					started, m = true, 0
				case segMark:
					h := le.AppendUint32(le.AppendUint32(le.AppendUint32(le.AppendUint32(nil, g), m), 3), toks-1)
					for _, v := range []float32{float32(g), float32(m), float32(toks)} {
						h = le.AppendUint32(h, math.Float32bits(v))
					}
					send(frameHidden, h)
					m++
					n++
				}
			}
			done := make([]byte, 40)
			le.PutUint32(done[0:], stopPointed)
			le.PutUint32(done[8:], toks)
			le.PutUint32(done[12:], n)
			send(frameDone, done)
			continue
		}
		if f.typ != frameGenerate {
			continue // idle CANCEL
		}
		if mode == "crash" {
			os.Exit(3)
		}
		maxTok := le.Uint32(f.payload[4:])
		done := make([]byte, 40)
		stop := uint32(stopMaxTokens)
		var n uint32
	gen:
		for n < maxTok {
			select {
			case c, ok := <-frames:
				if !ok {
					os.Exit(0)
				}
				if c.typ == frameCancel && mode != "nocancel" {
					stop = stopCancelled
					break gen
				}
			case <-time.After(5 * time.Millisecond):
			}
			tok := le.AppendUint32(le.AppendUint32(nil, n), 2)
			tok = append(tok, 't', byte('0'+n%10))
			if le.Uint32(f.payload[0:])&flagLogprobs != 0 { // LOGPROBS before the TOKEN, top_n entries
				lp := le.AppendUint64(nil, math.Float64bits(-0.5*float64(n+1)))
				topN := le.Uint32(f.payload[28:])
				lp = le.AppendUint32(le.AppendUint32(lp, topN), 0)
				for k := uint32(0); k < topN; k++ {
					lp = le.AppendUint32(le.AppendUint32(lp, 100+k), 1)
					lp = le.AppendUint64(lp, math.Float64bits(-float64(k)))
					lp = append(lp, byte('a'+k))
				}
				send(frameLogprobs, lp)
			}
			send(frameToken, tok)
			n++
		}
		le.PutUint32(done[0:], stop)
		le.PutUint32(done[8:], 3)
		le.PutUint32(done[12:], n)
		send(frameDone, done)
	}
}

func newTestSupervisor(t *testing.T, mode string, cancelTimeout time.Duration) *Supervisor {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("FAKE_WORKER", mode)
	s := NewSupervisor(SupervisorConfig{
		Argv: []string{exe, "-test.run=^$"}, StartupTimeout: 2 * time.Second, CancelTimeout: cancelTimeout,
		StopTimeout: time.Second, BackoffMin: 50 * time.Millisecond, BackoffMax: 200 * time.Millisecond,
		StableAfter: time.Minute,
	}, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
	go s.Run()
	t.Cleanup(s.Stop)
	return s
}

func waitReady(t *testing.T, s *Supervisor, want bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for s.Ready() != want {
		if time.Now().After(deadline) {
			t.Fatalf("Ready() never became %v", want)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func simpleReq(n uint32) *GenRequest {
	return &GenRequest{Segments: []Segment{{Kind: segTokens, Tokens: []uint32{1}}}, MaxTokens: n, TopP: 1, Reset: true}
}

func TestSupervisorGenerateAndCancel(t *testing.T) {
	s := newTestSupervisor(t, "normal", time.Second)
	waitReady(t, s, true)
	if s.Info().MaxSeq != 512 {
		t.Fatalf("info %+v", s.Info())
	}
	var got []byte
	d, err := s.Generate(context.Background(), simpleReq(4), func(_ uint32, b []byte) error {
		got = append(got, b...)
		return nil
	})
	if err != nil || d.NGen != 4 || d.Stop != stopMaxTokens || string(got) != "t0t1t2t3" {
		t.Fatalf("%v %+v %q", err, d, got)
	}
	// cancel through ctx
	ctx, cancel := context.WithCancel(context.Background())
	d, err = s.Generate(ctx, simpleReq(1000), func(id uint32, _ []byte) error {
		if id == 2 {
			cancel()
		}
		return nil
	})
	if err != nil || d.Stop != stopCancelled || d.NGen >= 1000 {
		t.Fatalf("ctx cancel: %v %+v", err, d)
	}
	// cancel through onToken error
	d, err = s.Generate(context.Background(), simpleReq(1000), func(id uint32, _ []byte) error {
		if id == 1 {
			return errors.New("client gone")
		}
		return nil
	})
	if err != nil || d.Stop != stopCancelled {
		t.Fatalf("onToken cancel: %v %+v", err, d)
	}
	if s.Restarts() != 0 {
		t.Fatalf("restarts %d", s.Restarts())
	}
}

func TestSupervisorRestartsCrashedWorker(t *testing.T) {
	s := newTestSupervisor(t, "crash", time.Second)
	waitReady(t, s, true)
	_, err := s.Generate(context.Background(), simpleReq(3), func(uint32, []byte) error { return nil })
	if !errors.Is(err, errEngineDied) {
		t.Fatalf("got %v, want errEngineDied", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for s.Restarts() < 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	waitReady(t, s, true)
	if s.Restarts() < 1 {
		t.Fatal("no restart recorded")
	}
}

func TestSupervisorKillsWorkerIgnoringCancel(t *testing.T) {
	s := newTestSupervisor(t, "nocancel", 100*time.Millisecond)
	waitReady(t, s, true)
	ctx, cancel := context.WithCancel(context.Background())
	_, err := s.Generate(ctx, simpleReq(100000), func(id uint32, _ []byte) error {
		if id == 1 {
			cancel()
		}
		return nil
	})
	if !errors.Is(err, errCancelTimeout) {
		t.Fatalf("got %v", err)
	}
	if s.Ready() {
		t.Fatal("still ready right after the kill")
	}
	deadline := time.Now().Add(5 * time.Second)
	for s.Restarts() < 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	waitReady(t, s, true)
	if s.Restarts() < 1 {
		t.Fatal("not restarted")
	}
}

func TestSupervisorStartupTimeout(t *testing.T) {
	s := newTestSupervisor(t, "noready", time.Second)
	time.Sleep(300 * time.Millisecond)
	if s.Ready() {
		t.Fatal("ready without READY frame")
	}
	if _, err := s.Generate(context.Background(), simpleReq(1), nil); !errors.Is(err, errEngineUnavailable) {
		t.Fatalf("got %v", err)
	}
}

func TestSupervisorStopEndsWorker(t *testing.T) {
	s := newTestSupervisor(t, "normal", time.Second)
	waitReady(t, s, true)
	s.mu.Lock()
	pid := s.cur.pid
	s.mu.Unlock()
	s.Stop()
	if s.Ready() {
		t.Fatal("ready after Stop")
	}
	if _, err := os.Stat("/proc/" + strconv.Itoa(pid)); err == nil {
		t.Fatalf("worker %d still exists after Stop", pid)
	}
}

// An engine that stops reading its input does not hold a request (or the
// writer lock of every slot) forever: a frame that cannot be written within
// the cancel timeout fails the engine, which is restarted.
func TestSupervisorFailsEngineThatStopsReading(t *testing.T) {
	s := newTestSupervisor(t, "noread", 200*time.Millisecond)
	waitReady(t, s, true)
	big := &GenRequest{Segments: []Segment{{Kind: segText, Text: make([]byte, 65490)}}, MaxTokens: 1, TopP: 1}
	for i := range big.Segments[0].Text {
		big.Segments[0].Text[i] = 'a'
	}
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	res := make(chan error, 1)
	go func() {
		_, err := s.Generate(ctx, big, func(uint32, []byte) error { return nil })
		res <- err
	}()
	select {
	case err := <-res:
		if !errors.Is(err, errEngineDied) {
			t.Fatalf("got %v, want errEngineDied", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("request still blocked on a full pipe after 5 s")
	}
	deadline := time.Now().Add(5 * time.Second)
	for s.Restarts() < 1 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if s.Restarts() < 1 {
		t.Fatal("not restarted")
	}
}
