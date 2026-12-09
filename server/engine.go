package main

// Engine supervision: one asm-llm --worker child, restarted with backoff
// when it dies, driven one request at a time, or one per slot when the
// engine runs with --slots (each slot is a view, SlotView, that a Pool uses
// like a worker).

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// Engine is what the HTTP layer needs; Supervisor implements it, tests fake it.
type Engine interface {
	// Generate runs one request. onToken is called for each generated token;
	// if it returns an error the request is cancelled. When ctx ends the
	// request is cancelled too. A cancelled request still returns its Done
	// (Stop == stopCancelled) unless the engine had to be killed.
	Generate(ctx context.Context, req *GenRequest, onToken func(id uint32, b []byte) error) (*Done, error)
	// Score runs one SCORE request: no generation; one Scored per candidate,
	// in request order. Cancellation as for Generate.
	Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error)
	// Point runs one POINT request: no generation; one Hidden per part, in
	// request order. Cancellation as for Generate.
	Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error)
	Ready() bool
	Info() ReadyInfo
}

var (
	errEngineUnavailable = errors.New("engine not ready")
	errEngineDied        = errors.New("engine exited during the request")
	errCancelTimeout     = errors.New("engine did not acknowledge cancel; restarted")
)

// ---------------------------------------------------------------- reaper --

// Reaper collects exit statuses of child processes. As PID 1 it also reaps
// any orphan reparented to it (wait4(-1)); otherwise it waits only for the
// children it started, so it never steals another waiter's child.
type Reaper struct {
	mu      sync.Mutex
	all     bool
	watched map[int]chan syscall.WaitStatus
}

func NewReaper(reapAll bool) *Reaper {
	r := &Reaper{all: reapAll, watched: map[int]chan syscall.WaitStatus{}}
	sig := make(chan os.Signal, 16)
	signal.Notify(sig, syscall.SIGCHLD)
	go func() {
		tick := time.NewTicker(time.Second) // in case a SIGCHLD is coalesced
		defer tick.Stop()
		for {
			select {
			case <-sig:
			case <-tick.C:
			}
			r.reap()
		}
	}()
	return r
}

// Start starts cmd and registers its pid before any exit can be reaped.
func (r *Reaper) Start(cmd *exec.Cmd) (<-chan syscall.WaitStatus, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	ch := make(chan syscall.WaitStatus, 1)
	r.watched[cmd.Process.Pid] = ch
	return ch, nil
}

func (r *Reaper) reap() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.all {
		for {
			var ws syscall.WaitStatus
			pid, err := syscall.Wait4(-1, &ws, syscall.WNOHANG, nil)
			if err == syscall.EINTR {
				continue
			}
			if pid <= 0 || err != nil {
				return
			}
			if ch := r.watched[pid]; ch != nil {
				ch <- ws
				delete(r.watched, pid)
			}
		}
	}
	for pid, ch := range r.watched {
		var ws syscall.WaitStatus
		got, err := syscall.Wait4(pid, &ws, syscall.WNOHANG, nil)
		if got == pid || err == syscall.ECHILD {
			ch <- ws
			delete(r.watched, pid)
		}
	}
}

// ---------------------------------------------------------------- worker --

type workerProc struct {
	pid    int
	proc   *os.Process
	stdin  *os.File
	stdout *os.File
	frames chan frame   // closed when stdout ends or a frame is malformed
	slotCh []chan frame // --slots: frames by slot (dispatch), else nil
	exited chan struct{}
	status syscall.WaitStatus
	info   ReadyInfo
	log    *slog.Logger
	killed atomic.Bool
}

func (p *workerProc) kill() {
	select {
	case <-p.exited:
	default:
		p.killed.Store(true)
		_ = syscall.Kill(p.pid, syscall.SIGKILL)
	}
}

func (p *workerProc) readLoop() {
	defer close(p.frames)
	r := bufio.NewReaderSize(p.stdout, 64<<10)
	for {
		f, err := readFrame(r)
		if err != nil {
			if err != io.EOF && !errors.Is(err, os.ErrClosed) {
				p.log.Error("engine output", "err", err)
				p.kill()
			}
			return
		}
		p.frames <- f
	}
}

// dispatch hands each frame of an engine with several slots to its slot's
// channel; all of them are closed when the engine's output ends.
func (p *workerProc) dispatch() {
	defer func() {
		for _, c := range p.slotCh {
			close(c)
		}
	}()
	for f := range p.frames {
		if int(f.slot) >= len(p.slotCh) {
			p.log.Error("engine frame for a slot out of range", "slot", f.slot, "slots", len(p.slotCh))
			p.kill()
			for range p.frames {
			}
			return
		}
		p.slotCh[f.slot] <- f
	}
}

// --------------------------------------------------------------- slot gate --

// slotGate lets shared holders (requests in their own slots) run side by
// side and an exclusive holder (SCORE and POINT on an engine that runs them
// only with every slot free, or any request without slots) run alone. A
// waiting exclusive holder keeps new shared ones out, so it is not starved.
// Unlike a sync.RWMutex every wait ends when its context does: a request
// waiting here for its turn still times out and still notices that its
// client went away.
type slotGate struct {
	mu      sync.Mutex
	shared  int
	excl    bool
	waiting int           // exclusive holders waiting
	wake    chan struct{} // closed (and replaced) when the gate may have opened
}

func (g *slotGate) broadcast() {
	if g.wake != nil {
		close(g.wake)
		g.wake = nil
	}
}

func (g *slotGate) lock(ctx context.Context, exclusive bool) error {
	g.mu.Lock()
	if exclusive {
		g.waiting++
	}
	for {
		if exclusive && !g.excl && g.shared == 0 {
			g.waiting--
			g.excl = true
			g.mu.Unlock()
			return nil
		}
		if !exclusive && !g.excl && g.waiting == 0 {
			g.shared++
			g.mu.Unlock()
			return nil
		}
		if g.wake == nil {
			g.wake = make(chan struct{})
		}
		wake := g.wake
		g.mu.Unlock()
		select {
		case <-wake:
			g.mu.Lock()
		case <-ctx.Done():
			g.mu.Lock()
			if exclusive {
				g.waiting--
				g.broadcast() // shared holders held back by this one may go
			}
			g.mu.Unlock()
			return ctx.Err()
		}
	}
}

func (g *slotGate) unlock(exclusive bool) {
	g.mu.Lock()
	if exclusive {
		g.excl = false
	} else {
		g.shared--
	}
	g.broadcast()
	g.mu.Unlock()
}

// ------------------------------------------------------------ supervisor --

type SupervisorConfig struct {
	Argv           []string // runner prefix + engine binary + arguments
	StartupTimeout time.Duration
	CancelTimeout  time.Duration
	StopTimeout    time.Duration
	BackoffMin     time.Duration
	BackoffMax     time.Duration
	StableAfter    time.Duration // a run this long resets the backoff
	CPUs           []int         // the engine's affinity (its threads inherit it); empty = this process's
	Name           string        // worker name in log lines, e.g. "w1"; empty with one worker
	Slots          int           // > 1: start the engine with --slots (Argv already has it); requests per slot
}

type Supervisor struct {
	cfg      SupervisorConfig
	reaper   *Reaper
	log      *slog.Logger
	mu       sync.Mutex
	cur      *workerProc
	gate     slotGate   // one request at a time (no slots); slots: a request per slot, SCORE and POINT alone
	wmu      sync.Mutex // slots: one frame at a time on the engine's stdin
	ready    atomic.Bool
	restarts atomic.Uint64
	stop     chan struct{}
	stopped  chan struct{}
	stopOnce sync.Once
	onChange atomic.Pointer[func()] // called when readiness changes
	metrics  atomic.Pointer[Metrics]
	busy     atomic.Int32 // requests running in the engine
}

func NewSupervisor(cfg SupervisorConfig, reaper *Reaper, log *slog.Logger) *Supervisor {
	if cfg.Name != "" {
		log = log.With("worker", cfg.Name)
	}
	return &Supervisor{cfg: cfg, reaper: reaper, log: log, stop: make(chan struct{}), stopped: make(chan struct{})}
}

func (s *Supervisor) Ready() bool { return s.ready.Load() }

// OnChange registers f to be called whenever the engine becomes ready or
// stops being ready (for the queue, whose capacity follows the slots the
// running engine reports).
func (s *Supervisor) OnChange(f func()) { s.onChange.Store(&f) }

// UseMetrics makes the supervisor record slot joins, step times and slot
// waits in m.
func (s *Supervisor) UseMetrics(m *Metrics) { s.metrics.Store(m) }

// SlotsBusy is the number of requests running in the engine.
func (s *Supervisor) SlotsBusy() int { return int(s.busy.Load()) }

func (s *Supervisor) setReady(v bool) {
	s.ready.Store(v)
	if f := s.onChange.Load(); f != nil {
		(*f)()
	}
}
func (s *Supervisor) Restarts() uint64 { return s.restarts.Load() }

// Slots is the number of requests the running engine takes at once (its
// READY), 0 while none is running.
func (s *Supervisor) Slots() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cur == nil {
		return 0
	}
	return max(1, int(s.cur.info.Slots))
}

// SlotView is slot i of a Supervisor whose engine has slots: a poolWorker
// that is ready while the engine runs and has at least i + 1 slots.
type SlotView struct {
	s *Supervisor
	i int
}

func (s *Supervisor) View(i int) *SlotView { return &SlotView{s: s, i: i} }

func (v *SlotView) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	return v.s.generate(ctx, v.i, req, onToken)
}
func (v *SlotView) Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error) {
	return v.s.score(ctx, v.i, req)
}
func (v *SlotView) Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error) {
	return v.s.point(ctx, v.i, req)
}
func (v *SlotView) Ready() bool           { return v.s.Ready() && v.i < v.s.Slots() }
func (v *SlotView) OnChange(f func())     { v.s.OnChange(f) }
func (v *SlotView) Owner() any            { return v.s }
func (v *SlotView) UseMetrics(m *Metrics) { v.s.UseMetrics(m) }
func (v *SlotView) Info() ReadyInfo       { return v.s.Info() }
func (v *SlotView) Restarts() uint64 {
	if v.i == 0 {
		return v.s.Restarts()
	}
	return 0
}

func (s *Supervisor) Info() ReadyInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cur == nil {
		return ReadyInfo{}
	}
	return s.cur.info
}

// Run keeps one worker alive until Stop. It returns when the worker is gone.
func (s *Supervisor) Run() {
	defer close(s.stopped)
	backoff := s.cfg.BackoffMin
	first := true
	for {
		if !first {
			s.restarts.Add(1)
			s.log.Warn("restarting engine", "backoff", backoff.String())
			select {
			case <-s.stop:
				return
			case <-time.After(backoff):
			}
		}
		first = false
		t0 := time.Now()
		p, err := s.start()
		if err != nil {
			s.log.Error("engine start failed", "err", err)
			backoff = min(backoff*2, s.cfg.BackoffMax)
			continue
		}
		s.mu.Lock()
		s.cur = p
		s.mu.Unlock()
		s.setReady(true)
		s.log.Info("engine ready", "pid", p.pid, "ctx", p.info.MaxSeq, "threads", p.info.Pool,
			"startup", time.Since(t0).Round(time.Millisecond).String())
		select {
		case <-p.exited:
			s.setReady(false)
			s.logExit(p)
		case <-s.stop:
			s.setReady(false)
			s.shutdownWorker(p)
			return
		}
		if time.Since(t0) >= s.cfg.StableAfter {
			backoff = s.cfg.BackoffMin
		} else {
			backoff = min(backoff*2, s.cfg.BackoffMax)
		}
	}
}

func (s *Supervisor) logExit(p *workerProc) {
	ws := p.status
	switch {
	case ws.Signaled():
		s.log.Error("engine exited", "pid", p.pid, "signal", ws.Signal().String(), "killed_by_us", p.killed.Load())
	default:
		s.log.Error("engine exited", "pid", p.pid, "status", ws.ExitStatus())
	}
}

func (s *Supervisor) start() (*workerProc, error) {
	cmd := exec.Command(s.cfg.Argv[0], s.cfg.Argv[1:]...)
	inR, inW, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	outR, outW, err := os.Pipe()
	if err != nil {
		inR.Close()
		inW.Close()
		return nil, err
	}
	errR, errW, err := os.Pipe()
	if err != nil {
		inR.Close()
		inW.Close()
		outR.Close()
		outW.Close()
		return nil, err
	}
	// *os.File stdio: no copying goroutines, nothing that needs cmd.Wait.
	cmd.Stdin, cmd.Stdout, cmd.Stderr = inR, outW, errW
	var statusCh <-chan syscall.WaitStatus
	err = startPinned(s.cfg.CPUs, func() (e error) {
		statusCh, e = s.reaper.Start(cmd)
		return e
	})
	inR.Close()
	outW.Close()
	errW.Close()
	if err != nil {
		inW.Close()
		outR.Close()
		errR.Close()
		return nil, err
	}
	p := &workerProc{pid: cmd.Process.Pid, proc: cmd.Process, stdin: inW, stdout: outR,
		frames: make(chan frame, 64), exited: make(chan struct{}), log: s.log}
	go func() {
		p.status = <-statusCh
		close(p.exited)
		inW.Close()
		outR.Close()
		_ = p.proc.Release()
	}()
	go func() { // engine stderr -> our log, line by line
		defer errR.Close()
		sc := bufio.NewScanner(errR)
		sc.Buffer(make([]byte, 4096), 64<<10)
		for sc.Scan() {
			if line := sc.Text(); strings.HasPrefix(line, "cpu: ") {
				s.log.Info("engine cpu", "line", line) // the startup line (docs/USAGE.md)
			} else {
				s.log.Warn("engine stderr", "line", line)
			}
		}
	}()
	go p.readLoop()

	timer := time.NewTimer(s.cfg.StartupTimeout)
	defer timer.Stop()
	select {
	case f, ok := <-p.frames:
		if !ok {
			<-p.exited
			return nil, fmt.Errorf("engine exited before READY (%s)", describe(p.status))
		}
		if f.typ != frameReady {
			p.kill()
			return nil, fmt.Errorf("first engine frame is 0x%02x, not READY", f.typ)
		}
		info, err := parseReady(f.payload)
		if err != nil {
			p.kill()
			return nil, err
		}
		p.info = info
		if info.Slots > 1 {
			p.slotCh = make([]chan frame, info.Slots)
			for i := range p.slotCh {
				p.slotCh[i] = make(chan frame, 1024)
			}
			go p.dispatch()
		}
		return p, nil
	case <-timer.C:
		p.kill()
		<-p.exited
		return nil, fmt.Errorf("no READY within %s", s.cfg.StartupTimeout)
	case <-s.stop:
		p.kill()
		<-p.exited
		return nil, errors.New("stopped while the engine was starting")
	}
}

func describe(ws syscall.WaitStatus) string {
	if ws.Signaled() {
		return "signal " + ws.Signal().String()
	}
	return fmt.Sprintf("status %d", ws.ExitStatus())
}

// shutdownWorker: EOF on stdin (the worker exits 0), then SIGTERM, then SIGKILL.
func (s *Supervisor) shutdownWorker(p *workerProc) {
	p.stdin.Close()
	select {
	case <-p.exited:
		return
	case <-time.After(s.cfg.StopTimeout):
	}
	_ = syscall.Kill(p.pid, syscall.SIGTERM)
	select {
	case <-p.exited:
		return
	case <-time.After(2 * time.Second):
	}
	p.kill()
	<-p.exited
}

// Stop ends supervision and the worker; waits until the worker is gone. Call
// after in-flight requests have finished or been cancelled.
func (s *Supervisor) Stop() {
	s.stopOnce.Do(func() { close(s.stop) })
	<-s.stopped
}

// fail takes a misbehaving worker out of service; Run restarts it.
func (s *Supervisor) fail(p *workerProc) {
	s.setReady(false)
	p.kill()
}

func (s *Supervisor) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	return s.generate(ctx, 0, req, onToken)
}

func (s *Supervisor) Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error) {
	return s.score(ctx, 0, req)
}

func (s *Supervisor) Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error) {
	return s.point(ctx, 0, req)
}

func (s *Supervisor) generate(ctx context.Context, slot int, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	data, err := req.Encode()
	if err != nil {
		return nil, err
	}
	return s.run(ctx, slot, false, data, handlers{onToken: onToken, onLogprobs: req.OnLogprobs})
}

func (s *Supervisor) score(ctx context.Context, slot int, req *ScoreRequest) ([]Scored, *Done, error) {
	data, err := req.Encode()
	if err != nil {
		return nil, nil, err
	}
	var out []Scored
	var t0 time.Time
	d, err := s.run(ctx, slot, true, data, handlers{onScored: func(sc Scored) {
		sc.At = time.Since(t0)
		out = append(out, sc)
	}, onSent: func() { t0 = time.Now() }})
	return out, d, err
}

func (s *Supervisor) point(ctx context.Context, slot int, req *PointRequest) ([]Hidden, *Done, error) {
	data, err := req.Encode()
	if err != nil {
		return nil, nil, err
	}
	var out []Hidden
	var t0 time.Time
	d, err := s.run(ctx, slot, true, data, handlers{onHidden: func(h Hidden) {
		h.At = time.Since(t0)
		out = append(out, h)
	}, onSent: func() { t0 = time.Now() }})
	return out, d, err
}

// handlers receive the frames of one request; onSent is called when the
// request frame has been written (after any wait for a slot).
type handlers struct {
	onToken    func(uint32, []byte) error
	onLogprobs func(*TokenLogprob)
	onScored   func(Scored)
	onHidden   func(Hidden)
	onSpecd    func(SpecD)
	onSent     func()
}

// write sends one frame to the engine for a slot. An engine that does not
// take a frame within the cancel timeout (its stdin pipe stays full) is
// treated as hung: the caller fails it, as when a cancel goes unanswered.
func (s *Supervisor) write(p *workerProc, data []byte, slot int) error {
	s.wmu.Lock()
	defer s.wmu.Unlock()
	if s.cfg.CancelTimeout > 0 {
		_ = p.stdin.SetWriteDeadline(time.Now().Add(s.cfg.CancelTimeout))
	}
	_, err := p.stdin.Write(setSlot(data, slot))
	return err
}

// run sends one request frame for a slot and reads the engine's frames up to
// its DONE or ERROR. With slots a request holds its slot. A SCORE or POINT
// (decision) does too when the engine says it runs them in a slot
// (ReadyInfo.ScoresInSlot); otherwise it waits until no slot is busy and
// keeps the others out, because the engine runs it only then.
func (s *Supervisor) run(ctx context.Context, slot int, decision bool, data []byte, h handlers) (*Done, error) {
	onToken, onLogprobs, onScored, onHidden := h.onToken, h.onLogprobs, h.onScored, h.onHidden
	var p *workerProc
	m := s.metrics.Load()
	t0 := time.Now()
	for {
		s.mu.Lock()
		p = s.cur
		s.mu.Unlock()
		exclusive := s.cfg.Slots <= 1 || (decision && (p == nil || !p.info.ScoresInSlot()))
		if err := s.gate.lock(ctx, exclusive); err != nil {
			if m != nil && s.cfg.Slots > 1 {
				m.SlotWait(time.Since(t0).Seconds())
			}
			return nil, err
		}
		s.mu.Lock()
		p = s.cur
		s.mu.Unlock()
		if !exclusive && decision && (p == nil || !p.info.ScoresInSlot()) {
			s.gate.unlock(false) // the engine restarted meanwhile, without the feature
			continue
		}
		defer s.gate.unlock(exclusive)
		if n := s.busy.Add(1); m != nil && s.cfg.Slots > 1 {
			m.SlotWait(time.Since(t0).Seconds())
			if n > 1 {
				m.SlotJoin()
			}
		}
		defer s.busy.Add(-1)
		break
	}
	if err := ctx.Err(); err != nil { // gone while it waited: do not start it
		return nil, err
	}
	var lastTok time.Time
	if p == nil || !s.ready.Load() {
		return nil, errEngineUnavailable
	}
	frames := p.frames
	if p.slotCh != nil {
		if slot >= len(p.slotCh) {
			return nil, errEngineUnavailable
		}
		frames = p.slotCh[slot]
	} else if slot != 0 {
		return nil, errEngineUnavailable
	}
	if err := s.write(p, data, slot); err != nil {
		s.fail(p)
		return nil, errEngineDied
	}
	if h.onSent != nil {
		h.onSent()
	}
	cancelled := false
	var cancelDeadline <-chan time.Time
	ctxDone := ctx.Done()
	cancel := func() {
		if cancelled {
			return
		}
		cancelled = true
		ctxDone = nil
		cancelDeadline = time.After(s.cfg.CancelTimeout)
		if err := s.write(p, cancelFrame(), slot); err != nil {
			s.fail(p)
		}
	}
	for {
		select {
		case f, ok := <-frames:
			if !ok {
				return nil, errEngineDied
			}
			if p.slotCh == nil && f.slot != 0 {
				s.fail(p)
				return nil, fmt.Errorf("engine frame for slot %d without slots", f.slot)
			}
			switch f.typ {
			case frameToken:
				id, b, err := parseToken(f.payload)
				if err != nil {
					s.fail(p)
					return nil, err
				}
				if onToken == nil {
					s.fail(p)
					return nil, errors.New("TOKEN frame in a SCORE request")
				}
				if now := time.Now(); m != nil {
					if !lastTok.IsZero() {
						m.Step(now.Sub(lastTok).Seconds())
					}
					lastTok = now
				}
				if !cancelled {
					if err := onToken(id, b); err != nil {
						cancel()
					}
				}
			case frameLogprobs:
				lp, err := parseLogprobs(f.payload)
				if err != nil {
					s.fail(p)
					return nil, err
				}
				if onLogprobs != nil && !cancelled {
					onLogprobs(lp)
				}
			case frameScored:
				sc, err := parseScored(f.payload)
				if err != nil || onScored == nil {
					s.fail(p)
					return nil, fmt.Errorf("unexpected or malformed SCORED frame (%d bytes)", len(f.payload))
				}
				onScored(sc)
			case frameHidden:
				h, err := parseHidden(f.payload)
				if err != nil || onHidden == nil {
					s.fail(p)
					return nil, fmt.Errorf("unexpected or malformed HIDDEN frame (%d bytes)", len(f.payload))
				}
				onHidden(h)
			case frameSpecd:
				sd, err := parseSpecd(f.payload)
				if err != nil || h.onSpecd == nil {
					s.fail(p)
					return nil, fmt.Errorf("unexpected or malformed SPECD frame (%d bytes)", len(f.payload))
				}
				h.onSpecd(sd)
				return &Done{Stop: sd.Stop}, nil
			case frameDone:
				d, err := parseDone(f.payload)
				if err != nil {
					s.fail(p)
					return nil, err
				}
				return &d, nil
			case frameError:
				e, err := parseError(f.payload)
				if err != nil {
					s.fail(p)
					return nil, err
				}
				return nil, e
			default:
				s.fail(p)
				return nil, fmt.Errorf("unexpected engine frame 0x%02x", f.typ)
			}
		case <-ctxDone:
			cancel()
		case <-cancelDeadline:
			s.fail(p)
			return nil, errCancelTimeout
		}
	}
}
