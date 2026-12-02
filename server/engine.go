package main

// Engine supervision: one asm-llm --worker child, restarted with backoff
// when it dies, driven one request at a time.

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
	frames chan frame // closed when stdout ends or a frame is malformed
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
}

type Supervisor struct {
	cfg      SupervisorConfig
	reaper   *Reaper
	log      *slog.Logger
	mu       sync.Mutex
	cur      *workerProc
	gen      sync.Mutex // one Generate at a time
	ready    atomic.Bool
	restarts atomic.Uint64
	stop     chan struct{}
	stopped  chan struct{}
	stopOnce sync.Once
}

func NewSupervisor(cfg SupervisorConfig, reaper *Reaper, log *slog.Logger) *Supervisor {
	if cfg.Name != "" {
		log = log.With("worker", cfg.Name)
	}
	return &Supervisor{cfg: cfg, reaper: reaper, log: log, stop: make(chan struct{}), stopped: make(chan struct{})}
}

func (s *Supervisor) Ready() bool      { return s.ready.Load() }
func (s *Supervisor) Restarts() uint64 { return s.restarts.Load() }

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
		s.ready.Store(true)
		s.log.Info("engine ready", "pid", p.pid, "ctx", p.info.MaxSeq, "threads", p.info.Pool,
			"startup", time.Since(t0).Round(time.Millisecond).String())
		select {
		case <-p.exited:
			s.ready.Store(false)
			s.logExit(p)
		case <-s.stop:
			s.ready.Store(false)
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
			s.log.Warn("engine stderr", "line", sc.Text())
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
	s.ready.Store(false)
	p.kill()
}

func (s *Supervisor) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	data, err := req.Encode()
	if err != nil {
		return nil, err
	}
	return s.run(ctx, data, onToken, req.OnLogprobs, nil, nil)
}

func (s *Supervisor) Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error) {
	data, err := req.Encode()
	if err != nil {
		return nil, nil, err
	}
	var out []Scored
	t0 := time.Now()
	d, err := s.run(ctx, data, nil, nil, func(sc Scored) {
		sc.At = time.Since(t0)
		out = append(out, sc)
	}, nil)
	return out, d, err
}

func (s *Supervisor) Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error) {
	data, err := req.Encode()
	if err != nil {
		return nil, nil, err
	}
	var out []Hidden
	t0 := time.Now()
	d, err := s.run(ctx, data, nil, nil, nil, func(h Hidden) {
		h.At = time.Since(t0)
		out = append(out, h)
	})
	return out, d, err
}

// run sends one request frame and reads the engine's frames up to its DONE
// or ERROR.
func (s *Supervisor) run(ctx context.Context, data []byte, onToken func(uint32, []byte) error,
	onLogprobs func(*TokenLogprob), onScored func(Scored), onHidden func(Hidden)) (*Done, error) {
	s.gen.Lock()
	defer s.gen.Unlock()
	s.mu.Lock()
	p := s.cur
	s.mu.Unlock()
	if p == nil || !s.ready.Load() {
		return nil, errEngineUnavailable
	}
	if _, err := p.stdin.Write(data); err != nil {
		s.fail(p)
		return nil, errEngineDied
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
		if _, err := p.stdin.Write(cancelFrame()); err != nil {
			s.fail(p)
		}
	}
	for {
		select {
		case f, ok := <-p.frames:
			if !ok {
				return nil, errEngineDied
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
