package main

// Pool: several engine workers (or slots of one, SlotView) behind one
// Engine. Each request goes to an idle worker that is ready, on the engine
// with the fewest busy slots; the Queue in front admits at most as many
// requests as there are ready workers, so a request finds one unless a
// worker went down just then: then it waits for one to be given back.

import (
	"context"
	"sync"
	"time"
)

type poolWorker interface {
	Engine
	Restarts() uint64
}

type Pool struct {
	ws    []poolWorker
	owner []any // the engine each worker runs on (slots of one engine share it)
	mu    sync.Mutex
	busy  []bool
	wake  chan struct{} // closed (and replaced) when a worker is given back
}

func NewPool(ws []poolWorker) *Pool {
	p := &Pool{ws: ws, owner: make([]any, len(ws)), busy: make([]bool, len(ws)), wake: make(chan struct{})}
	for i, w := range ws {
		p.owner[i] = w
		if o, ok := w.(interface{ Owner() any }); ok {
			p.owner[i] = o.Owner()
		}
	}
	return p
}

// Slots is the number of requests the pool runs at once when every worker
// is up with all its slots.
func (p *Pool) Slots() int { return len(p.ws) }

// Capacity is the number of requests the pool can run now: the workers (or
// slots) that are ready. An engine that reports fewer slots than configured
// counts only those. With none ready it is Slots, so that requests are
// admitted and fail at once instead of waiting for an engine to come back.
func (p *Pool) Capacity() int {
	if n := p.Up(); n > 0 {
		return n
	}
	return len(p.ws)
}

// SlotsBusy is the number of requests running in the engines: what each
// engine reports, or for workers that report nothing, the ones taken.
func (p *Pool) SlotsBusy() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	seen := map[any]bool{}
	for i, o := range p.owner {
		if b, ok := o.(interface{ SlotsBusy() int }); ok {
			if !seen[o] {
				seen[o] = true
				n += b.SlotsBusy()
			}
		} else if p.busy[i] {
			n++
		}
	}
	return n
}

// UseMetrics passes m to the workers that record slot metrics.
func (p *Pool) UseMetrics(m *Metrics) {
	for _, w := range p.ws {
		if u, ok := w.(interface{ UseMetrics(*Metrics) }); ok {
			u.UseMetrics(m)
		}
	}
}

// OnChange registers f to be called whenever a worker's readiness changes.
func (p *Pool) OnChange(f func()) {
	for _, w := range p.ws {
		if n, ok := w.(interface{ OnChange(func()) }); ok {
			n.OnChange(f)
		}
	}
}

// take marks an idle, ready worker busy and returns its index: one on the
// engine with the fewest busy slots, so that requests spread over the
// engines before they share one. While every ready worker is busy it waits
// (until ctx ends); with none ready it fails.
func (p *Pool) take(ctx context.Context) (int, error) {
	load := map[any]int{}
	for {
		p.mu.Lock()
		clear(load)
		for i, b := range p.busy {
			if b {
				load[p.owner[i]]++
			}
		}
		up, best := false, -1
		for i, w := range p.ws {
			if w.Ready() {
				up = true
				if !p.busy[i] && (best < 0 || load[p.owner[i]] < load[p.owner[best]]) {
					best = i
				}
			}
		}
		if best >= 0 {
			p.busy[best] = true
			p.mu.Unlock()
			return best, nil
		}
		wake := p.wake
		p.mu.Unlock()
		if !up {
			return -1, errEngineUnavailable
		}
		select {
		case <-wake:
		case <-ctx.Done():
			return -1, ctx.Err()
		case <-time.After(100 * time.Millisecond): // readiness can change without a give
		}
	}
}

func (p *Pool) give(i int) {
	p.mu.Lock()
	p.busy[i] = false
	close(p.wake)
	p.wake = make(chan struct{})
	p.mu.Unlock()
}

func (p *Pool) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	i, err := p.take(ctx)
	if err != nil {
		return nil, err
	}
	defer p.give(i)
	return p.ws[i].Generate(ctx, req, onToken)
}

func (p *Pool) Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error) {
	i, err := p.take(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer p.give(i)
	return p.ws[i].Score(ctx, req)
}

func (p *Pool) Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error) {
	i, err := p.take(ctx)
	if err != nil {
		return nil, nil, err
	}
	defer p.give(i)
	return p.ws[i].Point(ctx, req)
}

// Ready: at least one worker can take a request.
func (p *Pool) Ready() bool { return p.Up() > 0 }

// Up is the number of workers that are running and have loaded the model.
func (p *Pool) Up() int {
	n := 0
	for _, w := range p.ws {
		if w.Ready() {
			n++
		}
	}
	return n
}

// Info of a ready worker (all load the same model with the same settings).
func (p *Pool) Info() ReadyInfo {
	for _, w := range p.ws {
		if w.Ready() {
			return w.Info()
		}
	}
	return p.ws[0].Info()
}

func (p *Pool) Restarts() uint64 {
	var n uint64
	for _, w := range p.ws {
		n += w.Restarts()
	}
	return n
}
