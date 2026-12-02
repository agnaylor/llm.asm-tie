package main

// Pool: several engine workers behind one Engine. Each request goes to an
// idle worker that is ready; the Queue in front admits at most as many
// requests as there are workers, so a request finds one unless a worker is
// restarting.

import (
	"context"
	"sync"
)

type poolWorker interface {
	Engine
	Restarts() uint64
}

type Pool struct {
	ws   []poolWorker
	mu   sync.Mutex
	busy []bool
}

func NewPool(ws []poolWorker) *Pool {
	return &Pool{ws: ws, busy: make([]bool, len(ws))}
}

// Slots is the number of requests the pool runs at once.
func (p *Pool) Slots() int { return len(p.ws) }

// take marks an idle, ready worker busy and returns its index.
func (p *Pool) take() (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for i, w := range p.ws {
		if !p.busy[i] && w.Ready() {
			p.busy[i] = true
			return i, nil
		}
	}
	return -1, errEngineUnavailable
}

func (p *Pool) give(i int) {
	p.mu.Lock()
	p.busy[i] = false
	p.mu.Unlock()
}

func (p *Pool) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	i, err := p.take()
	if err != nil {
		return nil, err
	}
	defer p.give(i)
	return p.ws[i].Generate(ctx, req, onToken)
}

func (p *Pool) Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error) {
	i, err := p.take()
	if err != nil {
		return nil, nil, err
	}
	defer p.give(i)
	return p.ws[i].Score(ctx, req)
}

func (p *Pool) Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error) {
	i, err := p.take()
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
