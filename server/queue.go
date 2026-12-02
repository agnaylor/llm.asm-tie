package main

import (
	"container/list"
	"context"
	"errors"
	"sync"
)

var errQueueFull = errors.New("queue full")

// Queue admits up to slots requests to the engines at a time (one per
// worker) and keeps at most max waiting requests in FIFO order.
type Queue struct {
	mu      sync.Mutex
	busy    int
	slots   int
	max     int
	waiters list.List // of *waiter
}

type waiter struct {
	ch      chan struct{}
	granted bool
}

func NewQueue(max int) *Queue { return NewQueueSlots(max, 1) }

// NewQueueSlots: a queue in front of slots workers.
func NewQueueSlots(waiting, slots int) *Queue { return &Queue{max: waiting, slots: max(1, slots)} }

// Acquire blocks until the caller owns the engine, the queue is full
// (errQueueFull, immediately) or ctx ends (ctx.Err()). On success the caller
// must call the returned release exactly once.
func (q *Queue) Acquire(ctx context.Context) (func(), error) {
	q.mu.Lock()
	if q.busy < q.slots && q.waiters.Len() == 0 {
		q.busy++
		q.mu.Unlock()
		return q.releaseOnce(), nil
	}
	if q.waiters.Len() >= q.max {
		q.mu.Unlock()
		return nil, errQueueFull
	}
	w := &waiter{ch: make(chan struct{})}
	e := q.waiters.PushBack(w)
	q.mu.Unlock()
	select {
	case <-w.ch:
		return q.releaseOnce(), nil
	case <-ctx.Done():
		q.mu.Lock()
		if w.granted { // handed over just as ctx ended: pass it on
			q.mu.Unlock()
			q.release()
		} else {
			q.waiters.Remove(e)
			q.mu.Unlock()
		}
		return nil, ctx.Err()
	}
}

func (q *Queue) releaseOnce() func() {
	var once sync.Once
	return func() { once.Do(q.release) }
}

func (q *Queue) release() {
	q.mu.Lock()
	defer q.mu.Unlock()
	if e := q.waiters.Front(); e != nil {
		w := q.waiters.Remove(e).(*waiter)
		w.granted = true
		close(w.ch)
		return
	}
	q.busy--
}

// Depth is the number of waiting requests; InFlight the number running.
func (q *Queue) Depth() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.waiters.Len()
}

func (q *Queue) InFlight() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.busy
}
