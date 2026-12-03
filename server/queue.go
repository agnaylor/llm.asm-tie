package main

import (
	"container/list"
	"context"
	"errors"
	"sync"
)

var errQueueFull = errors.New("queue full")

// Queue admits up to slots requests to the engines at a time (one per
// worker or slot) and keeps at most max waiting requests in FIFO order.
// With a capacity function the number admitted follows it: the slots the
// running engines report, which can be fewer than configured.
type Queue struct {
	mu       sync.Mutex
	busy     int
	slots    int
	capacity func() int // nil: slots
	max      int
	waiters  list.List // of *waiter
}

type waiter struct {
	ch      chan struct{}
	granted bool
}

func NewQueue(max int) *Queue { return NewQueueSlots(max, 1) }

// NewQueueSlots: a queue in front of slots workers.
func NewQueueSlots(waiting, slots int) *Queue { return &Queue{max: waiting, slots: max(1, slots)} }

// limit is the number of requests that may run; q.mu held.
func (q *Queue) limit() int {
	if q.capacity != nil {
		return max(1, q.capacity())
	}
	return q.slots
}

// Acquire blocks until the caller owns the engine, the queue is full
// (errQueueFull, immediately) or ctx ends (ctx.Err()). On success the caller
// must call the returned release exactly once.
func (q *Queue) Acquire(ctx context.Context) (func(), error) {
	q.mu.Lock()
	if q.busy < q.limit() && q.waiters.Len() == 0 {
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
	q.busy--
	q.grant()
}

// grant admits waiters, oldest first, while there is room; q.mu held.
func (q *Queue) grant() {
	for q.busy < q.limit() {
		e := q.waiters.Front()
		if e == nil {
			return
		}
		w := q.waiters.Remove(e).(*waiter)
		w.granted = true
		close(w.ch)
		q.busy++
	}
}

// Kick admits waiters after the capacity grew (an engine became ready).
func (q *Queue) Kick() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.grant()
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
