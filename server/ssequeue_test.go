package main

import (
	"errors"
	"testing"
)

func TestSSEQueueOrderAndLimit(t *testing.T) {
	var got []byte
	block := make(chan struct{})
	q := newSSEQueue(func(b []byte) error { <-block; got = append(got, b...); return nil })
	chunk := make([]byte, 1<<20)
	var err error
	for i := 0; i < 64 && err == nil; i++ {
		err = q.push(chunk)
	}
	if !errors.Is(err, errClientTooSlow) {
		t.Fatalf("push past the limit: %v, want errClientTooSlow", err)
	}
	close(block)
	q.close()
	if sseBuffered.Load() != 0 {
		t.Fatalf("buffered bytes left accounted: %d", sseBuffered.Load())
	}

	got = nil
	q = newSSEQueue(func(b []byte) error { got = append(got, b...); return nil })
	for _, s := range []string{"a", "b", "c"} {
		if err := q.push([]byte(s)); err != nil {
			t.Fatal(err)
		}
	}
	if err := q.close(); err != nil || string(got) != "abc" {
		t.Fatalf("got %q, %v", got, err)
	}
}
