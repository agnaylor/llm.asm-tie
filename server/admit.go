package main

// Admission before a body is read. A request body is read, checked and
// decoded only while the request holds one of a fixed number of places; the
// place is handed back once the request has been parsed and goes to the
// engine queue (or fails). Without a place the request is answered 503 at
// once, its body unread. Together with the shape limits below this bounds the
// memory that requests not yet admitted can take, whatever the number of
// connections.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
)

type admitKey struct{}

// admit runs next while the request holds a place; busy answers when there
// is none.
func (s *Server) admit(next, busy http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		select {
		case s.pending <- struct{}{}:
		default:
			busy(w, r)
			return
		}
		var once sync.Once
		done := func() { once.Do(func() { <-s.pending }) }
		defer done()
		next(w, r.WithContext(context.WithValue(r.Context(), admitKey{}, done)))
	}
}

// admitted hands the request's place back; called once its body is parsed.
func admitted(r *http.Request) {
	if done, ok := r.Context().Value(admitKey{}).(func()); ok {
		done()
	}
}

func (s *Server) busyAPI(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Connection", "close")
	s.fail(w, r, &apiError{http.StatusServiceUnavailable, "server_error", "server_busy", "", "too many requests being read; retry later"})
}

func (s *Server) busyKev(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Connection", "close")
	s.kevFail(w, r, http.StatusServiceUnavailable, "server_busy", "too many requests being read; retry later")
}

// pendingLimit: places for requests being read and parsed. Default: as many
// as the engines run at once plus the queue.
func pendingLimit(c Config) int {
	if c.MaxPending > 0 {
		return c.MaxPending
	}
	return max(1, c.Workers*c.Slots+c.QueueSize)
}

// ------------------------------------------------------------ body shape --

// jsonLimits bound what a body may make the decoder build: nesting depth,
// objects plus arrays, values (strings, including keys, numbers and
// literals), and elements of one array unless they are all numbers (token
// ids). Decoding costs at most a small multiple of these, so a body of many
// tiny elements is refused before anything is built from it.
type jsonLimits struct {
	depth, containers, values, elements int
}

const maxJSONDepth = 64

// bodyLimits scales with the body size; at the default (1 MiB): 16384
// objects and arrays, 262144 values, 4096 elements in an array of anything
// but numbers. No request the API accepts comes near them (256 messages, 2048
// embedding inputs, 1024 documents, 64 questions of 64 options).
func bodyLimits(maxBody int64) jsonLimits {
	return jsonLimits{depth: maxJSONDepth, containers: int(max(1024, maxBody/64)),
		values: int(max(16384, maxBody/4)), elements: int(max(4096, maxBody/256))}
}

type shapeError struct{ msg string }

func (e *shapeError) Error() string { return e.msg }

// checkShape scans b without building anything. It only counts; syntax is
// left to the decoder that runs after it.
func checkShape(b []byte, lim jsonLimits) error {
	type level struct {
		array   bool
		n       int  // elements so far (arrays)
		numbers bool // every element so far a number
	}
	var stack [maxJSONDepth + 1]level
	depth, containers, values := 0, 0, 0
	// element counts a new value at the current level
	element := func(number bool) error {
		if depth == 0 || !stack[depth].array {
			return nil
		}
		l := &stack[depth]
		l.n++
		l.numbers = l.numbers && number
		if l.n > lim.elements && !l.numbers {
			return &shapeError{fmt.Sprintf("an array holds more than %d elements", lim.elements)}
		}
		return nil
	}
	for i := 0; i < len(b); i++ {
		switch c := b[i]; c {
		case ' ', '\t', '\n', '\r', ',', ':':
			continue
		case '{', '[':
			if err := element(false); err != nil {
				return err
			}
			depth++
			containers++
			if depth > lim.depth || depth > maxJSONDepth {
				return &shapeError{fmt.Sprintf("JSON nested deeper than %d levels", lim.depth)}
			}
			if containers > lim.containers {
				return &shapeError{fmt.Sprintf("more than %d JSON objects and arrays", lim.containers)}
			}
			stack[depth] = level{array: c == '[', numbers: true}
			continue
		case '}', ']':
			if depth > 0 {
				depth--
			}
			continue
		case '"':
			for i++; i < len(b) && b[i] != '"'; i++ {
				if b[i] == '\\' {
					i++
				}
			}
			if err := element(false); err != nil {
				return err
			}
		default: // number or literal: up to the next delimiter
			number := c == '-' || (c >= '0' && c <= '9')
			for i+1 < len(b) && !jsonDelim(b[i+1]) {
				i++
			}
			if err := element(number); err != nil {
				return err
			}
		}
		values++
		if values > lim.values {
			return &shapeError{fmt.Sprintf("more than %d JSON values", lim.values)}
		}
	}
	return nil
}

// arrayLen: the number of elements of the JSON array b, counted without
// decoding it; -1 when b is not an array.
func arrayLen(b []byte) int {
	i := 0
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	if i == len(b) || b[i] != '[' {
		return -1
	}
	depth, n, empty := 0, 0, true
	for ; i < len(b); i++ {
		switch c := b[i]; c {
		case '"':
			for i++; i < len(b) && b[i] != '"'; i++ {
				if b[i] == '\\' {
					i++
				}
			}
			empty = false
		case '{', '[':
			depth++
			if depth > 1 {
				empty = false
			}
		case '}', ']':
			depth--
			if depth == 0 {
				if !empty {
					n++
				}
				return n
			}
		case ',':
			if depth == 1 {
				n++
			}
		case ' ', '\t', '\n', '\r':
		default:
			empty = false
		}
	}
	return n
}

func jsonDelim(c byte) bool {
	switch c {
	case ' ', '\t', '\n', '\r', ',', ':', '{', '}', '[', ']', '"':
		return true
	}
	return false
}

// readBody reads the whole body, at most MaxBodyBytes (an *http.MaxBytesError
// beyond), and checks its shape (a *shapeError).
func (s *Server) readBody(w http.ResponseWriter, r *http.Request) ([]byte, error) {
	limit := s.cfg.MaxBodyBytes
	body := http.MaxBytesReader(w, r.Body, limit)
	n := int64(512)
	if r.ContentLength > 0 && r.ContentLength <= limit {
		n = r.ContentLength + 1 // +1: the read that sees EOF needs no growth
	}
	b := make([]byte, 0, n)
	for {
		if len(b) == cap(b) {
			b = append(b, 0)[:len(b)]
		}
		m, err := body.Read(b[len(b):cap(b)])
		b = b[:len(b)+m]
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
	}
	if err := checkShape(b, bodyLimits(limit)); err != nil {
		return nil, err
	}
	return b, nil
}
