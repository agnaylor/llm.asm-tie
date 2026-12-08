package main

// Speculative decoding: a draft model proposes tokens, the target model
// checks them in one pass and keeps those that are its own (the engines'
// SPEC frame, aarch64/DESIGN.md "Speculative decoding"). Greedy requests
// only; the text is byte for byte what the target writes alone, and the
// target's KV cache holds the same tokens. Everything else (sampling,
// logprobs, logit bias, SCORE, POINT) goes to the target as before.

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"sync/atomic"
	"time"
)

const (
	frameSpec  = 0x05
	frameSpecd = 0x88

	specPrompt = 4 // SPEC flags (with flagReset, flagThink)
	specDraft  = 8

	maxDraft = 15 // drafts per verify pass (the engines read at most 16 tokens)
)

// SpecRequest is one SPEC frame.
type SpecRequest struct {
	Segments  []Segment
	MaxTokens uint32
	Keep      uint32
	PMin      float32 // DRAFT: stop at a token the draft gives a probability below this
	Reset     bool
	Think     bool
	Prompt    bool
	Draft     bool
}

// SpecD is the engine's SPECD frame: how a SPEC step ended.
type SpecD struct {
	Stop, N, Accepted, Pos, Pending, NGen uint32
	IDs                                   []uint32 // the draft's tokens (DRAFT)
}

func (r *SpecRequest) Encode() ([]byte, error) {
	if len(r.Segments) == 0 || len(r.Segments) > maxSegments {
		return nil, fmt.Errorf("segment count %d out of range", len(r.Segments))
	}
	n := 32
	for _, s := range r.Segments {
		if n += segmentSize(s); n > maxRequestPayload {
			return nil, errPayloadTooLarge
		}
	}
	var flags uint32
	if r.Reset {
		flags |= flagReset
	}
	if r.Think {
		flags |= flagThink
	}
	if r.Prompt {
		flags |= specPrompt
	}
	if r.Draft {
		flags |= specDraft
	}
	le := binary.LittleEndian
	b := make([]byte, 0, 8+n)
	b = appendFrameHeader(b, frameSpec, n)
	b = le.AppendUint32(b, flags)
	b = le.AppendUint32(b, r.MaxTokens)
	b = le.AppendUint32(b, r.Keep)
	b = le.AppendUint32(b, math.Float32bits(r.PMin))
	b = le.AppendUint64(b, 0)
	b = le.AppendUint32(b, uint32(len(r.Segments)))
	b = le.AppendUint32(b, 0)
	for _, s := range r.Segments {
		b = appendSegment(b, s)
	}
	return b, nil
}

func parseSpecd(p []byte) (SpecD, error) {
	if len(p) < 24 || len(p)%4 != 0 || len(p) > 24+4*16 {
		return SpecD{}, fmt.Errorf("SPECD payload %d bytes", len(p))
	}
	le := binary.LittleEndian
	d := SpecD{Stop: le.Uint32(p[0:]), N: le.Uint32(p[4:]), Accepted: le.Uint32(p[8:]), Pos: le.Uint32(p[12:]),
		Pending: le.Uint32(p[16:]), NGen: le.Uint32(p[20:])}
	for o := 24; o < len(p); o += 4 {
		d.IDs = append(d.IDs, le.Uint32(p[o:]))
	}
	return d, nil
}

// Spec runs one SPEC step; TOKEN frames go to onToken, as for Generate.
func (s *Supervisor) Spec(ctx context.Context, req *SpecRequest, onToken func(uint32, []byte) error) (*SpecD, error) {
	data, err := req.Encode()
	if err != nil {
		return nil, err
	}
	var out *SpecD
	_, err = s.run(ctx, 0, false, data, handlers{onToken: onToken, onSpecd: func(d SpecD) { out = &d }})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// SpecStats counts what speculation did, for /metrics.
type SpecStats struct {
	Requests, Rounds, Drafted, Accepted, Emitted atomic.Uint64
}

// Speculator is an Engine: the target's Supervisor plus a draft model's.
// It holds the target for a whole request, so no other request runs in
// between the steps of one.
type Speculator struct {
	target, draft *Supervisor
	k             int
	pmin          float32
	adapt         *adaptK // nil: always k drafts
	log           *slog.Logger
	sem           chan struct{}
	stats         *SpecStats
	off           atomic.Bool // the target cannot verify drafts (it said so)
}

func NewSpeculator(target, draft *Supervisor, k int, pmin float64, adapt bool, stats *SpecStats, log *slog.Logger) *Speculator {
	sp := &Speculator{target: target, draft: draft, k: min(max(k, 1), maxDraft), pmin: float32(pmin), log: log,
		sem: make(chan struct{}, 1), stats: stats}
	if adapt {
		sp.adapt = &adaptK{}
	}
	return sp
}

// adaptK picks the drafts per round that have cost the least time per
// emitted token, 0 (the target alone) included: a verify pass costs what the
// hardware and the weight type make it cost (on ARM a Q4_K pass of 5 tokens
// costs about 4 single steps, on x86 about 2), and the draft's hit rate
// depends on the text. Each candidate is tried until it has samples, then
// the cheapest is taken, with one of the others (in turn) after 8 rounds so
// that a change is noticed; every time the same count stays the cheapest,
// the next try comes twice as late (up to 128 rounds); a try runs 3 rounds, of which
// only those whose draft read at most two tokens are timed. Used by one
// request at a time (Speculator's semaphore).
type adaptK struct {
	cost  [maxDraft + 1]float64 // EWMA of ns per emitted token
	n     [maxDraft + 1]int
	round int
	every int // rounds between tries of a neighbour
	best  int // the cheapest count when the last try was made
	next  int // tries made, to take the others in turn
	try   int // a neighbour being tried
	left  int // rounds of the try still to run (3 a try: the first catches the draft up)
}

var adaptCands = []int{0, 1, 2, 3, 4, 6, 8, 12, 15}

func (a *adaptK) pick(kmax int) int {
	var cands []int
	for _, c := range adaptCands {
		if c <= kmax {
			cands = append(cands, c)
		}
	}
	if cands[len(cands)-1] != kmax {
		cands = append(cands, kmax)
	}
	for _, c := range cands {
		if a.n[c] < 2 {
			return c
		}
	}
	if a.left > 0 {
		a.left--
		return a.try
	}
	best := 0
	for i, c := range cands {
		if a.cost[c] < a.cost[cands[best]] {
			best = i
		}
	}
	if a.every == 0 || cands[best] != a.best {
		a.every, a.best = 8, cands[best]
	}
	a.round++
	if a.round >= a.every {
		a.round = 0
		a.every = min(2*a.every, 128)
		// the others in turn, not only the neighbours: the cost is not
		// convex in k (on x86 the first draft costs most of a step, the
		// next ones little)
		a.next++
		next := (best + 1 + a.next%(len(cands)-1)) % len(cands)
		a.try, a.left = cands[next], 2
		return a.try
	}
	return cands[best]
}

func (a *adaptK) record(k int, d time.Duration, emitted int) {
	if emitted < 1 {
		return
	}
	c := float64(d.Nanoseconds()) / float64(emitted)
	if a.n[k] == 0 {
		a.cost[k] = c
	} else {
		a.cost[k] = 0.8*a.cost[k] + 0.2*c
	}
	a.n[k]++
}

func (sp *Speculator) lock(ctx context.Context) error {
	select {
	case sp.sem <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
func (sp *Speculator) unlock() { <-sp.sem }

func (sp *Speculator) Ready() bool           { return sp.target.Ready() }
func (sp *Speculator) Info() ReadyInfo       { return sp.target.Info() }
func (sp *Speculator) Restarts() uint64      { return sp.target.Restarts() }
func (sp *Speculator) OnChange(f func())     { sp.target.OnChange(f) }
func (sp *Speculator) UseMetrics(m *Metrics) { sp.target.UseMetrics(m) }
func (sp *Speculator) SlotsBusy() int        { return sp.target.SlotsBusy() }
func (sp *Speculator) Owner() any            { return sp.target }

func (sp *Speculator) Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error) {
	if err := sp.lock(ctx); err != nil {
		return nil, nil, err
	}
	defer sp.unlock()
	return sp.target.Score(ctx, req)
}

func (sp *Speculator) Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error) {
	if err := sp.lock(ctx); err != nil {
		return nil, nil, err
	}
	defer sp.unlock()
	return sp.target.Point(ctx, req)
}

// speculable: greedy, no logprobs, no bias, no grammar, a new conversation (as the
// server sends every request).
func speculable(req *GenRequest) bool {
	return req.Temperature == 0 && !req.Logprobs && len(req.Bias) == 0 && req.Grammar == nil && req.Reset &&
		req.MaxTokens > 0
}

func (sp *Speculator) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	if err := sp.lock(ctx); err != nil {
		return nil, err
	}
	defer sp.unlock()
	if !speculable(req) || sp.off.Load() || !sp.draft.Ready() {
		return sp.target.Generate(ctx, req, onToken)
	}
	return sp.generate(ctx, req, onToken)
}

func (sp *Speculator) generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	info := sp.target.Info()
	var out []uint32
	cbErr := false
	emit := func(id uint32, b []byte) error {
		out = append(out, id)
		if cbErr {
			return errors.New("cancelled")
		}
		if err := onToken(id, b); err != nil {
			cbErr = true
			return err
		}
		return nil
	}
	t0 := time.Now()
	d, err := sp.target.Spec(ctx, &SpecRequest{Segments: req.Segments, MaxTokens: req.MaxTokens, Reset: true,
		Think: req.Think, Prompt: true}, emit)
	if err != nil {
		return nil, err
	}
	tPrompt := time.Now()
	p0 := d.Pos // the prompt's tokens
	done := func(d *SpecD) *Done {
		return &Done{Stop: d.Stop, NPrompt: p0, NGen: d.NGen, PrefillNS: uint64(tPrompt.Sub(t0)),
			DecodeNS: uint64(time.Since(tPrompt)), Pos: d.Pos, MaxSeq: info.MaxSeq}
	}
	sp.stats.Requests.Add(1)
	if d.Stop != 0 {
		return done(d), nil
	}
	// a prompt step's Accepted: the drafts the target can check in one pass
	if d.Accepted == 0 { // none (recurrent layers on this engine, Gemma 4): generate alone from here on
		sp.off.Store(true)
		sp.log.Warn("speculative decoding off: the target model cannot verify drafts (recurrent layers on this engine, or Gemma 4)")
	}
	kmax := min(sp.k, int(d.Accepted))
	if sp.off.Load() {
		kmax = 0
	}
	var dd *SpecD // the draft's last step; nil: the draft has not read this request yet
	draftOK := kmax > 0
	for {
		// k drafts this round: fixed, or the cheapest per token so far (adapt)
		k := kmax
		if sp.adapt != nil && kmax > 0 {
			k = sp.adapt.pick(kmax)
		}
		tRound := time.Now()
		var ids []uint32
		// a round is timed for adapt when it is a steady one: no draft
		// step, or a draft step that read at most the last two tokens (not
		// the prompt, not a catch-up after rounds without drafts)
		steady := k == 0
		if k > 0 && draftOK {
			// the draft goes back to where both agree and reads up to the
			// target's pending token (the whole prompt the first time)
			tpos := int(d.Pos)
			var r *SpecRequest
			if dd == nil {
				segs := append(append([]Segment{}, req.Segments...), Segment{Kind: segTokens,
					Tokens: append([]uint32{}, out[:tpos-int(p0)+1]...)})
				r = &SpecRequest{Segments: segs, MaxTokens: uint32(k), Reset: true, Think: req.Think, Prompt: true,
					Draft: true, PMin: sp.pmin}
			} else {
				keep := min(int(dd.Pos), tpos)
				if keep < int(p0) || tpos-int(p0) >= len(out) {
					sp.log.Error("speculative decoding: positions out of step", "keep", keep, "prompt", p0,
						"pos", tpos, "out", len(out))
					draftOK = false
				} else {
					steady = tpos-keep < 2
					r = &SpecRequest{Segments: []Segment{{Kind: segTokens, Tokens: append([]uint32{},
						out[keep-int(p0):tpos-int(p0)+1]...)}}, MaxTokens: uint32(k), Keep: uint32(keep),
						Draft: true, PMin: sp.pmin}
				}
			}
			if r != nil {
				if dd, err = sp.draft.Spec(ctx, r, nil); err != nil {
					sp.log.Warn("draft model failed; generating without it", "err", err)
					draftOK = false
				} else {
					ids = dd.IDs
				}
			}
		}
		d, err = sp.target.Spec(ctx, &SpecRequest{Segments: []Segment{{Kind: segTokens, Tokens: ids}}}, emit)
		if err != nil {
			return nil, err
		}
		sp.stats.Rounds.Add(1)
		sp.stats.Drafted.Add(uint64(len(ids)))
		sp.stats.Accepted.Add(uint64(d.Accepted))
		sp.stats.Emitted.Add(uint64(d.N))
		if sp.adapt != nil && kmax > 0 && d.Stop == 0 && steady && (k == 0 || draftOK) {
			sp.adapt.record(k, time.Since(tRound), int(d.N))
		}
		if d.Stop != 0 {
			return done(d), nil
		}
		if ctx.Err() != nil {
			return done(&SpecD{Stop: stopCancelled, Pos: d.Pos, NGen: d.NGen}), nil
		}
	}
}
