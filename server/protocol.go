package main

// Client side of the asm-llm --worker protocol (aarch64/DESIGN.md, "Worker
// mode"). All integers are little-endian; every frame is an 8-byte header
// {u32 payload length, u8 version, u8 type, u16 reserved} plus payload.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"time"
)

const (
	protoVersion = 1

	frameGenerate = 0x01
	frameCancel   = 0x02
	frameScore    = 0x03
	framePoint    = 0x04
	frameReady    = 0x81
	frameToken    = 0x82
	frameDone     = 0x83
	frameError    = 0x84
	frameScored   = 0x85
	frameLogprobs = 0x86
	frameHidden   = 0x87

	flagReset    = 1
	flagThink    = 2
	flagSeed     = 4
	flagLogprobs = 8
	flagBias     = 16
	flagGrammar  = 32 // a grammar block follows: structured output

	segTokens = 1
	segText   = 2
	segChat   = 3
	segGroup  = 4 // SCORE: a group starts
	segCand   = 5 // SCORE: a candidate starts
	segMark   = 6 // POINT: report the hidden vector of the token before it

	// Engine limits of the scoring and log-probability requests.
	maxTopLogprobs = 20
	maxBias        = 1024
	maxMarks       = 1024 // groups + candidates of one SCORE; groups + marks of one POINT

	// Engine limits for frames it accepts (DESIGN.md).
	maxRequestPayload = 1 << 20
	maxSegments       = 4096
	// Bound for frames the engine sends (a TOKEN carries one token's bytes).
	maxResponsePayload = 1 << 20

	stopEOS       = 1
	stopMaxTokens = 2
	stopCtxFull   = 3
	stopCancelled = 4
	stopError     = 5
	stopScored    = 6
	stopPointed   = 7

	doneCtxReset    = 1
	doneKVDiscarded = 2

	// READY feature bits (the u32 after the slot count).
	readyScoreInSlot = 1 // SCORE and POINT run in their own slot beside the others

	errFrame     = 1
	errVersion   = 2
	errTooLarge  = 3
	errType      = 4
	errField     = 5
	errSegment   = 6
	errToken     = 7
	errPromptLen = 8
	errEmpty     = 9
	errProtocol  = 10
	errTruncated = 11
	errNoMem     = 12
	errSchema    = 14 // the grammar block's schema is refused; Msg says why

	// Grammar kinds of a GENERATE's grammar block, and the longest schema.
	grammarJSONObject = 1
	grammarJSONSchema = 2
	maxSchemaBytes    = 16384
)

// Segment is one piece of a prompt: token ids, raw text (BPE without
// template) or a user turn wrapped by the engine's built-in chat template.
type Segment struct {
	Kind   uint32
	Tokens []uint32
	Text   []byte
}

// TokenBias adds Bias to the logit of token ID before every pick.
type TokenBias struct {
	ID   uint32
	Bias float32
}

// TopLogprob is one of the most likely tokens at a position.
type TopLogprob struct {
	ID      uint32
	LogProb float64
	Bytes   []byte
}

// TokenLogprob is a LOGPROBS frame: the log-probability of the token that
// follows it and the TopN most likely tokens, most likely first.
type TokenLogprob struct {
	LogProb float64
	Top     []TopLogprob
}

// GenRequest is one GENERATE frame.
type GenRequest struct {
	Segments    []Segment
	MaxTokens   uint32
	Temperature float32
	TopP        float32
	Seed        uint64
	UseSeed     bool
	Reset       bool
	Think       bool
	// Logprobs asks for a LOGPROBS frame before every TOKEN, with TopN
	// (0..20) alternatives; OnLogprobs receives it before the token's
	// onToken call.
	Logprobs   bool
	TopN       uint32
	OnLogprobs func(*TokenLogprob)
	Bias       []TokenBias
	// Grammar constrains the reply (response_format): the engine allows
	// only tokens that continue a value of the schema, and the end of text
	// only once the value is complete.
	Grammar *Grammar
}

// Grammar is a GENERATE's grammar block: any JSON object, or a JSON Schema
// (its text, compiled by the engine).
type Grammar struct {
	Kind   uint32
	Schema []byte
}

// ScoreGroup is one question of a SCORE frame: its own prompt segments after
// the shared prefix, and the candidate continuations to score.
type ScoreGroup struct {
	Own   []Segment
	Cands [][]Segment
}

// ScoreRequest is one SCORE frame: no generation; per candidate the sum of
// the log-probabilities of its tokens after prefix + the group's segments.
type ScoreRequest struct {
	Prefix []Segment
	Groups []ScoreGroup
	Think  bool // for CHAT segments
}

// Scored is one SCORED frame. At: when it arrived, counted from the moment
// the request was written to the engine (0 if not measured).
type Scored struct {
	Group, Cand, NTokens, First uint32
	LogProb                     float64
	At                          time.Duration
}

// PointRequest is one POINT frame: no generation and no LM head. The prefix
// runs once; every group continues from its end. A group is a list of
// parts; after the last token of each part the engine sends the final-norm
// hidden vector of that token.
type PointRequest struct {
	Prefix []Segment
	Groups [][][]Segment
}

// Hidden is one HIDDEN frame: the vector at the end of part Mark of group
// Group, the token's position in its row, and when the frame arrived.
type Hidden struct {
	Group, Mark, Pos uint32
	Vec              []float32
	At               time.Duration
}

// ReadyInfo is the engine's READY frame. Tmpl is set when the engine loaded an
// .asmbin v3 model (Qwen3.5), whose READY frame carries its template ids;
// Arch when it loaded a Llama 3.x or Qwen2 GGUF file, whose READY frame
// carries its template's kind and special-token ids.
type ReadyInfo struct {
	Version, Vocab, MaxSeq, MaxPrompt, MaxGen, EOS1, EOS2, Threads, Pool uint32
	Tmpl                                                                 *TemplateIDs
	Arch                                                                 *ArchTemplate
	Slots                                                                uint32 // requests at once (--slots); 1 without
	Features                                                             uint32 // readyScoreInSlot; 0 when READY has no feature word
}

// ScoresInSlot: the engine runs SCORE and POINT in a slot while the other
// slots generate, instead of only when every slot is free.
func (ri ReadyInfo) ScoresInSlot() bool { return ri.Slots > 1 && ri.Features&readyScoreInSlot != 0 }

// Done is the engine's DONE frame.
type Done struct {
	Stop, Flags, NPrompt, NGen uint32
	PrefillNS, DecodeNS        uint64
	Pos, MaxSeq                uint32
}

// EngineError is an ERROR frame.
type EngineError struct {
	Code uint32
	Msg  string
}

func (e *EngineError) Error() string { return fmt.Sprintf("engine error %d: %s", e.Code, e.Msg) }

// BadRequest reports whether the error rejects the request content (as
// opposed to a protocol or framing failure).
func (e *EngineError) BadRequest() bool {
	switch e.Code {
	case errField, errSegment, errToken, errPromptLen, errEmpty:
		return true
	}
	return false
}

var errPayloadTooLarge = errors.New("request does not fit in one worker frame")

func appendFrameHeader(b []byte, typ byte, n int) []byte {
	b = binary.LittleEndian.AppendUint32(b, uint32(n))
	return append(b, protoVersion, typ, 0, 0)
}

// Encode returns the complete GENERATE frame.
func (r *GenRequest) Encode() ([]byte, error) {
	if len(r.Segments) == 0 || len(r.Segments) > maxSegments {
		return nil, fmt.Errorf("segment count %d out of range", len(r.Segments))
	}
	if r.TopN > maxTopLogprobs || (r.TopN != 0 && !r.Logprobs) || len(r.Bias) > maxBias {
		return nil, fmt.Errorf("top_n %d / %d bias entries out of range", r.TopN, len(r.Bias))
	}
	n := 32
	if len(r.Bias) > 0 {
		n += 4 + 8*len(r.Bias)
	}
	if r.Grammar != nil {
		n += 8 + len(r.Grammar.Schema)
	}
	for _, s := range r.Segments {
		n += 8
		if s.Kind == segTokens {
			n += 4 * len(s.Tokens)
		} else {
			n += len(s.Text)
		}
		if n > maxRequestPayload {
			return nil, errPayloadTooLarge
		}
	}
	var flags uint32
	if r.Logprobs {
		flags |= flagLogprobs
	}
	if len(r.Bias) > 0 {
		flags |= flagBias
	}
	if r.Reset {
		flags |= flagReset
	}
	if r.Think {
		flags |= flagThink
	}
	if r.UseSeed {
		flags |= flagSeed
	}
	if r.Grammar != nil {
		flags |= flagGrammar
	}
	b := make([]byte, 0, 8+n)
	b = appendFrameHeader(b, frameGenerate, n)
	b = binary.LittleEndian.AppendUint32(b, flags)
	b = binary.LittleEndian.AppendUint32(b, r.MaxTokens)
	b = binary.LittleEndian.AppendUint32(b, math.Float32bits(r.Temperature))
	b = binary.LittleEndian.AppendUint32(b, math.Float32bits(r.TopP))
	b = binary.LittleEndian.AppendUint64(b, r.Seed)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(r.Segments)))
	b = binary.LittleEndian.AppendUint32(b, r.TopN)
	for _, s := range r.Segments {
		b = appendSegment(b, s)
	}
	if len(r.Bias) > 0 {
		b = binary.LittleEndian.AppendUint32(b, uint32(len(r.Bias)))
		for _, e := range r.Bias {
			b = binary.LittleEndian.AppendUint32(b, e.ID)
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(e.Bias))
		}
	}
	if r.Grammar != nil {
		b = binary.LittleEndian.AppendUint32(b, r.Grammar.Kind)
		b = binary.LittleEndian.AppendUint32(b, uint32(len(r.Grammar.Schema)))
		b = append(b, r.Grammar.Schema...)
	}
	return b, nil
}

func appendSegment(b []byte, s Segment) []byte {
	b = binary.LittleEndian.AppendUint32(b, s.Kind)
	if s.Kind == segTokens {
		b = binary.LittleEndian.AppendUint32(b, uint32(len(s.Tokens)))
		for _, t := range s.Tokens {
			b = binary.LittleEndian.AppendUint32(b, t)
		}
		return b
	}
	b = binary.LittleEndian.AppendUint32(b, uint32(len(s.Text)))
	return append(b, s.Text...)
}

func segmentSize(s Segment) int {
	if s.Kind == segTokens {
		return 8 + 4*len(s.Tokens)
	}
	return 8 + len(s.Text)
}

// Encode returns the complete SCORE frame: {u32 flags, u32 n_segments, u64
// 0}, the prefix segments, then per group a GROUP marker, its segments, and
// per candidate a CAND marker and its segments.
func (r *ScoreRequest) Encode() ([]byte, error) {
	var segs []Segment
	marks := 0
	segs = append(segs, r.Prefix...)
	for _, g := range r.Groups {
		segs = append(segs, Segment{Kind: segGroup})
		segs = append(segs, g.Own...)
		marks += 1 + len(g.Cands)
		for _, c := range g.Cands {
			segs = append(segs, Segment{Kind: segCand})
			segs = append(segs, c...)
		}
	}
	if len(r.Groups) == 0 || marks > maxMarks || len(segs) > maxSegments {
		return nil, fmt.Errorf("%d groups, %d markers, %d segments out of range", len(r.Groups), marks, len(segs))
	}
	n := 16
	for _, s := range segs {
		if n += segmentSize(s); n > maxRequestPayload {
			return nil, errPayloadTooLarge
		}
	}
	var flags uint32
	if r.Think {
		flags |= flagThink
	}
	b := make([]byte, 0, 8+n)
	b = appendFrameHeader(b, frameScore, n)
	b = binary.LittleEndian.AppendUint32(b, flags)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(segs)))
	b = binary.LittleEndian.AppendUint64(b, 0)
	for _, s := range segs {
		b = appendSegment(b, s)
	}
	return b, nil
}

// Encode returns the complete POINT frame: {u32 flags, u32 n_segments,
// u64 0}, the prefix segments, then per group a GROUP marker and per part its
// segments and a MARK marker.
func (r *PointRequest) Encode() ([]byte, error) {
	var segs []Segment
	marks := 0
	segs = append(segs, r.Prefix...)
	for _, g := range r.Groups {
		segs = append(segs, Segment{Kind: segGroup})
		marks += 1 + len(g)
		for _, part := range g {
			segs = append(segs, part...)
			segs = append(segs, Segment{Kind: segMark})
		}
	}
	if len(r.Groups) == 0 || marks > maxMarks || len(segs) > maxSegments {
		return nil, fmt.Errorf("%d groups, %d markers, %d segments out of range", len(r.Groups), marks, len(segs))
	}
	n := 16
	for _, s := range segs {
		if n += segmentSize(s); n > maxRequestPayload {
			return nil, errPayloadTooLarge
		}
	}
	b := make([]byte, 0, 8+n)
	b = appendFrameHeader(b, framePoint, n)
	b = binary.LittleEndian.AppendUint32(b, 0)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(segs)))
	b = binary.LittleEndian.AppendUint64(b, 0)
	for _, s := range segs {
		b = appendSegment(b, s)
	}
	return b, nil
}

func parseHidden(p []byte) (Hidden, error) {
	le := binary.LittleEndian
	if len(p) < 16 || uint64(len(p)) != 16+4*uint64(le.Uint32(p[8:])) {
		return Hidden{}, fmt.Errorf("malformed HIDDEN frame (%d bytes)", len(p))
	}
	h := Hidden{Group: le.Uint32(p[0:]), Mark: le.Uint32(p[4:]), Pos: le.Uint32(p[12:]),
		Vec: make([]float32, le.Uint32(p[8:]))}
	for i := range h.Vec {
		h.Vec[i] = math.Float32frombits(le.Uint32(p[16+4*i:]))
	}
	return h, nil
}

func cancelFrame() []byte { return appendFrameHeader(nil, frameCancel, 0) }

// setSlot puts the worker slot into a frame's header (its reserved field).
func setSlot(b []byte, slot int) []byte {
	binary.LittleEndian.PutUint16(b[6:8], uint16(slot))
	return b
}

type frame struct {
	typ     byte
	slot    uint16 // the worker slot (header's reserved field)
	payload []byte
}

// readFrame reads and validates one engine -> front end frame.
func readFrame(r io.Reader) (frame, error) {
	var h [8]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return frame{}, err
	}
	n := binary.LittleEndian.Uint32(h[0:4])
	if h[4] != protoVersion {
		return frame{}, fmt.Errorf("bad frame header % x", h)
	}
	if n > maxResponsePayload {
		return frame{}, fmt.Errorf("frame of %d bytes exceeds limit", n)
	}
	p := make([]byte, n)
	if _, err := io.ReadFull(r, p); err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return frame{}, err
	}
	return frame{typ: h[5], slot: binary.LittleEndian.Uint16(h[6:8]), payload: p}, nil
}

// parseReady reads the 36-byte READY payload, the 76-byte one of a v3
// model: 10 more u32 (ids of <|im_start|>, <|im_end|>, <think>, </think>,
// "user", "assistant", "\n", "\n\n"; the sampling limit; 1 if thinking
// appends "<think>\n" to the prompt, 2 if the template opens no think block
// at all: Qwen3-Next), or the 64-byte one of a Llama 3.x /
// Qwen2 GGUF file: 7 more u32 (its chat template's kind, then its special
// tokens' ids, ArchTemplate). An engine started with --slots adds one u32
// at the end (40, 80 or 68 bytes): its slots. An engine with features adds
// one more u32 after that (44, 84 or 72 bytes): bit 0 readyScoreInSlot,
// other bits ignored.
func parseReady(p []byte) (ReadyInfo, error) {
	slots, features := uint32(1), uint32(0)
	if len(p) == 44 || len(p) == 84 || len(p) == 72 {
		features = binary.LittleEndian.Uint32(p[len(p)-4:])
		p = p[:len(p)-4]
	}
	if len(p) == 40 || len(p) == 80 || len(p) == 68 {
		slots = binary.LittleEndian.Uint32(p[len(p)-4:])
		p = p[:len(p)-4]
		if slots < 1 || slots > 64 {
			return ReadyInfo{}, fmt.Errorf("READY with %d slots", slots)
		}
	}
	if len(p) != 36 && len(p) != 76 && len(p) != 64 {
		return ReadyInfo{}, fmt.Errorf("READY payload %d bytes", len(p))
	}
	u := func(i int) uint32 { return binary.LittleEndian.Uint32(p[4*i:]) }
	ri := ReadyInfo{Version: u(0), Vocab: u(1), MaxSeq: u(2), MaxPrompt: u(3), MaxGen: u(4), EOS1: u(5), EOS2: u(6),
		Threads: u(7), Pool: u(8), Slots: slots, Features: features}
	if len(p) == 76 {
		ri.Tmpl = &TemplateIDs{ImStart: u(9), ImEnd: u(10), ThinkStart: u(11), ThinkEnd: u(12), User: u(13),
			Assistant: u(14), NL: u(15), NL2: u(16), Limit: u(17), ThinkNL: u(18) == 1, NoThink: u(18) == 2}
	}
	if len(p) == 64 {
		ri.Arch = &ArchTemplate{Kind: u(9)}
		for i := range ri.Arch.IDs {
			ri.Arch.IDs[i] = u(10 + i)
		}
		if err := ri.Arch.check(ri.Vocab); err != nil {
			return ri, err
		}
	}
	if ri.Version != protoVersion {
		return ri, fmt.Errorf("engine speaks protocol %d, want %d", ri.Version, protoVersion)
	}
	return ri, nil
}

func parseToken(p []byte) (uint32, []byte, error) {
	if len(p) < 8 || uint64(len(p)) != 8+uint64(binary.LittleEndian.Uint32(p[4:8])) {
		return 0, nil, fmt.Errorf("malformed TOKEN frame (%d bytes)", len(p))
	}
	return binary.LittleEndian.Uint32(p[0:4]), p[8:], nil
}

func parseScored(p []byte) (Scored, error) {
	if len(p) != 24 {
		return Scored{}, fmt.Errorf("SCORED payload %d bytes", len(p))
	}
	le := binary.LittleEndian
	return Scored{Group: le.Uint32(p[0:]), Cand: le.Uint32(p[4:]), NTokens: le.Uint32(p[8:]), First: le.Uint32(p[12:]),
		LogProb: math.Float64frombits(le.Uint64(p[16:]))}, nil
}

// parseLogprobs reads {f64 logprob, u32 n, u32 0, n x {u32 id, u32 nbytes,
// f64 logprob, bytes}}.
func parseLogprobs(p []byte) (*TokenLogprob, error) {
	le := binary.LittleEndian
	if len(p) < 16 || le.Uint32(p[8:]) > maxTopLogprobs {
		return nil, fmt.Errorf("malformed LOGPROBS frame (%d bytes)", len(p))
	}
	t := &TokenLogprob{LogProb: math.Float64frombits(le.Uint64(p[0:]))}
	n, o := int(le.Uint32(p[8:])), 16
	for i := 0; i < n; i++ {
		if len(p)-o < 16 || uint64(len(p)-o-16) < uint64(le.Uint32(p[o+4:])) {
			return nil, fmt.Errorf("malformed LOGPROBS frame (%d bytes)", len(p))
		}
		nb := int(le.Uint32(p[o+4:]))
		t.Top = append(t.Top, TopLogprob{ID: le.Uint32(p[o:]), LogProb: math.Float64frombits(le.Uint64(p[o+8:])),
			Bytes: p[o+16 : o+16+nb]})
		o += 16 + nb
	}
	if o != len(p) {
		return nil, fmt.Errorf("malformed LOGPROBS frame (%d bytes)", len(p))
	}
	return t, nil
}

func parseDone(p []byte) (Done, error) {
	if len(p) != 40 {
		return Done{}, fmt.Errorf("DONE payload %d bytes", len(p))
	}
	le := binary.LittleEndian
	return Done{
		Stop: le.Uint32(p[0:]), Flags: le.Uint32(p[4:]), NPrompt: le.Uint32(p[8:]), NGen: le.Uint32(p[12:]),
		PrefillNS: le.Uint64(p[16:]), DecodeNS: le.Uint64(p[24:]), Pos: le.Uint32(p[32:]), MaxSeq: le.Uint32(p[36:]),
	}, nil
}

func parseError(p []byte) (*EngineError, error) {
	if len(p) < 8 || uint64(len(p)) != 8+uint64(binary.LittleEndian.Uint32(p[4:8])) {
		return nil, fmt.Errorf("malformed ERROR frame (%d bytes)", len(p))
	}
	return &EngineError{Code: binary.LittleEndian.Uint32(p[0:4]), Msg: string(p[8:])}, nil
}
