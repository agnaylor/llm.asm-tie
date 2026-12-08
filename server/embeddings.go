package main

// POST /v1/embeddings: OpenAI's embeddings route on the engine's POINT
// request. Every input runs as its own group (no shared prefix): its text or
// token ids, then <|endoftext|> (the token Qwen3-Embedding pools), and a
// mark that returns the final-norm hidden vector of that token. The vector is
// L2-normalised here; with dimensions it is cut to its first N values and
// normalised again (Matryoshka).

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"unicode/utf8"
)

const maxEmbedInputs = 2048 // as OpenAI's route

type embeddingsRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	EncodingFormat string          `json:"encoding_format"`
	Dimensions     *int            `json:"dimensions"`
	User           string          `json:"user"`
}

// embedInputs parses input: a string, an array of strings, an array of token
// ids or an array of arrays of token ids. Each input becomes one segment list.
func embedInputs(raw json.RawMessage, vocab uint32) ([][]Segment, *apiError) {
	bad := func(format string, a ...any) *apiError { return badRequest("input", "invalid_value", format, a...) }
	if len(raw) == 0 || string(raw) == "null" {
		return nil, bad("input is required")
	}
	text := func(s string, i int) ([]Segment, *apiError) {
		if s == "" {
			return nil, bad("input[%d] is empty", i)
		}
		if !utf8.ValidString(s) {
			return nil, bad("input[%d] is not UTF-8", i)
		}
		return []Segment{{Kind: segText, Text: []byte(s)}}, nil
	}
	toks := func(t []int64, i int) ([]Segment, *apiError) {
		if len(t) == 0 {
			return nil, bad("input[%d] is empty", i)
		}
		ids := make([]uint32, len(t))
		for j, v := range t {
			if v < 0 || v >= int64(vocab) {
				return nil, bad("input[%d][%d] = %d is not a token id (vocabulary %d)", i, j, v, vocab)
			}
			ids[j] = uint32(v)
		}
		return []Segment{{Kind: segTokens, Tokens: ids}}, nil
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		s, e := text(one, 0)
		if e != nil {
			return nil, e
		}
		return [][]Segment{s}, nil
	}
	if n := arrayLen(raw); n > maxEmbedInputs { // only one input given as token ids can be this long
		var t []int64
		if json.Unmarshal(raw, &t) != nil {
			return nil, bad("input holds %d items; at most %d", n, maxEmbedInputs)
		}
		s, e := toks(t, 0)
		if e != nil {
			return nil, e
		}
		return [][]Segment{s}, nil
	}
	var arr []json.RawMessage
	if json.Unmarshal(raw, &arr) != nil {
		return nil, bad("input must be a string, an array of strings, an array of token ids or an array of arrays of token ids")
	}
	if len(arr) == 0 {
		return nil, bad("input is an empty array")
	}
	if len(arr) > maxEmbedInputs {
		return nil, bad("input holds %d items; at most %d", len(arr), maxEmbedInputs)
	}
	var first int64
	if json.Unmarshal(arr[0], &first) == nil { // one input given as token ids
		var t []int64
		if json.Unmarshal(raw, &t) != nil {
			return nil, bad("input mixes token ids with other values")
		}
		s, e := toks(t, 0)
		if e != nil {
			return nil, e
		}
		return [][]Segment{s}, nil
	}
	out := make([][]Segment, 0, len(arr))
	for i, a := range arr {
		var s string
		var t []int64
		var seg []Segment
		var e *apiError
		switch {
		case json.Unmarshal(a, &s) == nil:
			seg, e = text(s, i)
		case json.Unmarshal(a, &t) == nil:
			seg, e = toks(t, i)
		default:
			e = bad("input[%d] must be a string or an array of token ids", i)
		}
		if e != nil {
			return nil, e
		}
		out = append(out, seg)
	}
	return out, nil
}

// embedFrames packs the inputs into as few POINT requests as fit one engine
// frame each; first[k] is the index of the first input of frame k.
func embedFrames(inputs [][]Segment, eos uint32) ([]*PointRequest, []int, *apiError) {
	var frames []*PointRequest
	var first []int
	cur := &PointRequest{}
	for i, in := range inputs {
		part := append(append([]Segment{}, in...), Segment{Kind: segTokens, Tokens: []uint32{eos}})
		cur.Groups = append(cur.Groups, [][]Segment{part})
		if _, err := cur.Encode(); err != nil {
			if len(cur.Groups) == 1 {
				return nil, nil, badRequest("input", "context_length_exceeded",
					"input[%d] is too long for one engine request (%d bytes)", i, maxRequestPayload)
			}
			cur.Groups = cur.Groups[:len(cur.Groups)-1]
			frames = append(frames, cur)
			cur = &PointRequest{Groups: [][][]Segment{{part}}}
			if _, err := cur.Encode(); err != nil {
				return nil, nil, badRequest("input", "context_length_exceeded",
					"input[%d] is too long for one engine request (%d bytes)", i, maxRequestPayload)
			}
		}
		if len(cur.Groups) == 1 {
			first = append(first, i)
		}
	}
	frames = append(frames, cur)
	return frames, first, nil
}

// embedVector normalises v (first n values) to unit length.
func embedVector(v []float32, n int) []float32 {
	var ss float64
	for _, x := range v[:n] {
		ss += float64(x) * float64(x)
	}
	out := make([]float32, n)
	if ss == 0 {
		return out
	}
	inv := 1 / math.Sqrt(ss)
	for i, x := range v[:n] {
		out[i] = float32(float64(x) * inv)
	}
	return out
}

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	info, _ := r.Context().Value(ctxKey{}).(*logInfo)
	if info == nil {
		info = &logInfo{}
	}
	if s.draining.Load() {
		s.fail(w, r, errShuttingDown)
		return
	}
	var req embeddingsRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	if e := s.checkModel(req.Model); e != nil {
		s.fail(w, r, e)
		return
	}
	switch req.EncodingFormat {
	case "", "float", "base64":
	default:
		s.fail(w, r, badRequest("encoding_format", "invalid_value", "encoding_format must be float or base64"))
		return
	}
	ri := s.eng.Info()
	inputs, e := embedInputs(req.Input, ri.Vocab)
	if e != nil {
		s.fail(w, r, e)
		return
	}
	frames, first, e := embedFrames(inputs, ri.EOS2)
	if e != nil {
		s.fail(w, r, e)
		return
	}
	info.questions = len(inputs)

	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()
	release := s.acquire(ctx, w, r, info)
	if release == nil {
		return
	}
	defer release()

	vecs := make([][]float32, len(inputs))
	var nPrompt uint32
	var err error
	for k, f := range frames {
		var hidden []Hidden
		var done *Done
		hidden, done, err = s.eng.Point(ctx, f)
		if done != nil {
			s.metrics.Decision(done, len(f.Groups))
			nPrompt += done.NPrompt
		}
		if err == nil && done.Stop != stopPointed {
			if err = ctx.Err(); err == nil {
				err = errors.New("cancelled")
			}
		}
		if err == nil && len(hidden) != len(f.Groups) {
			err = fmt.Errorf("engine returned %d vectors for %d inputs", len(hidden), len(f.Groups))
		}
		if err != nil {
			break
		}
		for _, h := range hidden {
			if int(h.Group) >= len(f.Groups) || h.Mark != 0 || len(h.Vec) == 0 {
				err = fmt.Errorf("engine returned a vector for group %d mark %d", h.Group, h.Mark)
				break
			}
			vecs[first[k]+int(h.Group)] = h.Vec
		}
		if err != nil {
			break
		}
	}
	release()
	info.promptTokens = int(nPrompt)
	if err != nil {
		if r.Context().Err() != nil && !errors.Is(ctx.Err(), context.DeadlineExceeded) {
			info.stop = "cancelled"
			if s.draining.Load() {
				s.fail(w, r, errShuttingDown)
				return
			}
			info.errCode = "client_closed"
			s.metrics.Request(499)
			return
		}
		ae := s.engineFailure(ctx, err)
		if ae.param == "messages" {
			ae.param = "input"
		}
		s.fail(w, r, ae)
		return
	}
	dim := len(vecs[0])
	n := dim
	if req.Dimensions != nil {
		if *req.Dimensions < 1 || *req.Dimensions > dim {
			s.fail(w, r, badRequest("dimensions", "invalid_value", "dimensions must be between 1 and %d", dim))
			return
		}
		n = *req.Dimensions
	}

	b := make([]byte, 0, 64+len(vecs)*(n*12+48))
	b = append(b, `{"object":"list","data":[`...)
	for i, v := range vecs {
		u := embedVector(v, n)
		if i > 0 {
			b = append(b, ',')
		}
		b = append(b, `{"object":"embedding","index":`...)
		b = strconv.AppendInt(b, int64(i), 10)
		b = append(b, `,"embedding":`...)
		if req.EncodingFormat == "base64" {
			raw := make([]byte, 4*len(u))
			for j, x := range u {
				binary.LittleEndian.PutUint32(raw[4*j:], math.Float32bits(x))
			}
			b = append(b, '"')
			b = base64.StdEncoding.AppendEncode(b, raw)
			b = append(b, '"')
		} else {
			b = append(b, '[')
			for j, x := range u {
				if j > 0 {
					b = append(b, ',')
				}
				b = strconv.AppendFloat(b, float64(x), 'g', -1, 32)
			}
			b = append(b, ']')
		}
		b = append(b, '}')
	}
	b = append(b, `],"model":`...)
	mb, _ := json.Marshal(s.cfg.ModelName)
	b = append(b, mb...)
	b = append(b, `,"usage":{"prompt_tokens":`...)
	b = strconv.AppendUint(b, uint64(nPrompt), 10)
	b = append(b, `,"total_tokens":`...)
	b = strconv.AppendUint(b, uint64(nPrompt), 10)
	b = append(b, "}}\n"...)
	s.metrics.Request(http.StatusOK)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(b)
}
