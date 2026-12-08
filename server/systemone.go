package main

// POST /v1/systemone: typed questions about a state, answered by a Kev
// decision model (github.com/jaredpalmer/kev, Apache-2.0, Copyright 2026
// Jared Palmer): a Qwen3.5 base with Kev's LoRA merged into the weights
// (scripts/export_weights.py --kev) and Kev's pointer head, which the server
// reads from the model's .kev file (scripts/kev/KEVHEAD.md).
//
// The request and response have the shape of Kev's own server (kev/api.py,
// kev/serve.py at commit 556167b), so its client examples work. Nothing is
// generated. The engine runs a POINT request and returns final-norm hidden
// vectors; the head arithmetic is done here:
//
//   prefix   <state> state text                             once
//   group    <q> instruction (<opt> option </opt>)* <decide>   per question
//
//   logit_j = (K h[</opt> of option j] + bk) . (Q h[<decide>] + bq) * scale
//   p       = softmax(logit / temperature)
//
// The five delimiters are existing Qwen special tokens (the head file has
// their ids); every piece of caller text is its own TEXT segment, tokenized
// on its own, after `<|name|>` is rewritten to `<¦name¦>` so a caller
// cannot write a delimiter.

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	kevMaxOptions   = 255
	kevHeadMagic    = "KEVHEAD1"
	kevHeadHdrBytes = 256
)

// KevHead is the pointer head of a Kev checkpoint.
type KevHead struct {
	Dim, HeadDim         int
	State, Q, Opt, Close uint32 // delimiter token ids: <state> <q> <opt> </opt>
	Decide               uint32
	Temperature, Scale   float64
	Base, BaseRevision   string
	AdapterSHA, HeadSHA  string
	ModelSize            uint64
	qw, kw               []float32 // [HeadDim][Dim], row-major
	qb, kb               []float32
}

// loadKevHead reads a head file and checks it against the model file it was
// written for (size and dim of the .asmbin header).
func loadKevHead(path, modelPath string) (*KevHead, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	le := binary.LittleEndian
	if len(b) < kevHeadHdrBytes || string(b[:8]) != kevHeadMagic || le.Uint32(b[8:]) != 1 {
		return nil, fmt.Errorf("%s: not a Kev head file (version 1)", path)
	}
	h := &KevHead{Dim: int(le.Uint32(b[12:])), HeadDim: int(le.Uint32(b[16:])),
		State: le.Uint32(b[24:]), Q: le.Uint32(b[28:]), Opt: le.Uint32(b[32:]), Close: le.Uint32(b[36:]),
		Decide:      le.Uint32(b[40:]),
		Temperature: math.Float64frombits(le.Uint64(b[48:])), Scale: math.Float64frombits(le.Uint64(b[56:])),
		Base: cstr(b[64:128]), BaseRevision: cstr(b[128:176]),
		AdapterSHA: hex.EncodeToString(b[176:208]), HeadSHA: hex.EncodeToString(b[208:240]),
		ModelSize: le.Uint64(b[240:])}
	if h.Dim <= 0 || h.Dim > 16384 || h.HeadDim <= 0 || h.HeadDim > 4096 {
		return nil, fmt.Errorf("%s: dimensions %d x %d out of range", path, h.HeadDim, h.Dim)
	}
	if !(h.Temperature > 0 && h.Temperature < 1e6) || !(h.Scale > 0 && h.Scale <= 1) {
		return nil, fmt.Errorf("%s: temperature %g or scale %g out of range", path, h.Temperature, h.Scale)
	}
	n := h.HeadDim * h.Dim
	if len(b) != kevHeadHdrBytes+8*n+8*h.HeadDim {
		return nil, fmt.Errorf("%s: %d bytes, expected %d", path, len(b), kevHeadHdrBytes+8*n+8*h.HeadDim)
	}
	f32 := func(off, cnt int) ([]float32, error) {
		out := make([]float32, cnt)
		for i := range out {
			out[i] = math.Float32frombits(le.Uint32(b[off+4*i:]))
			if v := float64(out[i]); math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, fmt.Errorf("%s: a head weight is not finite", path)
			}
		}
		return out, nil
	}
	o := kevHeadHdrBytes
	if h.qw, err = f32(o, n); err != nil {
		return nil, err
	}
	if h.qb, err = f32(o+4*n, h.HeadDim); err != nil {
		return nil, err
	}
	if h.kw, err = f32(o+4*n+4*h.HeadDim, n); err != nil {
		return nil, err
	}
	if h.kb, err = f32(o+8*n+4*h.HeadDim, h.HeadDim); err != nil {
		return nil, err
	}
	if modelPath != "" {
		f, err := os.Open(modelPath)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		var mh [112]byte
		st, err := f.Stat()
		if err != nil {
			return nil, err
		}
		if _, err := io.ReadFull(f, mh[:]); err != nil || string(mh[:4]) != "ASML" {
			return nil, fmt.Errorf("%s: the head file needs an .asmbin model next to it", modelPath)
		}
		if int(le.Uint32(mh[8:])) != h.Dim || uint64(st.Size()) != h.ModelSize {
			return nil, fmt.Errorf("%s was written for a model of %d bytes with dim %d; %s has %d bytes and dim %d",
				path, h.ModelSize, h.Dim, modelPath, st.Size(), le.Uint32(mh[8:]))
		}
	}
	return h, nil
}

func cstr(b []byte) string {
	if i := bytes.IndexByte(b, 0); i >= 0 {
		b = b[:i]
	}
	return string(b)
}

// project returns W v + bias in float64 (W: [HeadDim][Dim] float32).
func (h *KevHead) project(w, bias []float32, v []float32) []float64 {
	out := make([]float64, h.HeadDim)
	for i := range out {
		row := w[i*h.Dim : (i+1)*h.Dim]
		var acc float64
		for j, x := range row {
			acc += float64(x) * float64(v[j])
		}
		out[i] = acc + float64(bias[i])
	}
	return out
}

// Logits returns the raw logits (temperature 1) of one question from the
// hidden vectors at its option ends and at its <decide> token.
func (h *KevHead) Logits(opts [][]float32, decide []float32) []float64 {
	q := h.project(h.qw, h.qb, decide)
	out := make([]float64, len(opts))
	for i, o := range opts {
		k := h.project(h.kw, h.kb, o)
		var acc float64
		for j := range k {
			acc += k[j] * q[j]
		}
		out[i] = acc * h.Scale
	}
	return out
}

// softmaxT returns softmax(z / t).
func softmaxT(z []float64, t float64) []float64 {
	m := math.Inf(-1)
	for _, v := range z {
		m = math.Max(m, v)
	}
	p := make([]float64, len(z))
	var sum float64
	for i, v := range z {
		p[i] = math.Exp((v - m) / t)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
		if math.IsNaN(p[i]) {
			p[i] = 1 / float64(len(p))
		}
	}
	return p
}

// ------------------------------------------------- JSON with key order --

// jObject is a JSON object with its keys in the order of the document (a
// key written twice keeps its first place and its last value, as in Python).
type jObject struct {
	keys []string
	vals map[string]any
}

func (o *jObject) get(k string) (any, bool) {
	if o == nil {
		return nil, false
	}
	v, ok := o.vals[k]
	return v, ok
}

// decodeOrdered parses one JSON value: nil, bool, string, json.Number,
// []any or *jObject. Nesting deeper than 64 is refused.
func decodeOrdered(dec *json.Decoder, depth int) (any, error) {
	t, err := dec.Token()
	if err != nil {
		return nil, err
	}
	d, ok := t.(json.Delim)
	if !ok {
		return t, nil
	}
	if depth >= 64 {
		return nil, errors.New("JSON nested deeper than 64 levels")
	}
	switch d {
	case '{':
		o := &jObject{vals: map[string]any{}}
		for dec.More() {
			kt, err := dec.Token()
			if err != nil {
				return nil, err
			}
			k, _ := kt.(string)
			v, err := decodeOrdered(dec, depth+1)
			if err != nil {
				return nil, err
			}
			if _, dup := o.vals[k]; !dup {
				o.keys = append(o.keys, k)
			}
			o.vals[k] = v
		}
		_, err := dec.Token()
		return o, err
	case '[':
		a := []any{}
		for dec.More() {
			v, err := decodeOrdered(dec, depth+1)
			if err != nil {
				return nil, err
			}
			a = append(a, v)
		}
		_, err := dec.Token()
		return a, err
	}
	return nil, fmt.Errorf("unexpected %q", d)
}

// pyFloat formats a float64 the way Python's repr does (which is what Kev's
// rendering and its JSON responses show): the shortest digits that read
// back, "1.0" for whole numbers, exponent form below 1e-4 and from 1e16.
func pyFloat(f float64) string {
	switch {
	case math.IsNaN(f):
		return "nan"
	case math.IsInf(f, 1):
		return "inf"
	case math.IsInf(f, -1):
		return "-inf"
	case f == 0:
		if math.Signbit(f) {
			return "-0.0"
		}
		return "0.0"
	}
	s := strconv.FormatFloat(f, 'e', -1, 64) // d.ddde±XX
	neg := strings.HasPrefix(s, "-")
	s = strings.TrimPrefix(s, "-")
	mant, exps, _ := strings.Cut(s, "e")
	exp, _ := strconv.Atoi(exps)
	digits := strings.Replace(mant, ".", "", 1)
	var out string
	switch {
	case exp < -4 || exp >= 16:
		out = digits[:1]
		if len(digits) > 1 {
			out += "." + digits[1:]
		}
		sign := "+"
		if exp < 0 {
			sign, exp = "-", -exp
		}
		out += fmt.Sprintf("e%s%02d", sign, exp)
	case exp < 0:
		out = "0." + strings.Repeat("0", -exp-1) + digits
	case len(digits) <= exp+1:
		out = digits + strings.Repeat("0", exp+1-len(digits)) + ".0"
	default:
		out = digits[:exp+1] + "." + digits[exp+1:]
	}
	if neg {
		out = "-" + out
	}
	return out
}

// pyNumber is Python's str() of a JSON number: an integer literal stays an
// integer, anything with a fraction or an exponent is a float.
func pyNumber(n json.Number) string {
	s := n.String()
	if !strings.ContainsAny(s, ".eE") {
		if s == "-0" {
			return "0"
		}
		return s
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil { // out of range: Python reads inf
		if strings.HasPrefix(s, "-") {
			return "-inf"
		}
		return "inf"
	}
	return pyFloat(f)
}

// pyLstrip is Python's str.lstrip(): leading white space removed.
func pyLstrip(s string) string {
	return strings.TrimLeftFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f)
	})
}

// kevRender flattens a JSON value into the text the model reads (kev/api.py
// `render`): field names stay as labels, lists become "- " items.
func kevRender(v any, indent int) string {
	pad := strings.Repeat("  ", indent)
	switch x := v.(type) {
	case nil:
		return ""
	case string:
		return x
	case bool:
		if x {
			return "True"
		}
		return "False"
	case json.Number:
		return pyNumber(x)
	case []any:
		lines := make([]string, len(x))
		for i, e := range x {
			if s, ok := e.(string); ok {
				lines[i] = pad + "- " + s
			} else {
				lines[i] = pad + "- " + pyLstrip(kevRender(e, indent+1))
			}
		}
		return strings.Join(lines, "\n")
	case *jObject:
		lines := make([]string, len(x.keys))
		for i, k := range x.keys {
			e := x.vals[k]
			switch e.(type) {
			case *jObject, []any:
				lines[i] = pad + k + ":\n" + kevRender(e, indent+1)
			default:
				lines[i] = pad + k + ": " + kevRender(e, 0)
			}
		}
		return strings.Join(lines, "\n")
	}
	return ""
}

func kevOptionText(name string, desc any) string {
	if s, ok := desc.(string); desc == nil || (ok && s == "") {
		return name
	}
	return name + ": " + kevRender(desc, 0)
}

var kevSpecialRE = regexp.MustCompile(`<\|([A-Za-z0-9_]+)\|>`)

// kevUserText makes caller text unable to spell a delimiter or control token.
func kevUserText(s string) []byte {
	return []byte(kevSpecialRE.ReplaceAllString(s, "<¦$1¦>"))
}

// ------------------------------------------------------------ request --

type kevQuestion struct {
	id, typ string
	keys    []string // what the probabilities are reported under
	instr   string
	options []string
}

type parsedSystemOne struct {
	model     string
	questions []kevQuestion
	point     PointRequest
	logits    bool
}

type kevError struct {
	status int
	detail string
}

func kevBad(format string, a ...any) *kevError {
	return &kevError{http.StatusUnprocessableEntity, fmt.Sprintf(format, a...)}
}

func (s *Server) parseSystemOne(doc any) (*parsedSystemOne, *kevError) {
	h := s.kev
	req, ok := doc.(*jObject)
	if !ok {
		return nil, kevBad("the request body must be a JSON object")
	}
	p := &parsedSystemOne{model: "kev-latest"}
	if m, ok := req.get("model"); ok {
		if p.model, ok = m.(string); !ok {
			return nil, kevBad("model must be a string")
		}
	}
	if l, ok := req.get("logits"); ok {
		if p.logits, ok = l.(bool); !ok {
			return nil, kevBad("logits must be true or false")
		}
	}
	state, ok := req.get("state")
	if !ok {
		return nil, kevBad("state is required")
	}
	qv, _ := req.get("questions")
	qs, ok := qv.(*jObject)
	if !ok || len(qs.keys) == 0 {
		return nil, kevBad("questions must be an object with at least one question")
	}
	marks := 0
	for _, id := range qs.keys {
		qo, ok := qs.vals[id].(*jObject)
		if !ok {
			return nil, kevBad("questions.%s must be an object", id)
		}
		q := kevQuestion{id: id}
		if t, _ := qo.get("type"); t != nil {
			q.typ, _ = t.(string)
		}
		instr, _ := qo.get("instructions")
		q.instr = kevRender(instr, 0)
		crit, _ := qo.get("criteria")
		switch q.typ {
		case "noul":
			c, isObj := crit.(*jObject)
			if crit != nil && !isObj {
				return nil, kevBad("questions.%s.criteria of a noul question must be an object or absent", id)
			}
			no, _ := c.get("false")
			yes, _ := c.get("true")
			q.keys = []string{"false", "true"}
			q.options = []string{kevOptionText("no", no), kevOptionText("yes", yes)}
		case "choice":
			c, isObj := crit.(*jObject)
			if !isObj || len(c.keys) < 1 || len(c.keys) > kevMaxOptions {
				return nil, kevBad("questions.%s.criteria must be an object with 1..%d options", id, kevMaxOptions)
			}
			for _, k := range c.keys {
				q.keys = append(q.keys, k)
				q.options = append(q.options, kevOptionText(k, c.vals[k]))
			}
		case "score":
			c, isList := crit.([]any)
			if !isList || len(c) < 1 || len(c) > kevMaxOptions {
				return nil, kevBad("questions.%s.criteria must be a list of 1..%d levels", id, kevMaxOptions)
			}
			for i, lv := range c {
				q.keys = append(q.keys, strconv.Itoa(i))
				q.options = append(q.options, kevRender(lv, 0))
			}
		default:
			return nil, kevBad("questions.%s.type must be noul, choice or score", id)
		}
		marks += 2 + len(q.options)
		p.questions = append(p.questions, q)
	}
	if marks > maxMarks {
		return nil, kevBad("the questions and their options need %d markers; one request holds %d "+
			"(questions + options + questions)", marks, maxMarks)
	}

	tok := func(id uint32) Segment { return Segment{Kind: segTokens, Tokens: []uint32{id}} }
	text := func(dst []Segment, t string) ([]Segment, *kevError) {
		if !utf8.ValidString(t) {
			return nil, kevBad("the request holds text that is not UTF-8")
		}
		if t == "" {
			return dst, nil
		}
		return append(dst, Segment{Kind: segText, Text: kevUserText(t)}), nil
	}
	var e *kevError
	p.point.Prefix = []Segment{tok(h.State)}
	if p.point.Prefix, e = text(p.point.Prefix, kevRender(state, 0)); e != nil {
		return nil, e
	}
	for _, q := range p.questions {
		var group [][]Segment
		part := []Segment{tok(h.Q)}
		if part, e = text(part, q.instr); e != nil {
			return nil, e
		}
		for _, o := range q.options {
			part = append(part, tok(h.Opt))
			if part, e = text(part, o); e != nil {
				return nil, e
			}
			part = append(part, tok(h.Close))
			group = append(group, part)
			part = nil
		}
		group = append(group, []Segment{tok(h.Decide)})
		p.point.Groups = append(p.point.Groups, group)
	}
	if _, err := p.point.Encode(); err != nil {
		if errors.Is(err, errPayloadTooLarge) {
			return nil, kevBad("the request is too long: the state, the questions and their options must fit "+
				"one engine frame (%d bytes)", maxRequestPayload)
		}
		return nil, kevBad("too many questions or options for one request")
	}
	return p, nil
}

// --------------------------------------------------------- response --

// pyRound4 is Kev's round_prob: Python's round(x, 4).
func pyRound4(x float64) float64 {
	v, _ := strconv.ParseFloat(strconv.FormatFloat(x, 'f', 4, 64), 64)
	return v
}

func kevNormalize(p []float64) []float64 {
	var t float64
	for _, x := range p {
		t += x
	}
	out := make([]float64, len(p))
	for i, x := range p {
		if t == 0 {
			out[i] = 1 / float64(len(p))
		} else {
			out[i] = x / t
		}
	}
	return out
}

// kevChoiceConfidence is (p_max - 1/K) / (1 - 1/K): 0 at uniform, 1 at certainty.
func kevChoiceConfidence(p []float64) float64 {
	k := float64(len(p))
	if len(p) == 1 {
		return 1
	}
	m := 0.0
	for _, x := range kevNormalize(p) {
		m = math.Max(m, x)
	}
	return (m - 1/k) / (1 - 1/k)
}

// kevScoreConfidence is max(0, 1 - E|level - mode| / D), D the mean absolute
// deviation of a uniform distribution over the levels around its mean.
func kevScoreConfidence(p []float64) float64 {
	l := len(p)
	if l == 1 {
		return 1
	}
	p = kevNormalize(p)
	mode := 0
	for i, x := range p {
		if x > p[mode] {
			mode = i
		}
	}
	var d, e float64
	for i := 0; i < l; i++ {
		d += math.Abs(float64(i) - float64(l-1)/2)
		e += p[i] * math.Abs(float64(i-mode))
	}
	d /= float64(l)
	return math.Max(0, 1-e/d)
}

// jw writes JSON with the key order given and Python's number formatting.
type jw struct{ bytes.Buffer }

func (w *jw) str(s string) {
	b, _ := json.Marshal(s)
	w.Write(b)
}

func (w *jw) key(first *bool, k string) {
	if !*first {
		w.WriteByte(',')
	}
	*first = false
	w.str(k)
	w.WriteByte(':')
}

func (w *jw) num(f float64) {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		w.WriteString("null")
		return
	}
	w.WriteString(pyFloat(f))
}

func (w *jw) dist(keys []string, vals []float64, round bool) {
	w.WriteByte('{')
	first := true
	for i, k := range keys {
		w.key(&first, k)
		if round {
			w.num(pyRound4(vals[i]))
		} else {
			w.num(vals[i])
		}
	}
	w.WriteByte('}')
}

func (w *jw) answer(q kevQuestion, p []float64) {
	first := true
	w.WriteByte('{')
	w.key(&first, "type")
	w.str(q.typ)
	switch q.typ {
	case "noul":
		w.key(&first, "noul")
		w.num(pyRound4(p[1]))
	case "choice":
		best := 0
		for i, x := range p {
			if x > p[best] {
				best = i
			}
		}
		w.key(&first, "choice")
		w.str(q.keys[best])
		w.key(&first, "confidence")
		w.num(pyRound4(kevChoiceConfidence(p)))
		w.key(&first, "probabilities")
		w.dist(q.keys, p, true)
	default:
		var score float64
		for i, x := range p {
			score += float64(i) * x
		}
		w.key(&first, "score")
		w.num(pyRound4(score))
		w.key(&first, "legend")
		w.WriteByte('{')
		f2 := true
		for i, k := range q.keys {
			w.key(&f2, k)
			w.str(q.options[i])
		}
		w.WriteByte('}')
		w.key(&first, "probabilities")
		w.dist(q.keys, p, true)
		w.key(&first, "confidence")
		w.num(pyRound4(kevScoreConfidence(p)))
	}
	w.WriteByte('}')
}

func (s *Server) kevFail(w http.ResponseWriter, r *http.Request, status int, code, detail string) {
	if info, ok := r.Context().Value(ctxKey{}).(*logInfo); ok {
		info.errCode = code
	}
	s.metrics.Request(status)
	if status == http.StatusServiceUnavailable {
		w.Header().Set("Retry-After", strconv.Itoa(s.cfg.RetryAfter))
	}
	writeJSON(w, status, map[string]any{"detail": detail})
}

func (s *Server) handleSystemOne(w http.ResponseWriter, r *http.Request) {
	info, _ := r.Context().Value(ctxKey{}).(*logInfo)
	if info == nil {
		info = &logInfo{}
	}
	rid := r.Header.Get("x-typesafe-request-id")
	if rid == "" || len(rid) > 128 || strings.ContainsAny(rid, "\r\n") {
		var b [16]byte
		_, _ = rand.Read(b[:])
		rid = hex.EncodeToString(b[:])
	}
	w.Header().Set("x-typesafe-request-id", rid)
	if s.kev == nil {
		s.kevFail(w, r, http.StatusNotFound, "no_kev_head", "this server has no Kev head loaded (start it with -kev-head)")
		return
	}
	if s.draining.Load() {
		s.kevFail(w, r, http.StatusServiceUnavailable, "shutting_down", "server is shutting down")
		return
	}
	body, err := s.readBody(w, r)
	var se *shapeError
	if errors.As(err, &se) {
		s.kevFail(w, r, http.StatusUnprocessableEntity, "body_too_complex", "request body too complex: "+se.msg)
		return
	}
	var doc any
	if err == nil {
		dec := json.NewDecoder(bytes.NewReader(body))
		dec.UseNumber()
		doc, err = decodeOrdered(dec, 0)
		if err == nil {
			if _, e2 := dec.Token(); e2 != io.EOF {
				err = errors.New("unexpected data after the JSON value")
			}
		}
	}
	if err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			s.kevFail(w, r, http.StatusRequestEntityTooLarge, "body_too_large",
				fmt.Sprintf("request body exceeds %d bytes", s.cfg.MaxBodyBytes))
			return
		}
		s.kevFail(w, r, http.StatusUnprocessableEntity, "invalid_json", "invalid JSON body: "+err.Error())
		return
	}
	p, ke := s.parseSystemOne(doc)
	if ke != nil {
		s.kevFail(w, r, ke.status, "invalid_value", ke.detail)
		return
	}
	info.questions = len(p.questions)

	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()
	admitted(r)
	tq := time.Now()
	release, err := s.queue.Acquire(ctx)
	info.queueWait = time.Since(tq)
	if err != nil {
		switch {
		case errors.Is(err, errQueueFull):
			s.kevFail(w, r, http.StatusServiceUnavailable, "queue_full", "too many requests waiting; retry later")
		case errors.Is(err, context.DeadlineExceeded):
			s.kevFail(w, r, http.StatusGatewayTimeout, "timeout", "timed out waiting for the engine")
		default:
			info.errCode = "client_closed"
			s.metrics.Request(499)
		}
		return
	}
	defer release()
	if !s.eng.Ready() {
		s.kevFail(w, r, http.StatusServiceUnavailable, "engine_unavailable", "the engine is not ready")
		return
	}

	hidden, done, err := s.eng.Point(ctx, &p.point)
	release() // the answer is in memory: a slow client must not hold the engine
	if done != nil {
		s.metrics.Decision(done, len(p.questions))
		info.promptTokens = int(done.NPrompt)
	}
	if err == nil && done.Stop != stopPointed {
		if err = ctx.Err(); err == nil {
			err = errors.New("cancelled")
		}
	}
	if err == nil {
		want := 0
		for _, q := range p.questions {
			want += len(q.options) + 1
		}
		if len(hidden) != want {
			err = fmt.Errorf("engine returned %d vectors for %d marks", len(hidden), want)
		}
		for _, hv := range hidden {
			if len(hv.Vec) != s.kev.Dim {
				err = fmt.Errorf("engine returned vectors of %d values, the head reads %d", len(hv.Vec), s.kev.Dim)
			}
		}
	}
	if err != nil {
		var ee *EngineError
		switch {
		case r.Context().Err() != nil && !errors.Is(ctx.Err(), context.DeadlineExceeded):
			info.stop = "cancelled"
			if s.draining.Load() {
				s.kevFail(w, r, http.StatusServiceUnavailable, "shutting_down", "server is shutting down")
				return
			}
			info.errCode = "client_closed"
			s.metrics.Request(499)
		case errors.As(err, &ee) && ee.Code == errPromptLen:
			s.kevFail(w, r, http.StatusUnprocessableEntity, "context_length_exceeded", fmt.Sprintf(
				"the state plus a question does not fit the context (%d tokens), or the request does not fit the "+
					"engine's prompt buffer (%d slots: one per byte of text and one per delimiter)",
				s.eng.Info().MaxSeq, s.eng.Info().MaxPrompt))
		case errors.As(err, &ee) && ee.BadRequest():
			s.kevFail(w, r, http.StatusUnprocessableEntity, "invalid_value", "engine rejected the request: "+ee.Msg)
		case errors.Is(err, errEngineUnavailable):
			s.kevFail(w, r, http.StatusServiceUnavailable, "engine_unavailable", "the engine is not ready")
		case errors.Is(ctx.Err(), context.DeadlineExceeded):
			s.kevFail(w, r, http.StatusGatewayTimeout, "timeout", "request timed out")
		default:
			s.log.Error("engine failure", "err", err)
			s.kevFail(w, r, http.StatusInternalServerError, "engine_error", "engine failure")
		}
		return
	}

	var out jw
	first := true
	out.WriteByte('{')
	out.key(&first, "model")
	out.str(p.model)
	out.key(&first, "answers")
	out.WriteByte('{')
	fa := true
	raw := make([][]float64, len(p.questions))
	o := 0
	for i, q := range p.questions {
		n := len(q.options)
		opts := make([][]float32, n)
		for j := 0; j < n; j++ {
			opts[j] = hidden[o+j].Vec
		}
		raw[i] = s.kev.Logits(opts, hidden[o+n].Vec)
		o += n + 1
		out.key(&fa, q.id)
		out.answer(q, softmaxT(raw[i], s.kev.Temperature))
	}
	out.WriteByte('}')
	out.key(&first, "usage")
	fmt.Fprintf(&out, `{"input_tokens":%d,"output_tokens":0}`, done.NPrompt)
	out.key(&first, "latency_ms")
	out.num(math.Round(float64(done.PrefillNS+done.DecodeNS)/1e5) / 10)
	if p.logits { // extension: the head's raw logits (temperature 1) and the temperature
		out.key(&first, "logits")
		out.WriteByte('{')
		fl := true
		for i, q := range p.questions {
			out.key(&fl, q.id)
			out.dist(q.keys, raw[i], false)
		}
		out.WriteByte('}')
		out.key(&first, "temperature")
		out.num(s.kev.Temperature)
	}
	out.WriteString("}\n")
	s.metrics.Request(http.StatusOK)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("server-timing", fmt.Sprintf("app;dur=%.1f", float64(time.Since(tq))/1e6))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(out.Bytes())
}
