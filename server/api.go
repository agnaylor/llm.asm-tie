package main

// HTTP API: OpenAI-compatible chat completions (the subset that maps onto the
// engine), model list, health, readiness and metrics.

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"log/slog"
	"math"
	"net/http"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"llm-asm/server/internal/attest"
)

type Server struct {
	cfg      Config
	eng      Engine
	queue    *Queue
	metrics  *Metrics
	log      *slog.Logger
	started  time.Time
	draining atomic.Bool
	kev      *KevHead       // pointer head of a Kev model (-kev-head); nil: no /v1/systemone
	build    []byte         // build manifest (-build-manifest); nil: GET /v1/build answers 404
	pending  chan struct{}  // places for requests being read and parsed (admit.go)
	att      *attest.Device // TPM measurements and keys (-attest); nil: GET /v1/attestation answers 404
}

func NewServer(cfg Config, eng Engine, log *slog.Logger) *Server {
	slots := 1
	if p, ok := eng.(interface{ Slots() int }); ok {
		slots = p.Slots()
	}
	s := &Server{cfg: cfg, eng: eng, queue: NewQueueSlots(cfg.QueueSize, slots), metrics: NewMetrics(), log: log, started: time.Now(),
		pending: make(chan struct{}, pendingLimit(cfg))}
	if c, ok := eng.(interface{ Capacity() int }); ok {
		s.queue.capacity = c.Capacity
	}
	if n, ok := eng.(interface{ OnChange(func()) }); ok {
		n.OnChange(s.queue.Kick)
	}
	s.metrics.InFlight = s.queue.InFlight
	s.metrics.QueueDepth = s.queue.Depth
	s.metrics.EngineUp = eng.Ready
	s.metrics.PromptMode = cfg.PromptMode
	if b, ok := eng.(interface{ SlotsBusy() int }); ok {
		s.metrics.SlotsBusy = b.SlotsBusy
	}
	if u, ok := eng.(interface{ UseMetrics(*Metrics) }); ok {
		u.UseMetrics(s.metrics)
	}
	if p, ok := eng.(*Pool); ok {
		s.metrics.Workers = p.Slots()
		s.metrics.WorkersUp = p.Up
	}
	s.metrics.Restarts = func() uint64 {
		if r, ok := eng.(interface{ Restarts() uint64 }); ok {
			return r.Restarts()
		}
		return 0
	}
	return s
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.admit(s.handleChat, s.busyAPI)(w, r)
	})
	mux.HandleFunc("/v1/decide", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.admit(s.handleDecide, s.busyAPI)(w, r)
	})
	mux.HandleFunc("/v1/systemone", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.admit(s.handleSystemOne, s.busyKev)(w, r)
	})
	mux.HandleFunc("/v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.admit(s.handleEmbeddings, s.busyAPI)(w, r)
	})
	mux.HandleFunc("/v1/rerank", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.admit(s.handleRerank, s.busyAPI)(w, r)
	})
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("GET /v1/build", s.handleBuild)
	mux.HandleFunc("GET /v1/attestation", s.handleAttestation)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		io.WriteString(w, "ok\n")
	})
	mux.HandleFunc("GET /readyz", s.handleReady)
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		s.metrics.Write(w)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		writeError(w, http.StatusNotFound, "invalid_request_error", "not_found", "", "unknown path "+r.URL.Path)
	})
	var h http.Handler = mux
	if s.cfg.APIKey != "" {
		h = requireAPIKey(s.cfg.APIKey, h)
	}
	if s.cfg.TLSClientCA != "" {
		h = requireClientCert(h)
	}
	return s.logRequests(h)
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	switch {
	case s.draining.Load():
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, "shutting down\n")
	case !s.eng.Ready():
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, "engine not ready\n")
	default:
		io.WriteString(w, "ready\n")
	}
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	out := map[string]any{
		"object": "list",
		"data": []map[string]any{{
			"id": s.cfg.ModelName, "object": "model", "created": s.started.Unix(), "owned_by": "llm.asm",
		}},
	}
	if h := s.kev; h != nil { // the list in the shape of Kev's server: both names answer /v1/systemone
		var cards []map[string]any
		for _, name := range []string{"kev-latest", "jev-latest"} {
			cards = append(cards, map[string]any{"name": name,
				"description":  fmt.Sprintf("Kev pointer head on %s, Q8_0 on llm.asm, temperature %.2f", h.Base, h.Temperature),
				"release_date": "", "base": h.Base, "base_revision": h.BaseRevision, "backend": "llm.asm",
				"dtype": "q8_0", "temperature": h.Temperature, "adapter_sha256": h.AdapterSHA, "head_sha256": h.HeadSHA})
		}
		out["models"] = cards
	}
	writeJSON(w, http.StatusOK, out)
}

// ------------------------------------------------------------ request log --

type logInfo struct {
	promptTokens, genTokens int
	stop                    string
	queueWait               time.Duration
	stream                  bool
	errCode                 string
	questions               int
}

type ctxKey struct{}

type statusWriter struct {
	http.ResponseWriter
	status  int
	bytes   int64
	timeout time.Duration // limit for one write to the client (WRITE_TIMEOUT)
}

// arm gives the next write and flush `timeout` to reach the client's socket.
// Without it a client that stops reading holds its handler, and with it the
// engine, for as long as it keeps the connection open.
func (w *statusWriter) arm() {
	if w.timeout > 0 {
		_ = http.NewResponseController(w.ResponseWriter).SetWriteDeadline(time.Now().Add(w.timeout))
	}
}

func (w *statusWriter) WriteHeader(code int) {
	if w.status == 0 {
		w.status = code
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusWriter) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	w.arm()
	n, err := w.ResponseWriter.Write(b)
	w.bytes += int64(n)
	return n, err
}

func (w *statusWriter) Flush() {
	w.arm()
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *statusWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

// logRequests writes one log line per request (never prompt contents) and
// turns a handler panic into a 500.
func (s *Server) logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t0 := time.Now()
		sw := &statusWriter{ResponseWriter: w, timeout: s.cfg.WriteTimeout}
		info := &logInfo{}
		r = r.WithContext(context.WithValue(r.Context(), ctxKey{}, info))
		defer func() {
			if v := recover(); v != nil {
				if v == http.ErrAbortHandler {
					panic(v)
				}
				s.log.Error("handler panic", "path", r.URL.Path, "panic", fmt.Sprint(v))
				if sw.status == 0 {
					writeError(sw, http.StatusInternalServerError, "server_error", "internal_error", "", "internal error")
				}
			}
			status := sw.status
			if status == 0 {
				status = http.StatusOK
			}
			attrs := []any{"method", r.Method, "path", r.URL.Path, "status", status,
				"ms", time.Since(t0).Milliseconds(), "bytes", sw.bytes, "remote", r.RemoteAddr}
			if r.URL.Path == "/v1/chat/completions" {
				attrs = append(attrs, "stream", info.stream, "prompt_tokens", info.promptTokens,
					"gen_tokens", info.genTokens, "stop", info.stop, "queue_ms", info.queueWait.Milliseconds())
				if info.errCode != "" {
					attrs = append(attrs, "error", info.errCode)
				}
			}
			if r.URL.Path == "/v1/decide" {
				attrs = append(attrs, "questions", info.questions, "prompt_tokens", info.promptTokens,
					"queue_ms", info.queueWait.Milliseconds())
				if info.errCode != "" {
					attrs = append(attrs, "error", info.errCode)
				}
			}
			s.log.Info("request", attrs...)
		}()
		next.ServeHTTP(sw, r)
	})
}

// ----------------------------------------------------------------- errors --

type apiError struct {
	status int
	typ    string
	code   string
	param  string
	msg    string
}

func (e *apiError) Error() string { return e.msg }

var errShuttingDown = &apiError{http.StatusServiceUnavailable, "server_error", "shutting_down", "", "server is shutting down"}

func badRequest(param, code, format string, a ...any) *apiError {
	return &apiError{http.StatusBadRequest, "invalid_request_error", code, param, fmt.Sprintf(format, a...)}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, typ, code, param, msg string) {
	e := map[string]any{"message": msg, "type": typ, "param": nil, "code": nil}
	if param != "" {
		e["param"] = param
	}
	if code != "" {
		e["code"] = code
	}
	writeJSON(w, status, map[string]any{"error": e})
}

func (s *Server) fail(w http.ResponseWriter, r *http.Request, e *apiError) {
	if info, ok := r.Context().Value(ctxKey{}).(*logInfo); ok {
		info.errCode = e.code
	}
	s.metrics.Request(e.status)
	if e.status == http.StatusServiceUnavailable {
		w.Header().Set("Retry-After", strconv.Itoa(s.cfg.RetryAfter))
	}
	writeError(w, e.status, e.typ, e.code, e.param, e.msg)
}

// ---------------------------------------------------------- chat request --

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
	Name    string          `json:"name,omitempty"`
}

type chatRequest struct {
	Model               string              `json:"model"`
	Messages            []chatMessage       `json:"messages"`
	MaxTokens           *int64              `json:"max_tokens"`
	MaxCompletionTokens *int64              `json:"max_completion_tokens"`
	Temperature         *float64            `json:"temperature"`
	TopP                *float64            `json:"top_p"`
	Seed                *int64              `json:"seed"`
	Stream              bool                `json:"stream"`
	StreamOptions       *streamOptions      `json:"stream_options"`
	N                   *int64              `json:"n"`
	Stop                json.RawMessage     `json:"stop"`
	Tools               json.RawMessage     `json:"tools"`
	Logprobs            *bool               `json:"logprobs"`
	TopLogprobs         *int64              `json:"top_logprobs"`
	LogitBias           map[string]*float64 `json:"logit_bias"`
	ResponseFormat      json.RawMessage     `json:"response_format"` // structured output (structured.go)
	Think               *bool               `json:"think"`           // extension: enable Qwen3 thinking
	ChatTemplateKwargs  *struct {
		EnableThinking *bool `json:"enable_thinking"`
	} `json:"chat_template_kwargs"` // vLLM-style switch, same effect as think
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type parsedChat struct {
	gen          GenRequest
	stream       bool
	includeUsage bool
	logprobs     bool
	trimSpace    bool // drop the leading space of the reply's first piece (TrimsReplySpace)
	model        string
}

func isNullOrEmpty(raw json.RawMessage) bool {
	t := strings.TrimSpace(string(raw))
	return t == "" || t == "null" || t == "[]" || t == `""`
}

// contentText accepts a string or an array of {"type":"text","text":...} parts.
func contentText(raw json.RawMessage, i int) (string, *apiError) {
	param := fmt.Sprintf("messages[%d].content", i)
	if len(raw) == 0 || string(raw) == "null" {
		return "", badRequest(param, "invalid_value", "%s is required", param)
	}
	var s string
	if raw[0] == '"' {
		if err := json.Unmarshal(raw, &s); err != nil {
			return "", badRequest(param, "invalid_value", "%s: %v", param, err)
		}
		return s, nil
	}
	var parts []struct {
		Type string  `json:"type"`
		Text *string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", badRequest(param, "invalid_value", "%s must be a string or an array of text parts", param)
	}
	var b strings.Builder
	for j, p := range parts {
		if p.Type != "text" || p.Text == nil {
			return "", badRequest(fmt.Sprintf("%s[%d]", param, j), "invalid_value", "only text content parts are supported")
		}
		b.WriteString(*p.Text)
	}
	return b.String(), nil
}

// checkModel: the request's model is empty or the one served.
func (s *Server) checkModel(model string) *apiError {
	switch model {
	case "", s.cfg.ModelName:
		return nil
	}
	return &apiError{http.StatusNotFound, "invalid_request_error", "model_not_found", "model",
		fmt.Sprintf("model %q does not exist; this server serves %q", model, s.cfg.ModelName)}
}

// parseMessages validates the messages of a request; the last must be a user turn.
func (s *Server) parseMessages(in []chatMessage) ([]Message, *apiError) {
	if len(in) == 0 {
		return nil, badRequest("messages", "invalid_value", "messages must not be empty")
	}
	if len(in) > s.cfg.MaxMessages {
		return nil, badRequest("messages", "invalid_value", "at most %d messages are allowed", s.cfg.MaxMessages)
	}
	msgs := make([]Message, len(in))
	for i, m := range in {
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		if _, ok := roleToken[role]; !ok {
			return nil, badRequest(fmt.Sprintf("messages[%d].role", i), "invalid_value",
				"role %q is not supported (system, developer, user, assistant)", m.Role)
		}
		text, e := contentText(m.Content, i)
		if e != nil {
			return nil, e
		}
		msgs[i] = Message{Role: role, Content: text}
	}
	if msgs[len(msgs)-1].Role != "user" {
		return nil, badRequest("messages", "invalid_value", "the last message must have role user")
	}
	return msgs, nil
}

// parseBias turns OpenAI's logit_bias (token id as a string -> bias in
// [-100, 100]) into engine entries, sorted by id.
func parseBias(in map[string]*float64, vocab uint32) ([]TokenBias, *apiError) {
	if len(in) > maxBias {
		return nil, badRequest("logit_bias", "invalid_value", "at most %d logit_bias entries are allowed", maxBias)
	}
	out := make([]TokenBias, 0, len(in))
	for k, v := range in {
		id, err := strconv.ParseUint(k, 10, 32)
		if err != nil || (vocab != 0 && id >= uint64(vocab)) {
			return nil, badRequest("logit_bias", "invalid_value", "logit_bias key %q is not a token id of this model", k)
		}
		if v == nil || math.IsNaN(*v) || *v < -100 || *v > 100 {
			return nil, badRequest("logit_bias", "invalid_value", "logit_bias values must be between -100 and 100")
		}
		out = append(out, TokenBias{ID: uint32(id), Bias: float32(*v)})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out, nil
}

func (s *Server) parseChat(req *chatRequest) (*parsedChat, *apiError) {
	info := s.eng.Info()
	think := false
	if req.Think != nil {
		think = *req.Think
	}
	if req.ChatTemplateKwargs != nil && req.ChatTemplateKwargs.EnableThinking != nil {
		think = *req.ChatTemplateKwargs.EnableThinking
	}
	if e := s.checkModel(req.Model); e != nil {
		return nil, e
	}
	msgs, e := s.parseMessages(req.Messages)
	if e != nil {
		return nil, e
	}
	if req.N != nil && *req.N != 1 {
		return nil, badRequest("n", "invalid_value", "only n = 1 is supported")
	}
	if e := templateError(info); e != nil {
		return nil, e
	}
	if e := messagesError(info, msgs, "messages"); e != nil {
		return nil, e
	}
	if e := parseStop(req.Stop, endTexts(info)); e != nil {
		return nil, e
	}
	if !isNullOrEmpty(req.Tools) {
		return nil, badRequest("tools", "unsupported_parameter", "tools are not supported")
	}
	logprobs := req.Logprobs != nil && *req.Logprobs
	var topN uint32
	if req.TopLogprobs != nil {
		if !logprobs {
			return nil, badRequest("top_logprobs", "invalid_value", "top_logprobs needs logprobs: true")
		}
		if *req.TopLogprobs < 0 || *req.TopLogprobs > maxTopLogprobs {
			return nil, badRequest("top_logprobs", "invalid_value", "top_logprobs must be between 0 and %d", maxTopLogprobs)
		}
		topN = uint32(*req.TopLogprobs)
	}
	bias, e := parseBias(req.LogitBias, info.Vocab)
	if e != nil {
		return nil, e
	}
	grammar, e := parseResponseFormat(req.ResponseFormat)
	if e != nil {
		return nil, e
	}
	if grammar != nil && think {
		return nil, badRequest("response_format", "unsupported_parameter",
			"response_format cannot be combined with thinking (think / enable_thinking)")
	}

	maxGen := int64(info.MaxGen)
	if maxGen == 0 {
		maxGen = 8192
	}
	maxTokens := min(int64(s.cfg.DefaultMaxTokens), maxGen)
	param := "max_tokens"
	mt := req.MaxTokens
	if req.MaxCompletionTokens != nil {
		mt, param = req.MaxCompletionTokens, "max_completion_tokens"
	}
	if mt != nil {
		if *mt < 1 || *mt > maxGen {
			return nil, badRequest(param, "invalid_value", "%s must be between 1 and %d", param, maxGen)
		}
		maxTokens = *mt
	}
	temp := s.cfg.DefaultTemperature
	if req.Temperature != nil {
		temp = *req.Temperature
		if math.IsNaN(temp) || temp < 0 || temp > 2 {
			return nil, badRequest("temperature", "invalid_value", "temperature must be between 0 and 2")
		}
	}
	topP := s.cfg.DefaultTopP
	if req.TopP != nil {
		topP = *req.TopP
		if math.IsNaN(topP) || topP <= 0 || topP > 1 {
			return nil, badRequest("top_p", "invalid_value", "top_p must be in (0, 1]")
		}
	}
	var seed uint64
	if req.Seed != nil {
		seed = uint64(*req.Seed)
	} else {
		var b [8]byte
		_, _ = rand.Read(b[:])
		seed = binary.LittleEndian.Uint64(b[:])
	}
	p := &parsedChat{
		gen: GenRequest{
			Segments: BuildPromptFor(info, msgs, think), MaxTokens: uint32(maxTokens),
			Temperature: float32(temp), TopP: float32(topP), Seed: seed, UseSeed: true,
			Reset: true, Think: think, Logprobs: logprobs, TopN: topN, Bias: bias,
			Grammar: grammar,
		},
		stream: req.Stream, logprobs: logprobs, model: s.cfg.ModelName,
		trimSpace: info.Arch != nil && info.Arch.TrimsReplySpace(),
	}
	if req.StreamOptions != nil {
		p.includeUsage = req.StreamOptions.IncludeUsage
	}
	if len(p.gen.Segments) > maxSegments {
		return nil, badRequest("messages", "invalid_value", "too many messages")
	}
	if _, err := p.gen.Encode(); err != nil {
		return nil, badRequest("messages", "context_length_exceeded", "the prompt is too long")
	}
	return p, nil
}

// parseStop: OpenAI's stop, a string or an array of strings. The engine ends
// a reply at the model's end-of-turn tokens, so a stop that lists only their
// texts changes nothing and is accepted; any other stop is refused.
func parseStop(raw json.RawMessage, ends []string) *apiError {
	if isNullOrEmpty(raw) {
		return nil
	}
	var list []string
	var one string
	if json.Unmarshal(raw, &one) == nil {
		list = []string{one}
	} else if json.Unmarshal(raw, &list) != nil {
		return badRequest("stop", "unsupported_parameter", "stop sequences are not supported")
	}
	for _, st := range list {
		if !slices.Contains(ends, st) {
			return badRequest("stop", "unsupported_parameter",
				"stop sequences are not supported; the reply ends at the model's end of turn (%s)", strings.Join(ends, ", "))
		}
	}
	return nil
}

func finishReason(stop uint32) string {
	if stop == stopEOS {
		return "stop"
	}
	return "length" // max_tokens or context full
}

func newID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "chatcmpl-" + hex.EncodeToString(b[:])
}

// engineFailure maps a Generate error to an HTTP error.
func (s *Server) engineFailure(ctx context.Context, err error) *apiError {
	var ee *EngineError
	switch {
	case errors.As(err, &ee) && ee.Code == errPromptLen:
		return badRequest("messages", "context_length_exceeded",
			"the prompt does not fit the context (%d tokens) or the engine's prompt buffer", s.eng.Info().MaxSeq)
	case errors.As(err, &ee) && ee.Code == errSchema:
		return schemaError(ee.Msg)
	case errors.As(err, &ee) && ee.BadRequest():
		return badRequest("messages", "invalid_value", "engine rejected the request: %s", ee.Msg)
	case errors.Is(err, errEngineUnavailable):
		return &apiError{http.StatusServiceUnavailable, "server_error", "engine_unavailable", "", "the engine is not ready"}
	case errors.Is(err, errPayloadTooLarge):
		return badRequest("messages", "context_length_exceeded", "the prompt is too long")
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		return &apiError{http.StatusGatewayTimeout, "server_error", "timeout", "", "request timed out"}
	default:
		s.log.Error("engine failure", "err", err)
		return &apiError{http.StatusInternalServerError, "server_error", "engine_error", "", "engine failure"}
	}
}

// utf8Stream releases only complete UTF-8 sequences (a token can end inside one).
type utf8Stream struct{ pending []byte }

func (u *utf8Stream) push(b []byte) string {
	u.pending = append(u.pending, b...)
	var out strings.Builder
	i := 0
	for i < len(u.pending) {
		r, size := utf8.DecodeRune(u.pending[i:])
		if r == utf8.RuneError && size <= 1 {
			if !utf8.FullRune(u.pending[i:]) {
				break // incomplete sequence at the end: wait for more bytes
			}
			out.WriteRune(utf8.RuneError)
			i++
			continue
		}
		out.Write(u.pending[i : i+size])
		i += size
	}
	u.pending = append(u.pending[:0], u.pending[i:]...)
	return out.String()
}

// spaceTrim drops a leading space of the first non-empty piece when on.
type spaceTrim struct{ on bool }

func (t *spaceTrim) cut(b []byte) []byte {
	if !t.on || len(b) == 0 {
		return b
	}
	t.on = false
	if b[0] == ' ' {
		return b[1:]
	}
	return b
}

// validUTF8 replaces invalid bytes exactly as the streaming path does.
func validUTF8(b []byte) string {
	var u utf8Stream
	return u.push(b) + u.flush()
}

func (u *utf8Stream) flush() string {
	if len(u.pending) == 0 {
		return ""
	}
	s := strings.ToValidUTF8(string(u.pending), "\uFFFD")
	u.pending = nil
	return s
}

// decodeBody reads the JSON request body into v; on failure the error
// response is written and it returns false.
func (s *Server) decodeBody(w http.ResponseWriter, r *http.Request, v any) bool {
	raw, err := s.readBody(w, r)
	var se *shapeError
	if errors.As(err, &se) {
		s.fail(w, r, badRequest("", "body_too_complex", "request body too complex: %s", se.msg))
		return false
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err == nil {
		err = dec.Decode(v)
	}
	if err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			s.fail(w, r, &apiError{http.StatusRequestEntityTooLarge, "invalid_request_error", "body_too_large", "",
				fmt.Sprintf("request body exceeds %d bytes", s.cfg.MaxBodyBytes)})
			return false
		}
		s.fail(w, r, badRequest("", "invalid_json", "invalid JSON body: %v", err))
		return false
	}
	if _, err := dec.Token(); err != io.EOF {
		s.fail(w, r, badRequest("", "invalid_json", "unexpected data after the JSON object"))
		return false
	}
	return true
}

// acquire waits for the engine. On failure the response is written (or the
// client is gone) and release is nil.
func (s *Server) acquire(ctx context.Context, w http.ResponseWriter, r *http.Request, info *logInfo) (release func()) {
	admitted(r)
	tq := time.Now()
	release, err := s.queue.Acquire(ctx)
	info.queueWait = time.Since(tq)
	if err != nil {
		switch {
		case errors.Is(err, errQueueFull):
			s.fail(w, r, &apiError{http.StatusServiceUnavailable, "server_error", "queue_full", "", "too many requests waiting; retry later"})
		case errors.Is(err, context.DeadlineExceeded):
			s.fail(w, r, &apiError{http.StatusGatewayTimeout, "server_error", "timeout", "", "timed out waiting for the engine"})
		default: // client went away while queued
			info.errCode = "client_closed"
			s.metrics.Request(499)
		}
		return nil
	}
	if !s.eng.Ready() {
		release()
		s.fail(w, r, s.engineFailure(ctx, errEngineUnavailable))
		return nil
	}
	return release
}

// minLogprob stands in for minus infinity, which JSON cannot carry.
const minLogprob = -9999.0

func jsonLogprob(v float64) float64 {
	if math.IsNaN(v) || v < minLogprob {
		return minLogprob
	}
	return v
}

func byteInts(b []byte) []int {
	out := make([]int, len(b))
	for i, c := range b {
		out[i] = int(c)
	}
	return out
}

// logprobEntry renders one token as OpenAI's logprobs.content element.
func logprobEntry(tok []byte, lp *TokenLogprob) map[string]any {
	top := make([]map[string]any, 0, len(lp.Top))
	for _, t := range lp.Top {
		top = append(top, map[string]any{"token": validUTF8(t.Bytes), "logprob": jsonLogprob(t.LogProb), "bytes": byteInts(t.Bytes)})
	}
	return map[string]any{"token": validUTF8(tok), "logprob": jsonLogprob(lp.LogProb), "bytes": byteInts(tok), "top_logprobs": top}
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	info, _ := r.Context().Value(ctxKey{}).(*logInfo)
	if info == nil {
		info = &logInfo{}
	}
	if s.draining.Load() {
		s.fail(w, r, errShuttingDown)
		return
	}
	var req chatRequest
	reqHash := s.receiptHash(r)
	if !s.decodeBody(w, r, &req) {
		return
	}
	p, e := s.parseChat(&req)
	if e != nil {
		s.fail(w, r, e)
		return
	}
	info.stream = p.stream

	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()
	release := s.acquire(ctx, w, r, info)
	if release == nil {
		return
	}
	defer release()

	id, created := newID(), time.Now().Unix()
	if p.stream {
		s.streamChat(ctx, w, r, p, id, created, info, release, reqHash)
		return
	}
	var out []byte
	var pending *TokenLogprob
	entries := []map[string]any{}
	p.gen.OnLogprobs = func(t *TokenLogprob) { pending = t }
	trim := spaceTrim{p.trimSpace}
	done, err := s.eng.Generate(ctx, &p.gen, func(_ uint32, b []byte) error {
		out = append(out, trim.cut(b)...)
		if pending != nil {
			entries = append(entries, logprobEntry(b, pending))
			pending = nil
		}
		return nil
	})
	release() // the answer is in memory: a slow client must not hold the engine
	if done != nil {
		s.metrics.Generation(done)
		info.promptTokens, info.genTokens = int(done.NPrompt), int(done.NGen)
	}
	if err == nil && done.Stop == stopCancelled {
		err = ctx.Err()
		if err == nil {
			err = errors.New("cancelled")
		}
	}
	if err != nil {
		if r.Context().Err() != nil && !errors.Is(ctx.Err(), context.DeadlineExceeded) {
			info.stop = "cancelled"
			if s.draining.Load() { // cancelled by shutdown, client still there
				s.fail(w, r, errShuttingDown)
				return
			}
			info.errCode = "client_closed"
			s.metrics.Request(499)
			return
		}
		s.fail(w, r, s.engineFailure(ctx, err))
		return
	}
	text := validUTF8(out)
	rcpt, err := s.receipt(reqHash, id, created, p.model, text, done)
	if err != nil {
		s.log.Error("receipt", "err", err)
		s.fail(w, r, &apiError{http.StatusInternalServerError, "server_error", "receipt_failed", "", "the answer could not be signed"})
		return
	}
	info.stop = finishReason(done.Stop)
	s.metrics.Request(http.StatusOK)
	choice := map[string]any{
		"index":         0,
		"message":       map[string]any{"role": "assistant", "content": text},
		"finish_reason": finishReason(done.Stop),
	}
	if p.logprobs {
		choice["logprobs"] = map[string]any{"content": entries, "refusal": nil}
	}
	resp := map[string]any{
		"id": id, "object": "chat.completion", "created": created, "model": p.model,
		"choices": []map[string]any{choice},
		"usage":   usage(done),
	}
	if rcpt != nil {
		resp["tie_receipt"] = rcpt
	}
	writeJSON(w, http.StatusOK, resp)
}

// sseReceipt is the stream's last event before [DONE] when receipts are on.
func sseReceipt(id string, created int64, model string, rc *attest.Receipt) []byte {
	b, _ := json.Marshal(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
		"choices": []any{}, "tie_receipt": rc})
	return append(append([]byte("data: "), b...), '\n', '\n')
}

func usage(d *Done) map[string]any {
	return map[string]any{"prompt_tokens": d.NPrompt, "completion_tokens": d.NGen, "total_tokens": d.NPrompt + d.NGen}
}

// sseChunk renders one chat.completion.chunk event.
func sseChunk(id string, created int64, model string, delta map[string]any, finish any, usage any) []byte {
	chunk := map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": model}
	if delta != nil {
		chunk["choices"] = []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}}
	} else {
		chunk["choices"] = []any{}
	}
	if usage != nil {
		chunk["usage"] = usage
	}
	b, _ := json.Marshal(chunk)
	return append(append([]byte("data: "), b...), '\n', '\n')
}

// sseChunkLogprobs is a content chunk whose choice carries logprobs.content.
func sseChunkLogprobs(id string, created int64, model, text string, entries []map[string]any) []byte {
	if entries == nil {
		entries = []map[string]any{}
	}
	b, _ := json.Marshal(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
		"choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": text},
			"logprobs": map[string]any{"content": entries, "refusal": nil}, "finish_reason": nil}}})
	return append(append([]byte("data: "), b...), '\n', '\n')
}

var sseDone = []byte("data: [DONE]\n\n")

func (s *Server) streamChat(ctx context.Context, w http.ResponseWriter, r *http.Request, p *parsedChat,
	id string, created int64, info *logInfo, release func(), reqHash hash.Hash) {
	rc := http.NewResponseController(w)
	// The engine writes into q and never waits on the client's socket: a
	// writer goroutine drains q to the connection. A client that stops
	// reading costs its own buffer (bounded) and, at the limit, its own
	// request, not the engine. With a grammar the head waits for the first
	// token, so that a schema the engine refuses is still a plain 400.
	var q *sseQueue
	headSent := false
	head := func() error {
		headSent = true
		h := w.Header()
		h.Set("Content-Type", "text/event-stream")
		h.Set("Cache-Control", "no-cache")
		h.Set("Connection", "keep-alive")
		h.Set("X-Accel-Buffering", "no")
		w.WriteHeader(http.StatusOK)
		q = newSSEQueue(func(b []byte) error {
			if _, err := w.Write(b); err != nil {
				return err
			}
			return rc.Flush()
		})
		return q.push(sseChunk(id, created, p.model, map[string]any{"role": "assistant", "content": ""}, nil, nil))
	}
	send := func(b []byte) error {
		if !headSent {
			if err := head(); err != nil {
				return err
			}
		}
		return q.push(b)
	}
	finish := func() { // after the engine is done: release it, then drain
		release()
		if q != nil {
			q.close()
		}
	}
	defer finish()
	if p.gen.Grammar == nil {
		if err := head(); err != nil {
			info.errCode = "client_closed"
			s.metrics.Request(499)
			return
		}
	}
	var u utf8Stream
	// With logprobs every content chunk carries the entries of the tokens
	// whose text it ends: a token that stops inside a UTF-8 sequence waits
	// for the next one.
	var pending *TokenLogprob
	var entries []map[string]any
	var sent strings.Builder // the text as the client gets it, for a receipt
	content := func(text string) []byte {
		if reqHash != nil {
			sent.WriteString(text)
		}
		if !p.logprobs {
			return sseChunk(id, created, p.model, map[string]any{"content": text}, nil, nil)
		}
		b := sseChunkLogprobs(id, created, p.model, text, entries)
		entries = nil
		return b
	}
	p.gen.OnLogprobs = func(t *TokenLogprob) { pending = t }
	trim := spaceTrim{p.trimSpace}
	done, err := s.eng.Generate(ctx, &p.gen, func(_ uint32, b []byte) error {
		if pending != nil {
			entries = append(entries, logprobEntry(b, pending))
			pending = nil
		}
		if text := u.push(trim.cut(b)); text != "" {
			return send(content(text))
		}
		return nil
	})
	release() // the rest goes from memory
	if done != nil {
		s.metrics.Generation(done)
		info.promptTokens, info.genTokens = int(done.NPrompt), int(done.NGen)
	}
	if r.Context().Err() != nil && !errors.Is(ctx.Err(), context.DeadlineExceeded) {
		info.stop = "cancelled"
		if s.draining.Load() { // cancelled by shutdown: tell the client if it is still there
			info.errCode = errShuttingDown.code
			s.metrics.Request(errShuttingDown.status)
			b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": errShuttingDown.msg,
				"type": errShuttingDown.typ, "code": errShuttingDown.code}})
			_ = send(append(append([]byte("data: "), b...), '\n', '\n'))
			_ = send(sseDone)
			return
		}
		info.errCode = "client_closed"
		s.metrics.Request(499)
		return
	}
	if err == nil && done.Stop == stopCancelled {
		err = ctx.Err()
		if err == nil { // a write to the client failed, or it fell too far behind
			info.errCode, info.stop = "client_closed", "cancelled"
			if q != nil && errors.Is(q.failure(), errClientTooSlow) {
				info.errCode = "client_too_slow"
			}
			s.metrics.Request(499)
			return
		}
	}
	if err != nil && !headSent { // nothing sent yet (a grammar request): a plain error answer
		s.fail(w, r, s.engineFailure(ctx, err))
		return
	}
	if err != nil {
		e := s.engineFailure(ctx, err)
		info.errCode = e.code
		s.metrics.Request(e.status)
		b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": e.msg, "type": e.typ, "code": e.code}})
		_ = send(append(append([]byte("data: "), b...), '\n', '\n'))
		_ = send(sseDone)
		return
	}
	if text := u.flush(); text != "" || len(entries) > 0 {
		_ = send(content(text))
	}
	info.stop = finishReason(done.Stop)
	_ = send(sseChunk(id, created, p.model, map[string]any{}, finishReason(done.Stop), nil))
	if p.includeUsage {
		_ = send(sseChunk(id, created, p.model, nil, nil, usage(done)))
	}
	if rcpt, err := s.receipt(reqHash, id, created, p.model, sent.String(), done); err != nil {
		s.log.Error("receipt", "err", err)
		info.errCode = "receipt_failed"
		s.metrics.Request(http.StatusInternalServerError)
		b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": "the answer could not be signed",
			"type": "server_error", "code": "receipt_failed"}})
		_ = send(append(append([]byte("data: "), b...), '\n', '\n'))
		_ = send(sseDone)
		return
	} else if rcpt != nil {
		_ = send(sseReceipt(id, created, p.model, rcpt))
	}
	s.metrics.Request(http.StatusOK)
	_ = send(sseDone)
}
