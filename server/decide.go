package main

// POST /v1/decide: answers questions about an input by reading the model's
// scores for a fixed set of options instead of generating text. The engine
// runs the prompt once (a SCORE request) and returns, per option, the sum of
// the log-probabilities of the option's tokens as the start of the answer.
//
// Prompt, with the model's chat template and thinking off:
//
//   ... earlier messages, if the request has any ...
//   <|im_start|>user\n"{input}                             shared by every question
//   "\n\n{prompt} Answer with exactly one word: a, b or c.<|im_end|>\n
//   <|im_start|>assistant\n<think>\n\n</think>\n\n         per question
//   {option}                                               scored, never generated
//
// ("one of these" in place of "one word" when an option has a blank in it.)
// A Llama 3.x / Qwen2 / Mistral GGUF file: the same turns in its own template
// (archtmpl.go), its generation prompt in place of the assistant header
// (Mistral: each option with a space in front, as the model starts a reply).
// The input stands in quotation marks so that an input which is itself a
// question or an instruction reads as the thing asked about. No system
// message is added: on Qwen3-0.6B an instruction there changed no answer for
// the better on the prompts tried and cost its tokens in every request.
//
// Several questions share the passes over everything up to the end of the
// input. With one question the whole prompt is the shared part, so options
// of one token each cost exactly one pass per prompt token.

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	maxDecideQuestions = 64
	maxDecideOptions   = 64
	maxOptionBytes     = 256
)

// questionText is what a question adds to the user turn after the input:
// the closing quotation mark, the question and the options.
func questionText(q decideQuestion) string {
	var b strings.Builder
	b.WriteString("\"\n\n")
	if q.Prompt != "" {
		b.WriteString(q.Prompt)
		b.WriteString(" ")
	}
	how := "Answer with exactly one word: "
	for _, o := range q.Options {
		if strings.ContainsAny(o, " \t\n") {
			how = "Answer with exactly one of these: "
		}
	}
	b.WriteString(how)
	n := len(q.Options)
	b.WriteString(strings.Join(q.Options[:n-1], ", "))
	b.WriteString(" or ")
	b.WriteString(q.Options[n-1])
	b.WriteString(".")
	return b.String()
}

type decideQuestion struct {
	ID      string   `json:"id"`
	Prompt  string   `json:"prompt"`
	Type    string   `json:"type"`
	Options []string `json:"options"`
}

type decideRequest struct {
	Model     string           `json:"model"`
	Messages  []chatMessage    `json:"messages"`
	Input     *string          `json:"input"`
	Questions []decideQuestion `json:"questions"`
}

type parsedDecide struct {
	score     ScoreRequest
	questions []decideQuestion // ids and options filled in
}

func (s *Server) parseDecide(req *decideRequest) (*parsedDecide, *apiError) {
	if e := s.checkModel(req.Model); e != nil {
		return nil, e
	}
	if e := templateError(s.eng.Info()); e != nil {
		return nil, e
	}
	var msgs []Message
	switch {
	case req.Input != nil && len(req.Messages) > 0:
		return nil, badRequest("input", "invalid_value", "give messages or input, not both")
	case req.Input != nil:
		if *req.Input == "" {
			return nil, badRequest("input", "invalid_value", "input must not be empty")
		}
		msgs = []Message{{Role: "user", Content: *req.Input}}
	default:
		var e *apiError
		if msgs, e = s.parseMessages(req.Messages); e != nil {
			return nil, e
		}
	}
	if e := messagesError(s.eng.Info(), msgs, "messages"); e != nil {
		return nil, e
	}
	if len(req.Questions) == 0 || len(req.Questions) > maxDecideQuestions {
		return nil, badRequest("questions", "invalid_value", "questions must hold 1 to %d questions", maxDecideQuestions)
	}
	qs := make([]decideQuestion, len(req.Questions))
	seen := map[string]bool{}
	marks := 0
	for i, q := range req.Questions {
		param := fmt.Sprintf("questions[%d]", i)
		if q.ID == "" {
			q.ID = fmt.Sprintf("q%d", i+1)
		}
		if seen[q.ID] {
			return nil, badRequest(param+".id", "invalid_value", "question id %q is used twice", q.ID)
		}
		seen[q.ID] = true
		switch q.Type {
		case "bool":
			if len(q.Options) != 0 {
				return nil, badRequest(param+".options", "invalid_value", "a bool question has the options yes and no; leave options out")
			}
			q.Options = []string{"yes", "no"}
		case "", "choice":
			if len(q.Options) < 2 || len(q.Options) > maxDecideOptions {
				return nil, badRequest(param+".options", "invalid_value", "options must hold 2 to %d strings", maxDecideOptions)
			}
		default:
			return nil, badRequest(param+".type", "invalid_value", "type %q is not supported (bool, choice)", q.Type)
		}
		opts := map[string]bool{}
		for j, o := range q.Options {
			if o == "" || len(o) > maxOptionBytes || !utf8.ValidString(o) || strings.ContainsRune(o, 0) {
				return nil, badRequest(fmt.Sprintf("%s.options[%d]", param, j), "invalid_value",
					"an option is 1 to %d bytes of text", maxOptionBytes)
			}
			if opts[o] {
				return nil, badRequest(fmt.Sprintf("%s.options[%d]", param, j), "invalid_value", "option %q is listed twice", o)
			}
			opts[o] = true
		}
		marks += 1 + len(q.Options)
		qs[i] = q
	}
	if marks > maxMarks {
		return nil, badRequest("questions", "invalid_value", "questions and options together must not exceed %d", maxMarks)
	}

	// the input opens a quotation that every question closes
	msgs = append([]Message(nil), msgs...)
	msgs[len(msgs)-1].Content = `"` + msgs[len(msgs)-1].Content
	prefix, reply := openPrompt(s.eng.Info(), msgs)
	lead := replyLead(s.eng.Info())
	p := &parsedDecide{questions: qs, score: ScoreRequest{Prefix: prefix}}
	for _, q := range qs {
		own := append([]Segment{{Kind: segText, Text: []byte(questionText(q))}}, reply...)
		g := ScoreGroup{Own: own}
		for _, o := range q.Options {
			g.Cands = append(g.Cands, []Segment{{Kind: segText, Text: []byte(lead + o)}})
		}
		p.score.Groups = append(p.score.Groups, g)
	}
	if len(qs) == 1 { // nothing to share: one prompt, no group part
		p.score.Prefix = append(p.score.Prefix, p.score.Groups[0].Own...)
		p.score.Groups[0].Own = nil
	}
	if _, err := p.score.Encode(); err != nil {
		if errors.Is(err, errPayloadTooLarge) {
			return nil, badRequest("messages", "context_length_exceeded", "the prompt is too long")
		}
		return nil, badRequest("questions", "invalid_value", "too many messages, questions or options")
	}
	return p, nil
}

func newDecideID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "decide-" + hex.EncodeToString(b[:])
}

// decision renders one question's result. The probabilities are the options'
// probabilities divided by their sum (a softmax over the log-probabilities);
// option_mass is that sum: how much of the model's distribution over all
// answers the listed options cover.
func decision(q decideQuestion, sc []Scored, ms float64) map[string]any {
	best, m := 0, math.Inf(-1)
	for i, c := range sc {
		if c.LogProb > m {
			best, m = i, c.LogProb
		}
	}
	var sum float64
	for _, c := range sc {
		sum += math.Exp(c.LogProb - m)
	}
	probs, lps, toks := map[string]any{}, map[string]any{}, map[string]any{}
	for i, c := range sc {
		p := math.Exp(c.LogProb-m) / sum
		if math.IsNaN(p) {
			p = 0
		}
		probs[q.Options[i]] = p
		lps[q.Options[i]] = jsonLogprob(c.LogProb)
		toks[q.Options[i]] = c.NTokens
	}
	mass := math.Exp(m) * sum
	if math.IsNaN(mass) || mass > 1 {
		mass = math.Min(1, math.Max(0, mass))
	}
	return map[string]any{"id": q.ID, "choice": q.Options[best], "index": best, "probabilities": probs,
		"logprobs": lps, "tokens": toks, "option_mass": mass, "ms": ms}
}

func (s *Server) handleDecide(w http.ResponseWriter, r *http.Request) {
	info, _ := r.Context().Value(ctxKey{}).(*logInfo)
	if info == nil {
		info = &logInfo{}
	}
	if s.draining.Load() {
		s.fail(w, r, errShuttingDown)
		return
	}
	var req decideRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	p, e := s.parseDecide(&req)
	if e != nil {
		s.fail(w, r, e)
		return
	}
	info.questions = len(p.questions)

	t0 := time.Now()
	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()
	release := s.acquire(ctx, w, r, info)
	if release == nil {
		return
	}
	defer release()

	scored, done, err := s.eng.Score(ctx, &p.score)
	release() // the answer is in memory: a slow client must not hold the engine
	if done != nil {
		s.metrics.Decision(done, len(p.questions))
		info.promptTokens = int(done.NPrompt)
	}
	if err == nil && done.Stop != stopScored {
		err = ctx.Err()
		if err == nil {
			err = errors.New("cancelled")
		}
	}
	if err == nil {
		want := 0
		for _, q := range p.questions {
			want += len(q.Options)
		}
		if len(scored) != want {
			err = fmt.Errorf("engine returned %d scores for %d options", len(scored), want)
		}
	}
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
		s.fail(w, r, s.engineFailure(ctx, err))
		return
	}

	// Per question: the time from the previous question's last score (the
	// end of the shared prefill for the first) to its own last score, as
	// the server saw the frames arrive. One question: the engine's time for
	// the whole request, since nothing is shared.
	decisions := make([]map[string]any, 0, len(p.questions))
	o := 0
	prev := time.Duration(done.PrefillNS)
	for _, q := range p.questions {
		sc := scored[o : o+len(q.Options)]
		o += len(q.Options)
		at := sc[len(sc)-1].At
		ms := float64(at-prev) / 1e6
		if len(p.questions) == 1 {
			ms = float64(done.PrefillNS+done.DecodeNS) / 1e6
		} else if at == 0 {
			ms = float64(done.DecodeNS) / 1e6 / float64(len(p.questions))
		}
		prev = at
		decisions = append(decisions, decision(q, sc, math.Max(0, ms)))
	}
	s.metrics.Request(http.StatusOK)
	writeJSON(w, http.StatusOK, map[string]any{
		"id": newDecideID(), "object": "decision", "created": time.Now().Unix(), "model": s.cfg.ModelName,
		"decisions": decisions,
		"usage":     map[string]any{"prompt_tokens": done.NPrompt, "forward_passes": done.NPrompt},
		"timing": map[string]any{
			"queue_ms":   float64(info.queueWait) / 1e6,
			"prefill_ms": float64(done.PrefillNS) / 1e6,
			"score_ms":   float64(done.DecodeNS) / 1e6,
			"total_ms":   float64(time.Since(t0)) / 1e6,
		},
	})
}
