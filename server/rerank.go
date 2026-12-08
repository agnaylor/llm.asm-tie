package main

// POST /v1/rerank: Qwen3-Reranker on the engine's SCORE request. The model
// card's prompt (system turn, then <Instruct>/<Query>/<Document> in the user
// turn, then an empty think block) is laid out with the query part as the
// shared prefix, so the engine reads it once; each document is a group whose
// two candidates are the tokens "yes" and "no". relevance_score is
// P(yes) / (P(yes) + P(no)) at the answer position, as the card computes it.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"sort"
	"unicode/utf8"
)

// Qwen3 vocabulary ids the reranker prompt needs (Qwen3-Reranker-0.6B,
// tokenizer.json): special tokens and the answer words.
const (
	q3ImStart    = 151644
	q3ImEnd      = 151645
	q3ThinkStart = 151667
	q3ThinkEnd   = 151668
	q3Yes        = 9693
	q3No         = 2152
	q3VocabMin   = 151669

	maxRerankDocs         = 1024
	rerankSystem          = "system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
	rerankDefaultInstruct = "Given a web search query, retrieve relevant passages that answer the query"
)

type rerankRequest struct {
	Model           string          `json:"model"`
	Query           *string         `json:"query"`
	Documents       json.RawMessage `json:"documents"` // counted before it is decoded
	TopN            *int            `json:"top_n"`
	ReturnDocuments bool            `json:"return_documents"`
	Instruction     *string         `json:"instruction"`
}

// rerankFrames lays the documents out over as few SCORE requests as fit one
// engine frame each; first[k] is the index of the first document of frame k.
func rerankFrames(instr, query string, docs []string) ([]*ScoreRequest, []int, *apiError) {
	tok := func(id uint32) Segment { return Segment{Kind: segTokens, Tokens: []uint32{id}} }
	text := func(s string) Segment { return Segment{Kind: segText, Text: []byte(s)} }
	prefix := []Segment{tok(q3ImStart), text(rerankSystem), tok(q3ImEnd), text("\n"), tok(q3ImStart),
		text("user\n<Instruct>: " + instr + "\n<Query>: " + query + "\n")}
	group := func(doc string) ScoreGroup {
		return ScoreGroup{
			Own: []Segment{text("<Document>: " + doc), tok(q3ImEnd), text("\n"), tok(q3ImStart), text("assistant\n"),
				tok(q3ThinkStart), text("\n\n"), tok(q3ThinkEnd), text("\n\n")},
			Cands: [][]Segment{{tok(q3Yes)}, {tok(q3No)}},
		}
	}
	tooLong := func(i int) *apiError {
		return badRequest("documents", "context_length_exceeded",
			"the query plus documents[%d] is too long for one engine request (%d bytes)", i, maxRequestPayload)
	}
	var frames []*ScoreRequest
	var first []int
	cur := &ScoreRequest{Prefix: prefix}
	for i, d := range docs {
		cur.Groups = append(cur.Groups, group(d))
		if _, err := cur.Encode(); err != nil {
			if len(cur.Groups) == 1 {
				return nil, nil, tooLong(i)
			}
			cur.Groups = cur.Groups[:len(cur.Groups)-1]
			frames = append(frames, cur)
			cur = &ScoreRequest{Prefix: prefix, Groups: []ScoreGroup{group(d)}}
			if _, err := cur.Encode(); err != nil {
				return nil, nil, tooLong(i)
			}
		}
		if len(cur.Groups) == 1 {
			first = append(first, i)
		}
	}
	return append(frames, cur), first, nil
}

func (s *Server) handleRerank(w http.ResponseWriter, r *http.Request) {
	info, _ := r.Context().Value(ctxKey{}).(*logInfo)
	if info == nil {
		info = &logInfo{}
	}
	if s.draining.Load() {
		s.fail(w, r, errShuttingDown)
		return
	}
	var req rerankRequest
	if !s.decodeBody(w, r, &req) {
		return
	}
	if e := s.checkModel(req.Model); e != nil {
		s.fail(w, r, e)
		return
	}
	if s.eng.Info().Vocab < q3VocabMin {
		s.fail(w, r, &apiError{http.StatusNotFound, "invalid_request_error", "not_a_reranker", "",
			"the served model does not have the Qwen3 vocabulary the reranker prompt needs"})
		return
	}
	if req.Query == nil || *req.Query == "" || !utf8.ValidString(*req.Query) {
		s.fail(w, r, badRequest("query", "invalid_value", "query must be a non-empty UTF-8 string"))
		return
	}
	instr := rerankDefaultInstruct
	if req.Instruction != nil {
		if *req.Instruction == "" || !utf8.ValidString(*req.Instruction) {
			s.fail(w, r, badRequest("instruction", "invalid_value", "instruction must be a non-empty UTF-8 string"))
			return
		}
		instr = *req.Instruction
	}
	var list []json.RawMessage
	if !isNullOrEmpty(req.Documents) {
		if n := arrayLen(req.Documents); n > maxRerankDocs {
			s.fail(w, r, badRequest("documents", "invalid_value", "documents must hold 1 to %d items", maxRerankDocs))
			return
		}
		if err := json.Unmarshal(req.Documents, &list); err != nil {
			s.fail(w, r, badRequest("", "invalid_json", "invalid JSON body: %v", err))
			return
		}
	}
	if len(list) == 0 || len(list) > maxRerankDocs {
		s.fail(w, r, badRequest("documents", "invalid_value", "documents must hold 1 to %d items", maxRerankDocs))
		return
	}
	docs := make([]string, len(list))
	for i, raw := range list {
		var d string
		var obj struct {
			Text *string `json:"text"`
		}
		switch {
		case json.Unmarshal(raw, &d) == nil:
		case json.Unmarshal(raw, &obj) == nil && obj.Text != nil:
			d = *obj.Text
		default:
			s.fail(w, r, badRequest("documents", "invalid_value", "documents[%d] must be a string or {\"text\": string}", i))
			return
		}
		if d == "" || !utf8.ValidString(d) {
			s.fail(w, r, badRequest("documents", "invalid_value", "documents[%d] must be a non-empty UTF-8 string", i))
			return
		}
		docs[i] = d
	}
	topN := len(docs)
	if req.TopN != nil {
		if *req.TopN < 1 {
			s.fail(w, r, badRequest("top_n", "invalid_value", "top_n must be at least 1"))
			return
		}
		topN = min(*req.TopN, len(docs))
	}
	frames, first, e := rerankFrames(instr, *req.Query, docs)
	if e != nil {
		s.fail(w, r, e)
		return
	}
	info.questions = len(docs)

	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()
	release := s.acquire(ctx, w, r, info)
	if release == nil {
		return
	}
	defer release()

	lp := make([][2]float64, len(docs))
	got := make([]int, len(docs))
	var nPrompt uint32
	var err error
	for k, f := range frames {
		var scored []Scored
		var done *Done
		scored, done, err = s.eng.Score(ctx, f)
		if done != nil {
			s.metrics.Decision(done, len(f.Groups))
			nPrompt += done.NPrompt
		}
		if err == nil && done.Stop != stopScored {
			if err = ctx.Err(); err == nil {
				err = errors.New("cancelled")
			}
		}
		if err == nil && len(scored) != 2*len(f.Groups) {
			err = fmt.Errorf("engine returned %d scores for %d candidates", len(scored), 2*len(f.Groups))
		}
		if err != nil {
			break
		}
		for _, sc := range scored {
			if int(sc.Group) >= len(f.Groups) || sc.Cand > 1 {
				err = fmt.Errorf("engine returned a score for group %d candidate %d", sc.Group, sc.Cand)
				break
			}
			i := first[k] + int(sc.Group)
			lp[i][sc.Cand] = sc.LogProb
			got[i]++
		}
		if err != nil {
			break
		}
	}
	release()
	info.promptTokens = int(nPrompt)
	if err == nil {
		for i, g := range got {
			if g != 2 {
				err = fmt.Errorf("document %d has %d scores", i, g)
				break
			}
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
		ae := s.engineFailure(ctx, err)
		if ae.param == "messages" {
			ae.param = "documents"
		}
		s.fail(w, r, ae)
		return
	}

	type result struct {
		Index          int            `json:"index"`
		RelevanceScore float64        `json:"relevance_score"`
		Document       map[string]any `json:"document,omitempty"`
	}
	results := make([]result, len(docs))
	for i := range docs {
		// P(yes) / (P(yes) + P(no)) = 1 / (1 + exp(lp_no - lp_yes))
		results[i] = result{Index: i, RelevanceScore: 1 / (1 + math.Exp(lp[i][1]-lp[i][0]))}
		if req.ReturnDocuments {
			results[i].Document = map[string]any{"text": docs[i]}
		}
	}
	sort.SliceStable(results, func(a, b int) bool { return results[a].RelevanceScore > results[b].RelevanceScore })
	s.metrics.Request(http.StatusOK)
	writeJSON(w, http.StatusOK, map[string]any{
		"object":  "list",
		"model":   s.cfg.ModelName,
		"results": results[:topN],
		"usage":   map[string]any{"prompt_tokens": nPrompt, "total_tokens": nPrompt},
	})
}
