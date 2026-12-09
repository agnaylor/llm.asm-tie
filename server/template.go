package main

// Qwen3 chat template, built in the front end as worker segments: special
// tokens and role names as token ids, message contents as raw text that the
// engine encodes with its BPE (the same encoder the CLI uses for -p).
//
//   <|im_start|>{role}\n{content}<|im_end|>\n     for every message
//   <|im_start|>assistant\n                         generation prompt
//   <think>\n\n</think>\n\n                         unless thinking is enabled
//
// As in the official Qwen3 template, earlier assistant messages keep only the
// text after their last </think> (leading newlines removed). For a single
// user message without thinking this produces exactly the tokens of the CLI's
// `asm-llm -p TEXT` (tok_build_chat_prompt).
//
// .asmbin v3 models (Qwen3.5) use the same layout with their own token ids,
// which the engine reports in its READY frame (BuildPromptFor); with thinking
// enabled their prompt ends in "<think>\n".

import (
	"fmt"
	"net/http"
	"strings"
)

const (
	tokImStart    = 151644
	tokImEnd      = 151645
	tokThinkStart = 151667
	tokThinkEnd   = 151668
	tokNL         = 198
	tokNL2        = 271
	tokSystem     = 8948 // "system"
	tokUser       = 872  // "user"
	tokAssistant  = 77091
)

// Message is one validated chat message.
type Message struct {
	Role    string // system | user | assistant
	Content string
}

// roleToken: the roles a request may use (the Qwen3 id of each role name).
var roleToken = map[string]uint32{"system": tokSystem, "user": tokUser, "assistant": tokAssistant}

// stripThink returns an assistant message's visible answer.
func stripThink(s string) string {
	if i := strings.LastIndex(s, "</think>"); i >= 0 {
		s = strings.TrimLeft(s[i+len("</think>"):], "\n")
	}
	return s
}

// TemplateIDs are the template token ids of an .asmbin v3 model (Qwen3.5),
// from the engine's READY frame. Limit is the number of ids the engine may
// generate. ThinkNL: with thinking enabled the prompt ends in "<think>\n"
// (Qwen3.5); Qwen3 appends nothing. NoThink: the template opens no think
// block at all (Qwen3-Next Instruct and Coder), with thinking on or off.
type TemplateIDs struct {
	ImStart, ImEnd, ThinkStart, ThinkEnd, User, Assistant, NL, NL2, Limit uint32
	ThinkNL, NoThink                                                      bool
}

// qwen3IDs is the template of v1 / v2 models (their READY frame has no ids).
var qwen3IDs = TemplateIDs{ImStart: tokImStart, ImEnd: tokImEnd, ThinkStart: tokThinkStart, ThinkEnd: tokThinkEnd,
	User: tokUser, Assistant: tokAssistant, NL: tokNL, NL2: tokNL2}

// BuildPrompt renders messages (roles already validated) as segments with
// the Qwen3 ids.
func BuildPrompt(msgs []Message, think bool) []Segment {
	return buildPrompt(&qwen3IDs, tokSystem, msgs, think)
}

// BuildPromptFor renders messages for the model the engine loaded: the Qwen3
// template, or for a v3 model the same layout with the ids of its READY
// frame. A v3 frame has no id for "system", so that role name is sent as
// text for the engine to encode. For one user message this gives the tokens
// of the CLI's `asm-llm -p TEXT`, with and without --think.
//
// A Llama 3.x / Qwen2 GGUF file has a template of its own (archtmpl.go); it
// has no thinking switch (DeepSeek-R1 distills always think).
func BuildPromptFor(info ReadyInfo, msgs []Message, think bool) []Segment {
	if info.Arch != nil {
		return info.Arch.Prompt(msgs)
	}
	if info.Tmpl == nil {
		return BuildPrompt(msgs, think)
	}
	return buildPrompt(info.Tmpl, 0, msgs, think)
}

// buildPrompt: system is the id of "system", 0 = send the role name as text.
func buildPrompt(ids *TemplateIDs, system uint32, msgs []Message, think bool) []Segment {
	segs, toks := renderMessages(ids, system, msgs, false)
	toks = append(toks, generationPrompt(ids, think)...)
	return append(segs, Segment{Kind: segTokens, Tokens: toks})
}

// generationPrompt: the assistant header, with the think block closed unless
// thinking is on.
func generationPrompt(ids *TemplateIDs, think bool) []uint32 {
	toks := []uint32{ids.ImStart, ids.Assistant, ids.NL}
	if ids.NoThink {
		return toks
	}
	if !think {
		toks = append(toks, ids.ThinkStart, ids.NL2, ids.ThinkEnd, ids.NL2)
	} else if ids.ThinkNL {
		toks = append(toks, ids.ThinkStart, ids.NL)
	}
	return toks
}

// templateFor: the ids of the model the engine loaded and its "system" id
// (0 = the role name goes as text).
func templateFor(info ReadyInfo) (*TemplateIDs, uint32) {
	if info.Tmpl == nil {
		return &qwen3IDs, tokSystem
	}
	return info.Tmpl, 0
}

// openPrompt renders the messages with the last (user) message left open,
// and the segments that close it and start the reply with thinking off.
func openPrompt(info ReadyInfo, msgs []Message) (prefix, reply []Segment) {
	if info.Arch != nil {
		return info.Arch.OpenPrompt(msgs)
	}
	ids, system := templateFor(info)
	prefix, toks := renderMessages(ids, system, msgs, true)
	if len(toks) > 0 {
		prefix = append(prefix, Segment{Kind: segTokens, Tokens: toks})
	}
	reply = []Segment{{Kind: segTokens, Tokens: append([]uint32{ids.ImEnd, ids.NL}, generationPrompt(ids, false)...)}}
	return prefix, reply
}

// templateError: the engine loaded a file whose template kind this server
// does not know (a newer engine).
func templateError(info ReadyInfo) *apiError {
	if info.Arch == nil || info.Arch.Known() {
		return nil
	}
	return &apiError{http.StatusInternalServerError, "server_error", "unsupported_template", "",
		fmt.Sprintf("the engine reports chat template kind %d, which this server cannot render", info.Arch.Kind)}
}

// messagesError: messages the file's template refuses (Mistral: only user
// and assistant, in turn).
func messagesError(info ReadyInfo, msgs []Message, param string) *apiError {
	if info.Arch == nil {
		return nil
	}
	if msg := info.Arch.messagesError(msgs); msg != "" {
		return badRequest(param, "invalid_value", "%s", msg)
	}
	return nil
}

// replyLead: what goes in front of reply text sent as a TEXT segment.
func replyLead(info ReadyInfo) string {
	if info.Arch == nil {
		return ""
	}
	return info.Arch.ReplyLead()
}

// endTexts: the texts of the tokens the engine ends a reply at.
func endTexts(info ReadyInfo) []string {
	if info.Arch != nil {
		return info.Arch.EndTexts()
	}
	return []string{"<|im_end|>", "<|endoftext|>"}
}

// renderMessages renders the turns; toks are the ids not yet in a segment.
// With openLast the last message is left open: its closing <|im_end|>\n is
// not added, so more text can follow in the same turn.
func renderMessages(ids *TemplateIDs, system uint32, msgs []Message, openLast bool) (segs []Segment, toks []uint32) {
	flush := func() {
		if len(toks) > 0 {
			segs = append(segs, Segment{Kind: segTokens, Tokens: toks})
			toks = nil
		}
	}
	for i, m := range msgs {
		content := m.Content
		if m.Role == "assistant" {
			content = stripThink(content)
		}
		toks = append(toks, ids.ImStart)
		switch {
		case m.Role == "user":
			toks = append(toks, ids.User)
		case m.Role == "assistant":
			toks = append(toks, ids.Assistant)
		case system != 0:
			toks = append(toks, system)
		default:
			flush()
			segs = append(segs, Segment{Kind: segText, Text: []byte(m.Role)})
		}
		toks = append(toks, ids.NL)
		if content != "" {
			flush()
			segs = append(segs, Segment{Kind: segText, Text: []byte(content)})
		}
		if openLast && i == len(msgs)-1 {
			break
		}
		toks = append(toks, ids.ImEnd, ids.NL)
	}
	return segs, toks
}
