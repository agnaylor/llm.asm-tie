package main

// Chat templates of Llama 3.x, Mistral v0.3, SmolLM2, Qwen2 / Qwen2.5,
// Granite 3.x and Phi-4-mini GGUF files (ARM64 engine, aarch64/arch.s). The
// engine tells the template by the tokens the file's template writes and
// reports it in READY: the kind, then the template's special-token ids in
// the order they first appear in its sequences (conversation start, user
// prefix, generation prompt, end of an assistant turn, then the tokens only a
// front end writes), 0-padded to six:
//
//   1 Llama 3.1+  <|begin_of_text|> <|start_header_id|> <|end_header_id|> <|eot_id|>
//   2 Llama 3.0   the same
//   3 DeepSeek-R1 <｜begin▁of▁sentence｜> <｜User｜> <｜Assistant｜> <｜end▁of▁sentence｜>
//   4 DeepSeek-R1 <｜begin▁of▁sentence｜> <｜User｜> <｜Assistant｜> <think> <｜end▁of▁sentence｜>
//     (the generation prompt is "<｜Assistant｜><think>\n")
//   5 Qwen2.5     <|im_start|> <|im_end|> (ChatML with Qwen's default system message)
//   6 ChatML      <|im_start|> <|im_end|> (no default system message)
//   7 Mistral     <s> [INST] [/INST] </s> (v0.3, SentencePiece)
//   8 SmolLM2     <|im_start|> <|im_end|> (ChatML with SmolLM's default system message)
//   9 Granite     <|start_of_role|> <|end_of_role|> <|end_of_text|> (its default system
//                 message; <|end_of_text|> is token 0 in Granite's vocabulary)
//  10 Phi-4-mini  <|user|> <|end|> <|assistant|> <|system|>
//  11 Gemma 4     <bos> <|turn> <turn|> <|channel> <channel|> (thinking off: the
//                 generation prompt ends in an empty thought channel)
//  12 Gemma 4     <bos> <|turn> <turn|> (a template without that channel)
//  13 gpt-oss     <|start|> <|message|> <|end|> <|channel|> (harmony; a reply ends at
//                 <|return|> or <|call|>)
//  14 Granite 4.0 <|start_of_role|> <|end_of_role|> <|end_of_text|> (its default system
//                 message; a newline after each <|end_of_text|>)
//  15 Granite 4.1 the same, no default system message
//  16 ChatML      <|im_start|> <|im_end|> <think> </think> (an empty system turn, a
//                 reply opened by <think></think>: Granite 4.2, thinking off)
//  17 ChatML      16 after the BOS <s> (Nemotron 3: add_bos_token)
//
// Special tokens go as token ids, every other piece of the template (role
// names, newlines, the Llama 3.1 system header text) as its own TEXT segment,
// which the engine encodes on its own as the CLI does with the template's
// text pieces. For one user message this gives the tokens of the CLI's
// `asm-llm -p TEXT`. Message contents are text, so a special token's text in
// a message is never that token.
//
// What each kind does with the messages follows the published templates:
// Llama trims every content and puts the first system message into the
// system header (3.1+; the date is the template's default, as the engine
// writes it); DeepSeek-R1 puts the system messages (joined by a blank line)
// right after the start and drops the reasoning (up to the last </think>)
// from earlier assistant messages; ChatML writes every message as it is,
// Qwen2.5 and SmolLM2 with their default system message when the first is
// not one; Granite writes the first system message, or its default one, then
// every other message as it is, each followed by <|end_of_text|> and a space
// (Granite 3.0 / 3.1, no tools or documents); Phi-4-mini writes every
// message as <|role|>content<|end|>, no newlines and no default system
// message; Gemma 4 writes <|turn>role\ncontent<turn|>\n with the role
// "model" for an assistant, every content trimmed, an assistant's without
// its thought channels (<|channel>...<channel|>), and assistant messages in
// a row as one turn (no tools, thinking off); gpt-oss (harmony) writes its
// system message (the date, the reasoning effort), a first system or
// developer message as the developer message's instructions, then
// <|start|>role<|message|>content<|end|> for user messages and an
// assistant's answer as <|start|>assistant<|channel|>final<|message|>...<|end|>
// without its reasoning (no tools; other roles are left out, as the
// template leaves later system messages out).
//
// Mistral's vocabulary is SentencePiece. llama.cpp tokenizes the rendered
// template with the special tokens split off and a space in front of every
// piece of text between them, and the engine encodes a TEXT segment as it
// is, so that space is written here: "[INST]", "  " + content + " ",
// "[/INST]", " " + answer, "</s>" (an empty answer: no text). Its template
// takes user and assistant messages only, alternating from a user message
// (messagesError), and a reply's first piece starts with that space, which
// the server drops (TrimsReplySpace) as llama.cpp's detokenizer does.

import (
	"fmt"
	"os"
	"strings"
	"time"
	"unicode"
)

const (
	tplLlama31   = 1
	tplLlama30   = 2
	tplR1        = 3
	tplR1Think   = 4
	tplQwen25    = 5
	tplChatML    = 6
	tplMistral   = 7
	tplSmolLM    = 8
	tplGranite   = 9
	tplPhi4      = 10
	tplGemma4    = 11
	tplGemma4N   = 12
	tplGptOss    = 13
	tplGranite4  = 14 // Granite 4.0: its default system message, a newline after <|end_of_text|>
	tplGranite41 = 15 // Granite 4.1: the same turns, no default system message
	tplChatMLTh  = 16 // ChatML, an empty system turn, <think></think> opening a reply (Granite 4.2)
	tplChatMLBos = 17 // 16 after the BOS <s> (Nemotron 3)
)

const (
	llama31SystemText  = "\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"
	qwen25SystemText   = "system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
	smolSystemText     = "system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
	graniteSystemText  = "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."
	granite4SystemText = "You are a helpful assistant. Please ensure responses are professional, accurate, and safe."
)

// archIDs: how many special-token ids READY carries for each kind.
var archIDs = map[uint32]int{tplLlama31: 4, tplLlama30: 4, tplR1: 4, tplR1Think: 5, tplQwen25: 2, tplChatML: 2,
	tplMistral: 4, tplSmolLM: 2, tplGranite: 3, tplPhi4: 4, tplGemma4: 5, tplGemma4N: 3, tplGptOss: 4,
	tplGranite4: 3, tplGranite41: 3, tplChatMLTh: 4, tplChatMLBos: 5}

// archZero: the one id of a kind that may be 0, a token's id and not the
// padding (Granite's <|end_of_text|>).
var archZero = map[uint32]int{tplGranite: 2}

// ArchTemplate is the chat template of a Llama 3.x / Qwen2 GGUF file, from
// the engine's READY frame.
type ArchTemplate struct {
	Kind uint32
	IDs  [6]uint32
	// Effort: gpt-oss's reasoning effort in its system message (low, medium,
	// high; "" is medium, the template's default)
	Effort string
}

// Known: the server can render this kind.
func (t *ArchTemplate) Known() bool { _, ok := archIDs[t.Kind]; return ok }

// check: a known kind has exactly its ids, each a token of the vocabulary.
// An unknown kind is accepted here (a newer engine); requests then fail.
func (t *ArchTemplate) check(vocab uint32) error {
	n, ok := archIDs[t.Kind]
	if !ok {
		return nil
	}
	z, zok := archZero[t.Kind]
	for i, id := range t.IDs {
		zero := i >= n || (zok && i == z)
		if (id == 0 && !zero) || (i >= n && id != 0) || (vocab != 0 && id >= vocab) {
			return fmt.Errorf("READY template kind %d with ids %v", t.Kind, t.IDs)
		}
	}
	return nil
}

// EndTexts: the texts of the tokens that end a reply (the engine stops at
// them and does not send them).
func (t *ArchTemplate) EndTexts() []string {
	switch t.Kind {
	case tplLlama31, tplLlama30:
		return []string{"<|eot_id|>", "<|end_of_text|>"}
	case tplR1, tplR1Think:
		return []string{"<｜end▁of▁sentence｜>"}
	case tplMistral:
		return []string{"</s>"}
	case tplGranite, tplGranite4, tplGranite41:
		return []string{"<|end_of_text|>"}
	case tplChatMLTh, tplChatMLBos:
		return []string{"<|im_end|>"}
	case tplPhi4:
		return []string{"<|end|>", "<|endoftext|>"}
	case tplGemma4, tplGemma4N:
		return []string{"<turn|>", "<eos>"}
	case tplGptOss:
		return []string{"<|return|>", "<|call|>"}
	}
	return []string{"<|im_end|>", "<|endoftext|>"}
}

// TrimsReplySpace: the first piece of a reply starts with the space
// SentencePiece writes in front of a piece of text (Mistral); it is dropped.
func (t *ArchTemplate) TrimsReplySpace() bool { return t.Kind == tplMistral }

// ReplyLead: the text in front of a reply's own text when it is written as
// a TEXT segment after the generation prompt (/v1/decide's options).
func (t *ArchTemplate) ReplyLead() string {
	if t.Kind == tplMistral {
		return " "
	}
	return ""
}

// messagesError: the messages the template takes. Mistral's raises an
// exception for any role but user and assistant, and unless they alternate
// from a user message.
func (t *ArchTemplate) messagesError(msgs []Message) string {
	if t.Kind != tplMistral {
		return ""
	}
	for i, m := range msgs {
		if m.Role != "user" && m.Role != "assistant" {
			return "this model's chat template takes only user and assistant messages"
		}
		if (m.Role == "user") != (i%2 == 0) {
			return "this model's chat template needs user and assistant messages in turn, from a user message"
		}
	}
	return ""
}

// segBuilder collects token ids and text pieces into segments.
type segBuilder struct {
	segs []Segment
	toks []uint32
}

func (b *segBuilder) tok(ids ...uint32) { b.toks = append(b.toks, ids...) }

func (b *segBuilder) text(s string) {
	if s == "" {
		return
	}
	b.flush()
	b.segs = append(b.segs, Segment{Kind: segText, Text: []byte(s)})
}

func (b *segBuilder) flush() {
	if len(b.toks) > 0 {
		b.segs = append(b.segs, Segment{Kind: segTokens, Tokens: b.toks})
		b.toks = nil
	}
}

func (b *segBuilder) done() []Segment {
	b.flush()
	return b.segs
}

// render writes the messages; with openLast the last one (a user message) is
// left open: nothing closes it, so more text can follow in the same turn.
func (t *ArchTemplate) render(b *segBuilder, msgs []Message, openLast bool) {
	id := t.IDs
	switch t.Kind {
	case tplLlama31, tplLlama30:
		bos, sh, eh, eot := id[0], id[1], id[2], id[3]
		b.tok(bos)
		if t.Kind == tplLlama31 {
			sys := ""
			if len(msgs) > 0 && msgs[0].Role == "system" {
				sys, msgs = strings.TrimSpace(msgs[0].Content), msgs[1:]
			}
			b.tok(sh)
			b.text("system")
			b.tok(eh)
			b.text(llama31SystemText)
			b.text(sys)
			b.tok(eot)
		}
		for i, m := range msgs {
			b.tok(sh)
			b.text(m.Role)
			b.tok(eh)
			b.text("\n\n")
			if openLast && i == len(msgs)-1 {
				b.text(strings.TrimLeftFunc(m.Content, unicode.IsSpace))
				break
			}
			b.text(strings.TrimSpace(m.Content))
			b.tok(eot)
		}
	case tplR1, tplR1Think:
		bos, user, asst, eos := id[0], id[1], id[2], id[3]
		if t.Kind == tplR1Think {
			eos = id[4]
		}
		b.tok(bos)
		var sys []string
		for _, m := range msgs {
			if m.Role == "system" {
				sys = append(sys, m.Content)
			}
		}
		b.text(strings.Join(sys, "\n\n"))
		for _, m := range msgs {
			switch m.Role {
			case "user":
				b.tok(user)
				b.text(m.Content)
			case "assistant":
				c := m.Content
				if j := strings.LastIndex(c, "</think>"); j >= 0 {
					c = c[j+len("</think>"):]
				}
				b.tok(asst)
				b.text(c)
				b.tok(eos)
			}
		}
	case tplMistral:
		bos, inst, einst, eos := id[0], id[1], id[2], id[3]
		b.tok(bos)
		for i, m := range msgs {
			if m.Role == "assistant" {
				if m.Content != "" {
					b.text(" " + m.Content)
				}
				if openLast && i == len(msgs)-1 {
					break
				}
				b.tok(eos)
				continue
			}
			b.tok(inst)
			if openLast && i == len(msgs)-1 {
				b.text("  " + m.Content)
				break
			}
			b.text("  " + m.Content + " ")
			b.tok(einst)
		}
	case tplGranite:
		sor, eor, eot := id[0], id[1], id[2]
		sys := graniteSystemText
		if len(msgs) > 0 && msgs[0].Role == "system" {
			sys, msgs = msgs[0].Content, msgs[1:]
		}
		b.tok(sor)
		b.text("system")
		b.tok(eor)
		b.text(sys)
		b.tok(eot)
		b.text(" ")
		for i, m := range msgs {
			b.tok(sor)
			b.text(m.Role)
			b.tok(eor)
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(eot)
			b.text(" ")
		}
	case tplGranite4, tplGranite41:
		sor, eor, eot := id[0], id[1], id[2]
		sys, have := granite4SystemText, t.Kind == tplGranite4
		if len(msgs) > 0 && msgs[0].Role == "system" {
			sys, have, msgs = msgs[0].Content, true, msgs[1:]
		}
		if have {
			b.tok(sor)
			b.text("system")
			b.tok(eor)
			b.text(sys)
			b.tok(eot)
			b.text("\n")
		}
		for i, m := range msgs {
			b.tok(sor)
			b.text(m.Role)
			b.tok(eor)
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(eot)
			b.text("\n")
		}
	case tplChatMLTh, tplChatMLBos:
		c16 := id[:]
		if t.Kind == tplChatMLBos { // the BOS, then template 16's ids
			b.tok(c16[0])
			c16 = c16[1:]
		}
		ims, ime, th, eth := c16[0], c16[1], c16[2], c16[3]
		sys := ""
		if len(msgs) > 0 && msgs[0].Role == "system" {
			sys, msgs = msgs[0].Content, msgs[1:]
		}
		b.tok(ims)
		b.text("system\n" + sys)
		b.tok(ime)
		b.text("\n")
		for i, m := range msgs {
			b.tok(ims)
			b.text(m.Role + "\n")
			c := m.Content
			if m.Role == "assistant" {
				if j := strings.LastIndex(c, "</think>"); j >= 0 {
					c = c[j+len("</think>"):]
				}
				b.tok(th, eth)
				c = strings.TrimSpace(c)
			}
			b.text(c)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(ime)
			b.text("\n")
		}
	case tplPhi4:
		role := map[string]uint32{"user": id[0], "assistant": id[2], "system": id[3]}
		for i, m := range msgs {
			b.tok(role[m.Role])
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(id[1])
		}
	case tplGemma4, tplGemma4N:
		bos, turn, eot := id[0], id[1], id[2]
		b.tok(bos)
		for i, m := range msgs {
			role, c := m.Role, strings.TrimSpace(m.Content)
			if role == "assistant" {
				role, c = "model", gemmaStripThought(m.Content)
			}
			if i == 0 || role != "model" || msgs[i-1].Role != "assistant" {
				b.tok(turn)
				b.text(role + "\n")
			}
			if openLast && i == len(msgs)-1 {
				b.text(strings.TrimLeftFunc(m.Content, unicode.IsSpace))
				break
			}
			b.text(c)
			if i+1 < len(msgs) && role == "model" && msgs[i+1].Role == "assistant" {
				continue
			}
			b.tok(eot)
			b.text("\n")
		}
	case tplGptOss:
		start, msg, end, ch := id[0], id[1], id[2], id[3]
		b.tok(start)
		b.text("system")
		b.tok(msg)
		b.text(harmonySystem(harmonyDate(), t.Effort))
		b.tok(end)
		if len(msgs) > 0 && (msgs[0].Role == "system" || msgs[0].Role == "developer") {
			if c := msgs[0].Content; c != "" {
				b.tok(start)
				b.text("developer")
				b.tok(msg)
				b.text("# Instructions\n\n" + c + "\n\n")
				b.tok(end)
			}
			msgs = msgs[1:]
		}
		for i, m := range msgs {
			last := openLast && i == len(msgs)-1
			switch m.Role {
			case "user":
				b.tok(start)
				b.text("user")
				b.tok(msg)
				b.text(m.Content)
			case "assistant":
				b.tok(start)
				b.text("assistant")
				b.tok(ch)
				b.text("final")
				b.tok(msg)
				b.text(stripThink(m.Content))
			default:
				continue
			}
			if !last {
				b.tok(end)
			}
		}
	default: // ChatML
		ims, ime := id[0], id[1]
		if (t.Kind == tplQwen25 || t.Kind == tplSmolLM) && (len(msgs) == 0 || msgs[0].Role != "system") {
			b.tok(ims)
			if t.Kind == tplSmolLM {
				b.text(smolSystemText)
			} else {
				b.text(qwen25SystemText)
			}
			b.tok(ime)
			b.text("\n")
		}
		for i, m := range msgs {
			b.tok(ims)
			b.text(m.Role + "\n")
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(ime)
			b.text("\n")
		}
	}
}

// closeUser ends an open user turn (render with openLast).
func (t *ArchTemplate) closeUser(b *segBuilder) {
	switch t.Kind {
	case tplLlama31, tplLlama30:
		b.tok(t.IDs[3])
	case tplQwen25, tplChatML, tplSmolLM:
		b.tok(t.IDs[1])
		b.text("\n")
	case tplMistral:
		b.text(" ")
		b.tok(t.IDs[2])
	case tplGranite:
		b.tok(t.IDs[2])
		b.text(" ")
	case tplGranite4, tplGranite41:
		b.tok(t.IDs[2])
		b.text("\n")
	case tplChatMLTh:
		b.tok(t.IDs[1])
		b.text("\n")
	case tplChatMLBos:
		b.tok(t.IDs[2])
		b.text("\n")
	case tplPhi4:
		b.tok(t.IDs[1])
	case tplGemma4, tplGemma4N:
		b.tok(t.IDs[2])
		b.text("\n")
	case tplGptOss:
		b.tok(t.IDs[2])
	}
}

// generationPrompt starts the assistant's reply.
func (t *ArchTemplate) generationPrompt(b *segBuilder) {
	switch t.Kind {
	case tplLlama31, tplLlama30:
		b.tok(t.IDs[1])
		b.text("assistant")
		b.tok(t.IDs[2])
		b.text("\n\n")
	case tplR1:
		b.tok(t.IDs[2])
	case tplR1Think:
		b.tok(t.IDs[2], t.IDs[3])
		b.text("\n")
	case tplMistral: // the user turn's [/INST] starts the reply
	case tplGranite, tplGranite4, tplGranite41:
		b.tok(t.IDs[0])
		b.text("assistant")
		b.tok(t.IDs[1])
	case tplChatMLTh:
		b.tok(t.IDs[0])
		b.text("assistant\n")
		b.tok(t.IDs[2], t.IDs[3])
	case tplChatMLBos:
		b.tok(t.IDs[1])
		b.text("assistant\n")
		b.tok(t.IDs[3], t.IDs[4])
	case tplPhi4:
		b.tok(t.IDs[2])
	case tplGemma4, tplGemma4N:
		b.tok(t.IDs[1])
		b.text("model\n")
		if t.Kind == tplGemma4 {
			b.tok(t.IDs[3])
			b.text("thought\n")
			b.tok(t.IDs[4])
		}
	case tplGptOss:
		b.tok(t.IDs[0])
		b.text("assistant")
	default:
		b.tok(t.IDs[0])
		b.text("assistant\n")
	}
}

// Prompt renders a whole conversation and the generation prompt.
func (t *ArchTemplate) Prompt(msgs []Message) []Segment {
	var b segBuilder
	t.render(&b, msgs, false)
	t.generationPrompt(&b)
	return b.done()
}

// OpenPrompt renders the messages with the last (user) message left open,
// and the segments that close it and start the reply.
func (t *ArchTemplate) OpenPrompt(msgs []Message) (prefix, reply []Segment) {
	var b, r segBuilder
	t.render(&b, msgs, true)
	t.closeUser(&r)
	t.generationPrompt(&r)
	return b.done(), r.done()
}

// gemmaStripThought: an assistant message without its thought channels, as
// Gemma 4's template writes earlier answers (strip_thinking): of each piece
// up to a <channel|>, the text before its <|channel>; then trimmed.
func gemmaStripThought(s string) string {
	var r strings.Builder
	for _, part := range strings.Split(s, "<channel|>") {
		if j := strings.Index(part, "<|channel>"); j >= 0 {
			part = part[:j]
		}
		r.WriteString(part)
	}
	return strings.TrimSpace(r.String())
}

// harmonySystem: gpt-oss's system message as its template writes it with no
// tools (model identity, knowledge cutoff, today's date, the reasoning
// effort, the channels).
func harmonySystem(date, effort string) string {
	if effort == "" {
		effort = "medium"
	}
	return "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: " +
		date + "\n\nReasoning: " + effort +
		"\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message."
}

// harmonyDate: today's date in UTC as the template's strftime_now("%Y-%m-%d"),
// or TIE_DATE when it holds a date of that shape (the engine's CLI reads the
// same variable).
func harmonyDate() string {
	if d := os.Getenv("TIE_DATE"); len(d) == 10 {
		return d
	}
	return time.Now().UTC().Format("2006-01-02")
}

// replyFilter turns a reply's tokens into the text the client gets.
type replyFilter interface {
	cut(id uint32, b []byte) []byte
}

// NewFilter: the reply filter of the template, or nil (the text as it is).
// gpt-oss: harmonyFilter.
func (t *ArchTemplate) NewFilter(think bool) replyFilter {
	if t.Kind != tplGptOss {
		return nil
	}
	return &harmonyFilter{start: t.IDs[0], msg: t.IDs[1], end: t.IDs[2], ch: t.IDs[3], think: think}
}

// harmonyFilter: a gpt-oss reply is messages, <|channel|>NAME<|message|>TEXT
// <|end|><|start|>assistant...; the client gets the text of the final channel
// and, with thinking on (think / enable_thinking), the other channels' text
// too, each between "<think>\n" and "\n</think>\n\n" (the shape of a Qwen3
// reply with thinking). Control tokens are never written. The engine's CLI
// does the same (main go_emit).
type harmonyFilter struct {
	start, msg, end, ch uint32
	think               bool
	state               int // 0 outside a message, 1 after <|channel|>, 2 writing, 3 not writing
	fin                 int // the channel: 2 its name not seen yet, 1 final, 0 another
}

func (f *harmonyFilter) cut(id uint32, b []byte) []byte {
	switch id {
	case f.ch:
		f.state, f.fin = 1, 2
		return nil
	case f.msg:
		if f.state != 1 {
			return nil
		}
		if f.fin == 1 {
			f.state = 2
			return nil
		}
		if f.think {
			f.state = 2
			return []byte("<think>\n")
		}
		f.state = 3
		return nil
	case f.end, f.start:
		var out []byte
		if f.state == 2 && f.fin != 1 {
			out = []byte("\n</think>\n\n")
		}
		f.state = 0
		return out
	}
	switch f.state {
	case 1:
		if f.fin == 2 {
			f.fin = 0
			if string(b) == "final" {
				f.fin = 1
			}
		}
		return nil
	case 2:
		return b
	}
	return nil
}
