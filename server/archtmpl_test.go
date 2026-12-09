package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

// Template ids as the engine reports them for real files (READY), per kind:
// Llama-3.2-1B-Instruct, Qwen2.5-0.5B-Instruct, Mistral-7B-Instruct-v0.3; the
// DeepSeek-R1-Distill-Qwen, SmolLM2-1.7B-Instruct, granite-3.1-2b-instruct and
// Phi-4-mini-instruct ids are those of their vocabularies; Gemma 4: those of
// gemma-4-12B-it; gpt-oss: those of gpt-oss-20b (<|return|>, <|call|> end a reply).
var testArch = map[uint32]struct {
	vocab, eos1, eos2 uint32
	ids               []uint32
}{
	tplLlama31: {128256, 128009, 128001, []uint32{128000, 128006, 128007, 128009}},
	tplLlama30: {128256, 128009, 128001, []uint32{128000, 128006, 128007, 128009}},
	tplR1:      {152064, 151643, 151643, []uint32{151646, 151644, 151645, 151643}},
	tplR1Think: {152064, 151643, 151643, []uint32{151646, 151644, 151645, 151648, 151643}},
	tplQwen25:  {151936, 151645, 151643, []uint32{151644, 151645}},
	tplChatML:  {151936, 151645, 151643, []uint32{151644, 151645}},
	tplMistral: {32768, 2, 2, []uint32{1, 3, 4, 2}},
	tplSmolLM:  {49152, 2, 0, []uint32{1, 2}},
	tplGranite: {49155, 0, 0, []uint32{49152, 49153, 0}},
	tplPhi4:    {200064, 200020, 199999, []uint32{200021, 200020, 200019, 200022}},
	tplGemma4:  {262144, 106, 1, []uint32{2, 105, 106, 100, 101}},
	tplGemma4N: {262144, 106, 1, []uint32{2, 105, 106}},
	tplGptOss:  {201088, 200002, 200012, []uint32{200006, 200008, 200007, 200005}},
	// Nemotron 3 Nano 4B: <s>, <|im_start|>, <|im_end|>, <think>, </think>
	tplChatMLBos: {131072, 11, 0, []uint32{1, 10, 11, 12, 13}},
}

// readyArch: the READY payload of a Llama / Qwen2 GGUF file (64 bytes, then
// the slots and features words when given).
func readyArch(kind uint32, extra ...uint32) []byte {
	a := testArch[kind]
	w := []uint32{1, a.vocab, 512, 8192, 8192, a.eos1, a.eos2, 2, 2, kind}
	ids := make([]uint32, 6)
	copy(ids, a.ids)
	w = append(append(w, ids...), extra...)
	var p []byte
	for _, v := range w {
		p = binary.LittleEndian.AppendUint32(p, v)
	}
	return p
}

// dumpSegs: token runs as [ids], texts quoted.
func dumpSegs(segs []Segment) string {
	var b strings.Builder
	for _, s := range segs {
		switch s.Kind {
		case segTokens:
			fmt.Fprint(&b, s.Tokens)
		case segText:
			fmt.Fprintf(&b, "%q", s.Text)
		default:
			fmt.Fprintf(&b, "<kind %d>", s.Kind)
		}
	}
	return b.String()
}

func TestParseReadyArch(t *testing.T) {
	for kind := range testArch {
		for _, extra := range [][]uint32{nil, {3}, {3, readyScoreInSlot}} {
			ri, err := parseReady(readyArch(kind, extra...))
			if err != nil {
				t.Fatalf("kind %d %v: %v", kind, extra, err)
			}
			if ri.Arch == nil || ri.Tmpl != nil || ri.Arch.Kind != kind || !ri.Arch.Known() {
				t.Fatalf("kind %d: %+v", kind, ri)
			}
			if ri.Slots != map[int]uint32{0: 1, 1: 3, 2: 3}[len(extra)] || (len(extra) == 2) != (ri.Features == readyScoreInSlot) {
				t.Fatalf("kind %d %v: slots %d features %d", kind, extra, ri.Slots, ri.Features)
			}
			if ri.EOS1 != testArch[kind].eos1 || ri.Vocab != testArch[kind].vocab {
				t.Fatalf("kind %d: %+v", kind, ri)
			}
		}
	}
	// a missing id, an extra id, an id past the vocabulary
	for _, mut := range []func([]byte){
		func(p []byte) { binary.LittleEndian.PutUint32(p[4*13:], 0) },
		func(p []byte) { binary.LittleEndian.PutUint32(p[4*15:], 7) },
		func(p []byte) { binary.LittleEndian.PutUint32(p[4*10:], 128256) },
	} {
		p := readyArch(tplLlama31)
		mut(p)
		if _, err := parseReady(p); err == nil {
			t.Fatalf("bad ids accepted: % x", p)
		}
	}
	// Granite: its <|end_of_text|> is token 0, which may stand third and
	// nowhere else
	for i, want := range map[int]bool{0: false, 1: false, 2: true} {
		p := readyArch(tplGranite)
		binary.LittleEndian.PutUint32(p[4*(10+i):], 0)
		if _, err := parseReady(p); (err == nil) != want {
			t.Fatalf("Granite id %d = 0: %v", i, err)
		}
	}
	p0 := readyArch(tplGranite)
	binary.LittleEndian.PutUint32(p0[4*13:], 5)
	if _, err := parseReady(p0); err == nil {
		t.Fatal("Granite with a fourth id accepted")
	}
	// a kind this server does not know: accepted, its requests fail
	p := readyArch(tplChatML)
	binary.LittleEndian.PutUint32(p[4*9:], 99)
	ri, err := parseReady(p)
	if err != nil || ri.Arch.Known() || templateError(ri) == nil {
		t.Fatalf("unknown kind: %+v %v", ri, err)
	}
	// Qwen3 and Qwen3.5 READY frames are read as before
	for _, n := range []int{36, 40, 44, 76, 80, 84} {
		q := make([]byte, n)
		binary.LittleEndian.PutUint32(q, 1)
		if n == 40 || n == 44 || n == 80 || n == 84 {
			binary.LittleEndian.PutUint32(q[map[int]int{40: 36, 44: 36, 80: 76, 84: 76}[n]:], 2)
		}
		ri, err := parseReady(q)
		if err != nil || ri.Arch != nil || (ri.Tmpl != nil) != (n >= 76) {
			t.Fatalf("%d bytes: %+v %v", n, ri, err)
		}
	}
}

var archMsgs = []Message{
	{"system", " Be brief. "},
	{"user", " Hi "},
	{"assistant", "<think>\nx\n</think>\n\nHello. "},
	{"user", "What is the capital of France?"},
}

// convFor: archMsgs, without the system message for a template that takes
// none (Mistral).
func convFor(kind uint32) []Message {
	if kind == tplMistral {
		return archMsgs[1:]
	}
	return archMsgs
}

func archInfo(kind uint32) ReadyInfo {
	ri, err := parseReady(readyArch(kind))
	if err != nil {
		panic(err)
	}
	return ri
}

// One user message: the sequences of aarch64/arch.s (what the CLI's -p
// writes); the whole conversation as the published templates write it.
func TestArchTemplates(t *testing.T) {
	t.Setenv("TIE_DATE", "2026-12-08")
	user := []Message{{"user", "What is the capital of France?"}}
	const hsys = `[200006]"system"[200008]"You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: ` +
		`2024-06\nCurrent date: 2026-12-08\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. ` +
		`Channel must be included for every message."[200007`
	const l31 = `[128000 128006]"system"[128007]"\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"`
	cases := []struct {
		kind      uint32
		one, conv string
	}{
		{tplLlama31,
			l31 + `[128009 128006]"user"[128007]"\n\n""What is the capital of France?"[128009 128006]"assistant"[128007]"\n\n"`,
			l31 + `"Be brief."[128009 128006]"user"[128007]"\n\n""Hi"[128009 128006]"assistant"[128007]"\n\n"` +
				`"<think>\nx\n</think>\n\nHello."[128009 128006]"user"[128007]"\n\n""What is the capital of France?"` +
				`[128009 128006]"assistant"[128007]"\n\n"`},
		{tplLlama30,
			`[128000 128006]"user"[128007]"\n\n""What is the capital of France?"[128009 128006]"assistant"[128007]"\n\n"`,
			`[128000 128006]"system"[128007]"\n\n""Be brief."[128009 128006]"user"[128007]"\n\n""Hi"` +
				`[128009 128006]"assistant"[128007]"\n\n""<think>\nx\n</think>\n\nHello."[128009 128006]"user"[128007]"\n\n"` +
				`"What is the capital of France?"[128009 128006]"assistant"[128007]"\n\n"`},
		{tplR1,
			`[151646 151644]"What is the capital of France?"[151645]`,
			`[151646]" Be brief. "[151644]" Hi "[151645]"\n\nHello. "[151643 151644]"What is the capital of France?"[151645]`},
		{tplR1Think,
			`[151646 151644]"What is the capital of France?"[151645 151648]"\n"`,
			`[151646]" Be brief. "[151644]" Hi "[151645]"\n\nHello. "[151643 151644]"What is the capital of France?"[151645 151648]"\n"`},
		{tplQwen25,
			`[151644]"system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."[151645]"\n"` +
				`[151644]"user\n""What is the capital of France?"[151645]"\n"[151644]"assistant\n"`,
			`[151644]"system\n"" Be brief. "[151645]"\n"[151644]"user\n"" Hi "[151645]"\n"[151644]"assistant\n"` +
				`"<think>\nx\n</think>\n\nHello. "[151645]"\n"[151644]"user\n""What is the capital of France?"[151645]"\n"` +
				`[151644]"assistant\n"`},
		{tplChatML,
			`[151644]"user\n""What is the capital of France?"[151645]"\n"[151644]"assistant\n"`,
			`[151644]"system\n"" Be brief. "[151645]"\n"[151644]"user\n"" Hi "[151645]"\n"[151644]"assistant\n"` +
				`"<think>\nx\n</think>\n\nHello. "[151645]"\n"[151644]"user\n""What is the capital of France?"[151645]"\n"` +
				`[151644]"assistant\n"`},
		// Mistral: llama.cpp's space in front of each piece of text, in the text
		{tplMistral,
			`[1 3]"  What is the capital of France? "[4]`,
			`[1 3]"   Hi  "[4]" <think>\nx\n</think>\n\nHello. "[2 3]"  What is the capital of France? "[4]`},
		{tplSmolLM, `[1]"system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"[2]"\n"[1]"user\n""What is the capital of France?"[2]"\n"[1]"assistant\n"`, `[1]"system\n"" Be brief. "[2]"\n"[1]"user\n"" Hi "[2]"\n"[1]"assistant\n""<think>\nx\n</think>\n\nHello. "[2]"\n"[1]"user\n""What is the capital of France?"[2]"\n"[1]"assistant\n"`},
		{tplGranite, `[49152]"system"[49153]"Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."[0]" "[49152]"user"[49153]"What is the capital of France?"[0]" "[49152]"assistant"[49153]`, `[49152]"system"[49153]" Be brief. "[0]" "[49152]"user"[49153]" Hi "[0]" "[49152]"assistant"[49153]"<think>\nx\n</think>\n\nHello. "[0]" "[49152]"user"[49153]"What is the capital of France?"[0]" "[49152]"assistant"[49153]`},
		{tplPhi4,
			`[200021]"What is the capital of France?"[200020 200019]`,
			`[200022]" Be brief. "[200020 200021]" Hi "[200020 200019]"<think>\nx\n</think>\n\nHello. "` +
				`[200020 200021]"What is the capital of France?"[200020 200019]`},
		{tplGemma4,
			`[2 105]"user\n""What is the capital of France?"[106]"\n"[105]"model\n"[100]"thought\n"[101]`,
			`[2 105]"system\n""Be brief."[106]"\n"[105]"user\n""Hi"[106]"\n"[105]"model\n""<think>\nx\n</think>\n\nHello."` +
				`[106]"\n"[105]"user\n""What is the capital of France?"[106]"\n"[105]"model\n"[100]"thought\n"[101]`},
		{tplGemma4N,
			`[2 105]"user\n""What is the capital of France?"[106]"\n"[105]"model\n"`,
			`[2 105]"system\n""Be brief."[106]"\n"[105]"user\n""Hi"[106]"\n"[105]"model\n""<think>\nx\n</think>\n\nHello."` +
				`[106]"\n"[105]"user\n""What is the capital of France?"[106]"\n"[105]"model\n"`},
		// Nemotron 3: the BOS, an empty system turn, <think></think> opening every reply
		{tplChatMLBos,
			`[1 10]"system\n"[11]"\n"[10]"user\n""What is the capital of France?"[11]"\n"[10]"assistant\n"[12 13]`,
			`[1 10]"system\n Be brief. "[11]"\n"[10]"user\n"" Hi "[11]"\n"[10]"assistant\n"[12 13]"Hello."[11]"\n"` +
				`[10]"user\n""What is the capital of France?"[11]"\n"[10]"assistant\n"[12 13]`},
		// gpt-oss: a first system message as the developer message's instructions;
		// an answer in the final channel, without its reasoning
		{tplGptOss,
			hsys + ` 200006]"user"[200008]"What is the capital of France?"[200007 200006]"assistant"`,
			hsys + ` 200006]"developer"[200008]"# Instructions\n\n Be brief. \n\n"[200007 200006]"user"[200008]" Hi "` +
				`[200007 200006]"assistant"[200005]"final"[200008]"Hello. "[200007 200006]"user"[200008]` +
				`"What is the capital of France?"[200007 200006]"assistant"`},
	}
	for _, c := range cases {
		info := archInfo(c.kind)
		for _, think := range []bool{false, true} { // no thinking switch: the same either way
			if got := dumpSegs(BuildPromptFor(info, user, think)); got != c.one {
				t.Errorf("kind %d, one message:\n got %s\nwant %s", c.kind, got, c.one)
			}
			if got := dumpSegs(BuildPromptFor(info, convFor(c.kind), think)); got != c.conv {
				t.Errorf("kind %d, conversation:\n got %s\nwant %s", c.kind, got, c.conv)
			}
		}
		// /v1/decide: the last turn open, then closed and the reply started;
		// together the same as the whole prompt
		prefix, reply := openPrompt(info, user)
		want := c.one
		if c.kind == tplMistral { // the same text, the user's text open
			want = `[1 3]"  What is the capital of France?"" "[4]`
		}
		if got := dumpSegs(append(prefix, reply...)); got != want {
			t.Errorf("kind %d, open prompt:\n got %s\nwant %s", c.kind, got, want)
		}
	}
	// Mistral: an empty answer is no text
	if got := dumpSegs(BuildPromptFor(archInfo(tplMistral), []Message{{"user", "a"}, {"assistant", ""}, {"user", "b"}},
		false)); got != `[1 3]"  a "[4 2 3]"  b "[4]` {
		t.Errorf("Mistral, empty answer: %s", got)
	}
	// Gemma 4: an answer's thought channels dropped, assistant messages in a
	// row one turn (strip_thinking, continue_same_model_turn)
	if got := dumpSegs(BuildPromptFor(archInfo(tplGemma4N), []Message{{"user", "a"},
		{"assistant", "<|channel>thought\nhmm<channel|> b "}, {"assistant", "c"}, {"user", "d"}}, false)); got !=
		`[2 105]"user\n""a"[106]"\n"[105]"model\n""b""c"[106]"\n"[105]"user\n""d"[106]"\n"[105]"model\n"` {
		t.Errorf("Gemma 4, answers: %s", got)
	}
	// Qwen2.5, SmolLM2, Granite: a system message replaces the default one;
	// ChatML has none. DeepSeek-R1: every system message, joined by a blank
	// line. (SmolLM2 and Granite: as the files' jinja templates render them.)
	// Phi-4-mini: each where it stands.
	sys := []Message{{"system", "A"}, {"user", "B"}, {"system", "C"}, {"user", "D"}}
	for kind, want := range map[uint32]string{
		tplQwen25:  `[151644]"system\n""A"[151645]"\n"[151644]"user\n""B"[151645]"\n"[151644]"system\n""C"[151645]"\n"[151644]"user\n""D"[151645]"\n"[151644]"assistant\n"`,
		tplR1:      `[151646]"A\n\nC"[151644]"B"[151644]"D"[151645]`,
		tplSmolLM:  `[1]"system\n""A"[2]"\n"[1]"user\n""B"[2]"\n"[1]"system\n""C"[2]"\n"[1]"user\n""D"[2]"\n"[1]"assistant\n"`,
		tplGranite: `[49152]"system"[49153]"A"[0]" "[49152]"user"[49153]"B"[0]" "[49152]"system"[49153]"C"[0]" "[49152]"user"[49153]"D"[0]" "[49152]"assistant"[49153]`,
		tplPhi4:    `[200022]"A"[200020 200021]"B"[200020 200022]"C"[200020 200021]"D"[200020 200019]`,
		tplGemma4N: `[2 105]"system\n""A"[106]"\n"[105]"user\n""B"[106]"\n"[105]"system\n""C"[106]"\n"[105]"user\n""D"[106]"\n"[105]"model\n"`,
		tplLlama31: `[128000 128006]"system"[128007]"\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n""A"` +
			`[128009 128006]"user"[128007]"\n\n""B"[128009 128006]"system"[128007]"\n\n""C"[128009 128006]"user"[128007]"\n\n""D"` +
			`[128009 128006]"assistant"[128007]"\n\n"`,
	} {
		if got := dumpSegs(BuildPromptFor(archInfo(kind), sys, false)); got != want {
			t.Errorf("kind %d, system messages:\n got %s\nwant %s", kind, got, want)
		}
	}
}

// fakeArchWorker (FAKE_WORKER=arch:KIND:SLOTS): READY of a Llama / Qwen2 GGUF
// file; a GENERATE answers with the prompt it got (dumpSegs) as one token,
// then DONE with stop reason EOS, as the engine does at an end-of-turn id.
func fakeArchWorker(mode string) {
	le := binary.LittleEndian
	parts := strings.Split(mode, ":")
	kind, _ := strconv.Atoi(parts[1])
	slots, _ := strconv.Atoi(parts[2])
	out := bufio.NewWriter(os.Stdout)
	send := func(slot uint16, typ byte, p []byte) {
		out.Write(setSlot(frameBytes(typ, p), int(slot)))
		out.Flush()
	}
	var extra []uint32
	if slots > 1 {
		extra = append(extra, uint32(slots))
	}
	send(0, frameReady, readyArch(uint32(kind), extra...))
	r := bufio.NewReader(os.Stdin)
	for {
		var h [8]byte
		if _, err := io.ReadFull(r, h[:]); err != nil {
			return
		}
		p := make([]byte, le.Uint32(h[:]))
		if _, err := io.ReadFull(r, p); err != nil {
			return
		}
		slot := le.Uint16(h[6:])
		if h[5] != frameGenerate {
			continue
		}
		var segs []Segment
		for o, n := 32, le.Uint32(p[24:]); n > 0; n-- {
			k, ln := le.Uint32(p[o:]), int(le.Uint32(p[o+4:]))
			o += 8
			s := Segment{Kind: k}
			if k == segTokens {
				for i := 0; i < ln; i++ {
					s.Tokens = append(s.Tokens, le.Uint32(p[o+4*i:]))
				}
				o += 4 * ln
			} else {
				s.Text = append([]byte(nil), p[o:o+ln]...)
				o += ln
			}
			segs = append(segs, s)
		}
		text := dumpSegs(segs)
		if kind == tplGptOss { // the reply in its final channel (harmony)
			for _, tk := range []struct {
				id uint32
				b  string
			}{{200005, "<|channel|>"}, {43, "final"}, {200008, "<|message|>"}} {
				send(slot, frameToken, append(le.AppendUint32(le.AppendUint32(nil, tk.id), uint32(len(tk.b))), tk.b...))
			}
		}
		tok := le.AppendUint32(le.AppendUint32(nil, 42), uint32(len(text)))
		send(slot, frameToken, append(tok, text...))
		done := make([]byte, 40)
		le.PutUint32(done[0:], stopEOS)
		le.PutUint32(done[8:], 30)
		le.PutUint32(done[12:], 1)
		send(slot, frameDone, done)
	}
}

func newArchServer(t *testing.T, kind uint32, slots int, mod func(*Config)) *Supervisor {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("FAKE_WORKER", fmt.Sprintf("arch:%d:%d", kind, slots))
	s := NewSupervisor(SupervisorConfig{
		Argv: []string{exe, "-test.run=^$"}, StartupTimeout: 5 * time.Second, CancelTimeout: 2 * time.Second,
		StopTimeout: time.Second, BackoffMin: 50 * time.Millisecond, BackoffMax: 200 * time.Millisecond,
		StableAfter: time.Minute, Slots: slots,
	}, NewReaper(false), slog.New(slog.NewTextHandler(io.Discard, nil)))
	go s.Run()
	t.Cleanup(s.Stop)
	waitReady(t, s, true)
	return s
}

// Through the supervisor and the protocol: each kind's prompt reaches the
// engine as BuildPromptFor writes it, streaming and not, with and without
// slots; the reply ends with finish_reason stop; a stop that names the
// model's end of turn is accepted, any other refused.
func TestArchFakeEngine(t *testing.T) {
	t.Setenv("TIE_DATE", "2026-12-08")
	for kind := range testArch {
		var ms []map[string]string
		for _, m := range convFor(kind) {
			ms = append(ms, map[string]string{"role": m.Role, "content": m.Content})
		}
		body, _ := json.Marshal(map[string]any{"messages": ms, "max_tokens": 20})
		for _, slots := range []int{1, 2} {
			sup := newArchServer(t, kind, slots, nil)
			var eng Engine = sup
			if slots > 1 {
				eng = NewPool([]poolWorker{sup.View(0), sup.View(1)})
			}
			_, ts := newTestServer(t, eng, func(c *Config) { c.MaxBodyBytes = 1 << 16 })
			want := dumpSegs(BuildPromptFor(archInfo(kind), convFor(kind), false))

			resp, m := post(t, ts, string(body))
			if resp.StatusCode != 200 {
				t.Fatalf("kind %d: %d %v", kind, resp.StatusCode, m)
			}
			got, finish := chatContent(t, m)
			if got != want || finish != "stop" {
				t.Fatalf("kind %d slots %d: %q %s\nwant %s", kind, slots, finish, got, want)
			}

			sb := strings.Replace(string(body), `"max_tokens"`, `"stream":true,"max_tokens"`, 1)
			r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(sb))
			if err != nil {
				t.Fatal(err)
			}
			var text strings.Builder
			finish = ""
			for _, ev := range readSSE(t, r.Body) {
				var c struct {
					Choices []struct {
						Delta        map[string]string `json:"delta"`
						FinishReason *string           `json:"finish_reason"`
					} `json:"choices"`
				}
				if ev == "[DONE]" || json.Unmarshal([]byte(ev), &c) != nil || len(c.Choices) == 0 {
					continue
				}
				text.WriteString(c.Choices[0].Delta["content"])
				if c.Choices[0].FinishReason != nil {
					finish = *c.Choices[0].FinishReason
				}
			}
			r.Body.Close()
			if text.String() != want || finish != "stop" {
				t.Fatalf("kind %d slots %d stream: %q %s", kind, slots, finish, text.String())
			}

			ends := archInfo(kind).Arch.EndTexts()
			stop, _ := json.Marshal(ends)
			resp, m = post(t, ts, strings.Replace(string(body), `"max_tokens"`, `"stop":`+string(stop)+`,"max_tokens"`, 1))
			if resp.StatusCode != 200 {
				t.Fatalf("kind %d stop %s: %d %v", kind, stop, resp.StatusCode, m)
			}
			resp, m = post(t, ts, strings.Replace(string(body), `"max_tokens"`, `"stop":"\n","max_tokens"`, 1))
			if resp.StatusCode != 400 || errCode(m) != "unsupported_parameter" || !strings.Contains(m["error"].(map[string]any)["message"].(string), ends[0]) {
				t.Fatalf("kind %d stop newline: %d %v", kind, resp.StatusCode, m)
			}
		}
	}
}

// archEngine: the API fake (fakeEngine) with the READY of a GGUF file.
type archEngine struct {
	*fakeEngine
	info ReadyInfo
}

func (a archEngine) Info() ReadyInfo { return a.info }

// /v1/decide: the prompt in the file's template; an unknown template kind
// fails chat and decide requests with a server error.
func TestArchDecideAndUnknownKind(t *testing.T) {
	eng := archEngine{newFake(), archInfo(tplLlama31)}
	_, ts := newTestServer(t, eng, nil)
	resp, err := http.Post(ts.URL+"/v1/decide", "application/json", strings.NewReader(
		`{"messages":[{"role":"user","content":"The sky is green."}],"questions":[{"prompt":"Is it true?","options":["yes","no"]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("decide: %d", resp.StatusCode)
	}
	eng.mu.Lock()
	sr := eng.lastScore
	eng.mu.Unlock()
	got := dumpSegs(sr.Prefix)
	want := `[128000 128006]"system"[128007]"\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"` +
		`[128009 128006]"user"[128007]"\n\n""\"The sky is green."` +
		`"\"\n\nIs it true? Answer with exactly one word: yes or no."[128009 128006]"assistant"[128007]"\n\n"`
	if got != want || len(sr.Groups) != 1 || dumpSegs(sr.Groups[0].Cands[0]) != `"yes"` {
		t.Fatalf("decide prompt:\n got %s\nwant %s\ngroups %+v", got, want, sr.Groups)
	}

	info := archInfo(tplChatML)
	info.Arch.Kind = 99
	_, ts = newTestServer(t, archEngine{newFake("x"), info}, nil)
	r, m := post(t, ts, `{"messages":[{"role":"user","content":"hi"}]}`)
	if r.StatusCode != 500 || errCode(m) != "unsupported_template" {
		t.Fatalf("unknown kind: %d %v", r.StatusCode, m)
	}
}

// Mistral: messages its template refuses; the reply's leading space dropped,
// streaming and not, its logprobs tokens as the engine sent them; /v1/decide
// options with a space in front.
func TestArchMistral(t *testing.T) {
	eng := archEngine{newFake(" Paris", " is", "!"), archInfo(tplMistral)}
	_, ts := newTestServer(t, eng, nil)
	for _, msgs := range []string{
		`[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]`,
		`[{"role":"assistant","content":"Hi"},{"role":"user","content":"Hi"}]`,
		`[{"role":"user","content":"Hi"},{"role":"user","content":"Hi"}]`,
	} {
		r, m := post(t, ts, `{"messages":`+msgs+`}`)
		if r.StatusCode != 400 || errCode(m) != "invalid_value" {
			t.Fatalf("%s: %d %v", msgs, r.StatusCode, m)
		}
	}
	r, m := post(t, ts, `{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"},`+
		`{"role":"user","content":"Capital of France?"}],"logprobs":true}`)
	if r.StatusCode != 200 {
		t.Fatalf("chat: %d %v", r.StatusCode, m)
	}
	if got, _ := chatContent(t, m); got != "Paris is!" {
		t.Fatalf("content %q", got)
	}
	lp := m["choices"].([]any)[0].(map[string]any)["logprobs"].(map[string]any)["content"].([]any)
	if len(lp) != 3 || lp[0].(map[string]any)["token"] != " Paris" {
		t.Fatalf("logprobs %v", lp)
	}
	eng.mu.Lock()
	got := dumpSegs(eng.last.Segments)
	eng.mu.Unlock()
	if want := `[1 3]"  Hi "[4]" Hello"[2 3]"  Capital of France? "[4]`; got != want {
		t.Fatalf("prompt %s, want %s", got, want)
	}
	sr, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"messages":[{"role":"user","content":"Hi"}],"stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	for _, ev := range readSSE(t, sr.Body) {
		var c struct {
			Choices []struct {
				Delta map[string]string `json:"delta"`
			} `json:"choices"`
		}
		if ev != "[DONE]" && json.Unmarshal([]byte(ev), &c) == nil && len(c.Choices) > 0 {
			text.WriteString(c.Choices[0].Delta["content"])
		}
	}
	sr.Body.Close()
	if text.String() != "Paris is!" {
		t.Fatalf("stream content %q", text.String())
	}
	dr, err := http.Post(ts.URL+"/v1/decide", "application/json", strings.NewReader(
		`{"input":"The sky is green.","questions":[{"prompt":"Is it true?","type":"bool"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	dr.Body.Close()
	eng.mu.Lock()
	sc := eng.lastScore
	eng.mu.Unlock()
	if dr.StatusCode != 200 || len(sc.Groups) != 1 || dumpSegs(sc.Groups[0].Cands[0]) != `" yes"` ||
		dumpSegs(sc.Prefix) != `[1 3]"  \"The sky is green.""\"\n\nIs it true? Answer with exactly one word: yes or no."" "[4]` {
		t.Fatalf("decide: %d %s %+v", dr.StatusCode, dumpSegs(sc.Prefix), sc.Groups)
	}
}

// gpt-oss: the client gets the final channel's text; with thinking on, the
// other channels' text too, framed as a Qwen3 reply's thinking.
func TestHarmonyFilter(t *testing.T) {
	a := archInfo(tplGptOss).Arch
	const st, msg, end, ch = 200006, 200008, 200007, 200005
	toks := []struct {
		id uint32
		b  string
	}{{ch, "<|channel|>"}, {1, "analysis"}, {msg, "<|message|>"}, {2, "Let me"}, {3, " think."}, {end, "<|end|>"},
		{st, "<|start|>"}, {4, "assistant"}, {ch, "<|channel|>"}, {5, "final"}, {msg, "<|message|>"}, {6, "Paris"},
		{7, "."}}
	for _, c := range []struct {
		think bool
		want  string
	}{{false, "Paris."}, {true, "<think>\nLet me think.\n</think>\n\nParis."}} {
		f := a.NewFilter(c.think)
		var out []byte
		for _, tk := range toks {
			out = append(out, f.cut(tk.id, []byte(tk.b))...)
		}
		if string(out) != c.want {
			t.Errorf("think %v: %q, want %q", c.think, out, c.want)
		}
	}
	if archInfo(tplChatML).Arch.NewFilter(true) != nil {
		t.Error("ChatML: a filter")
	}
}
