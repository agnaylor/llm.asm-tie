package main

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"reflect"
	"testing"
)

func TestTemplateSingleUserMatchesCLI(t *testing.T) {
	// tok_build_chat_prompt(raw=0, think=0): im_start user \n TEXT im_end \n
	// im_start assistant \n <think> \n\n </think> \n\n
	got := BuildPrompt([]Message{{"user", "Hello!"}}, false)
	want := []Segment{
		{Kind: segTokens, Tokens: []uint32{tokImStart, tokUser, tokNL}},
		{Kind: segText, Text: []byte("Hello!")},
		{Kind: segTokens, Tokens: []uint32{tokImEnd, tokNL, tokImStart, tokAssistant, tokNL,
			tokThinkStart, tokNL2, tokThinkEnd, tokNL2}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v\nwant %+v", got, want)
	}
	got = BuildPrompt([]Message{{"user", "Hello!"}}, true)
	if n := len(got[2].Tokens); n != 5 || got[2].Tokens[4] != tokNL {
		t.Fatalf("think: tail %v", got[2].Tokens)
	}
}

func TestTemplateMultiTurn(t *testing.T) {
	msgs := []Message{
		{"system", "Be brief."},
		{"user", "Hi"},
		{"assistant", "<think>\nreasoning\n</think>\n\nHello."},
		{"user", ""},
	}
	got := BuildPrompt(msgs, false)
	want := []Segment{
		{Kind: segTokens, Tokens: []uint32{tokImStart, tokSystem, tokNL}},
		{Kind: segText, Text: []byte("Be brief.")},
		{Kind: segTokens, Tokens: []uint32{tokImEnd, tokNL, tokImStart, tokUser, tokNL}},
		{Kind: segText, Text: []byte("Hi")},
		{Kind: segTokens, Tokens: []uint32{tokImEnd, tokNL, tokImStart, tokAssistant, tokNL}},
		{Kind: segText, Text: []byte("Hello.")},
		// empty user content: no text segment
		{Kind: segTokens, Tokens: []uint32{tokImEnd, tokNL, tokImStart, tokUser, tokNL, tokImEnd, tokNL,
			tokImStart, tokAssistant, tokNL, tokThinkStart, tokNL2, tokThinkEnd, tokNL2}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v\nwant %+v", got, want)
	}
}

// A v3 model whose template opens no think block (Qwen3-Next, READY's last
// u32 2): the generation prompt is the assistant header, thinking on or off.
func TestTemplateNoThink(t *testing.T) {
	ready := make([]byte, 76)
	for i, v := range []uint32{1, 151936, 4096, 8192, 8192, 151645, 151643, 4, 4,
		151644, 151645, 151667, 151668, 872, 77091, 198, 271, 151669, 2} {
		binary.LittleEndian.PutUint32(ready[4*i:], v)
	}
	info, err := parseReady(ready)
	if err != nil || info.Tmpl == nil || !info.Tmpl.NoThink || info.Tmpl.ThinkNL {
		t.Fatalf("parseReady: %+v %v", info, err)
	}
	for _, think := range []bool{false, true} {
		got := BuildPromptFor(info, []Message{{"user", "Hello!"}}, think)
		want := []Segment{
			{Kind: segTokens, Tokens: []uint32{151644, 872, 198}},
			{Kind: segText, Text: []byte("Hello!")},
			{Kind: segTokens, Tokens: []uint32{151645, 198, 151644, 77091, 198}},
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("think %v: got %+v\nwant %+v", think, got, want)
		}
	}
}

// A v3 model (Qwen3.5): ids from the READY frame, "system" as text, and
// thinking appends <think> \n.
func TestTemplateV3(t *testing.T) {
	ready := make([]byte, 76)
	for i, v := range []uint32{1, 248320, 4096, 8192, 8192, 248046, 248044, 4, 4,
		248045, 248046, 248068, 248069, 846, 74455, 198, 271, 248077, 1} {
		binary.LittleEndian.PutUint32(ready[4*i:], v)
	}
	info, err := parseReady(ready)
	if err != nil || info.Tmpl == nil || info.Tmpl.Limit != 248077 || !info.Tmpl.ThinkNL || info.EOS1 != 248046 {
		t.Fatalf("parseReady: %+v %v", info, err)
	}
	got := BuildPromptFor(info, []Message{{"user", "Hello!"}}, false)
	want := []Segment{
		{Kind: segTokens, Tokens: []uint32{248045, 846, 198}},
		{Kind: segText, Text: []byte("Hello!")},
		{Kind: segTokens, Tokens: []uint32{248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v\nwant %+v", got, want)
	}
	got = BuildPromptFor(info, []Message{{"system", "Be brief."}, {"user", "Hi"}}, true)
	want = []Segment{
		{Kind: segTokens, Tokens: []uint32{248045}},
		{Kind: segText, Text: []byte("system")},
		{Kind: segTokens, Tokens: []uint32{198}},
		{Kind: segText, Text: []byte("Be brief.")},
		{Kind: segTokens, Tokens: []uint32{248046, 198, 248045, 846, 198}},
		{Kind: segText, Text: []byte("Hi")},
		{Kind: segTokens, Tokens: []uint32{248046, 198, 248045, 74455, 198, 248068, 198}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v\nwant %+v", got, want)
	}
	// a 36-byte READY (v1 / v2 model): the Qwen3 template
	info, err = parseReady(ready[:36])
	if err != nil || info.Tmpl != nil {
		t.Fatalf("parseReady 36: %+v %v", info, err)
	}
	if !reflect.DeepEqual(BuildPromptFor(info, []Message{{"user", "x"}}, false), BuildPrompt([]Message{{"user", "x"}}, false)) {
		t.Fatal("36-byte READY does not give the Qwen3 template")
	}
	if _, err = parseReady(ready[:44]); err == nil {
		t.Fatal("44-byte READY with a bad slot count accepted")
	}
	// features: one u32 after the slots
	r44 := append(append([]byte{}, ready[:36]...), 4, 0, 0, 0, 1, 0, 0, 0)
	if info, err = parseReady(r44); err != nil || info.Slots != 4 || info.Tmpl != nil || !info.ScoresInSlot() {
		t.Fatalf("parseReady 44: %+v %v", info, err)
	}
	r84 := append(append([]byte{}, ready...), 4, 0, 0, 0, 0xfe, 0, 0, 0)
	if info, err = parseReady(r84); err != nil || info.Slots != 4 || info.Tmpl == nil || info.ScoresInSlot() {
		t.Fatalf("parseReady 84: %+v %v", info, err)
	}
	r44[36] = 1 // one slot: nothing to run beside
	if info, err = parseReady(r44); err != nil || info.ScoresInSlot() {
		t.Fatalf("parseReady 44, one slot: %+v %v", info, err)
	}
	// --slots: one u32 more
	r40 := append(append([]byte{}, ready[:36]...), 4, 0, 0, 0)
	if info, err = parseReady(r40); err != nil || info.Slots != 4 || info.Tmpl != nil {
		t.Fatalf("parseReady 40: %+v %v", info, err)
	}
	r80 := append(append([]byte{}, ready...), 1, 0, 0, 0)
	if info, err = parseReady(r80); err != nil || info.Slots != 1 || info.Tmpl == nil {
		t.Fatalf("parseReady 80: %+v %v", info, err)
	}
	if info, err = parseReady(ready[:36]); err != nil || info.Slots != 1 {
		t.Fatalf("parseReady 36 slots: %+v %v", info, err)
	}
	if _, err = parseReady(append(append([]byte{}, ready[:36]...), 0, 0, 0, 0)); err == nil {
		t.Fatal("READY with 0 slots accepted")
	}
}

func TestStripThink(t *testing.T) {
	for in, want := range map[string]string{
		"plain":                         "plain",
		"<think>x</think>\n\nanswer":    "answer",
		"a</think>b</think>\nc":         "c",
		"no close <think> tag":          "no close <think> tag",
		"<think>\n\n</think>\n\n":       "",
		"keep\n</think>\n\n  spaces ok": "  spaces ok",
	} {
		if got := stripThink(in); got != want {
			t.Errorf("stripThink(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestEncodeLayout(t *testing.T) {
	r := GenRequest{
		Segments:  []Segment{{Kind: segTokens, Tokens: []uint32{1, 151644}}, {Kind: segText, Text: []byte("hé")}},
		MaxTokens: 64, Temperature: 0.5, TopP: 0.9, Seed: 0x0102030405060708, UseSeed: true, Reset: true, Think: true,
	}
	b, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	le := binary.LittleEndian
	payload := 32 + 8 + 8 + 8 + 3
	if len(b) != 8+payload || le.Uint32(b) != uint32(payload) || b[4] != 1 || b[5] != frameGenerate || b[6] != 0 || b[7] != 0 {
		t.Fatalf("header % x (len %d)", b[:8], len(b))
	}
	p := b[8:]
	if le.Uint32(p[0:]) != flagReset|flagThink|flagSeed || le.Uint32(p[4:]) != 64 ||
		math.Float32frombits(le.Uint32(p[8:])) != 0.5 || math.Float32frombits(le.Uint32(p[12:])) != 0.9 ||
		le.Uint64(p[16:]) != 0x0102030405060708 || le.Uint32(p[24:]) != 2 || le.Uint32(p[28:]) != 0 {
		t.Fatalf("fixed part % x", p[:32])
	}
	seg := p[32:]
	if le.Uint32(seg[0:]) != segTokens || le.Uint32(seg[4:]) != 2 || le.Uint32(seg[8:]) != 1 || le.Uint32(seg[12:]) != 151644 {
		t.Fatalf("token segment % x", seg[:16])
	}
	seg = seg[16:]
	if le.Uint32(seg[0:]) != segText || le.Uint32(seg[4:]) != 3 || string(seg[8:]) != "hé" {
		t.Fatalf("text segment % x", seg)
	}
}

func TestEncodeLimits(t *testing.T) {
	if _, err := (&GenRequest{}).Encode(); err == nil {
		t.Error("no segments accepted")
	}
	big := GenRequest{Segments: []Segment{{Kind: segText, Text: make([]byte, maxRequestPayload-40)}}}
	if b, err := big.Encode(); err != nil || len(b) != 8+maxRequestPayload {
		t.Errorf("max payload: len %d err %v", len(b), err)
	}
	big.Segments[0].Text = make([]byte, maxRequestPayload-39)
	if _, err := big.Encode(); err != errPayloadTooLarge {
		t.Errorf("oversized: %v", err)
	}
	many := GenRequest{Segments: make([]Segment, maxSegments+1)}
	if _, err := many.Encode(); err == nil {
		t.Error("too many segments accepted")
	}
}

func frameBytes(typ byte, payload []byte) []byte {
	return append(appendFrameHeader(nil, typ, len(payload)), payload...)
}

func TestReadFrameValidation(t *testing.T) {
	good := frameBytes(frameDone, make([]byte, 40))
	if f, err := readFrame(bytes.NewReader(good)); err != nil || f.typ != frameDone || len(f.payload) != 40 {
		t.Fatalf("good frame: %v %v", f, err)
	}
	if _, err := readFrame(bytes.NewReader(nil)); err != io.EOF {
		t.Errorf("empty: %v", err)
	}
	bad := append([]byte{}, good...)
	bad[4] = 2
	if _, err := readFrame(bytes.NewReader(bad)); err == nil {
		t.Error("bad version accepted")
	}
	slot := append([]byte{}, good...)
	slot[6], slot[7] = 3, 1
	if f, err := readFrame(bytes.NewReader(slot)); err != nil || f.slot != 259 {
		t.Errorf("slot field: %v %v", f.slot, err)
	}
	huge := appendFrameHeader(nil, frameToken, maxResponsePayload+1)
	if _, err := readFrame(bytes.NewReader(huge)); err == nil {
		t.Error("oversized frame accepted")
	}
	if _, err := readFrame(bytes.NewReader(good[:20])); err != io.ErrUnexpectedEOF {
		t.Errorf("truncated: %v", err)
	}
}

func TestParsers(t *testing.T) {
	le := binary.LittleEndian
	tok := le.AppendUint32(le.AppendUint32(nil, 42), 3)
	tok = append(tok, "abc"...)
	if id, b, err := parseToken(tok); err != nil || id != 42 || string(b) != "abc" {
		t.Errorf("token: %d %q %v", id, b, err)
	}
	if _, _, err := parseToken(tok[:10]); err == nil {
		t.Error("short token accepted")
	}
	e := le.AppendUint32(le.AppendUint32(nil, errPromptLen), 4)
	e = append(e, "long"...)
	if ee, err := parseError(e); err != nil || ee.Code != errPromptLen || ee.Msg != "long" || !ee.BadRequest() {
		t.Errorf("error: %+v %v", ee, err)
	}
	if _, err := parseError(e[:9]); err == nil {
		t.Error("short error accepted")
	}
	if _, err := parseDone(make([]byte, 39)); err == nil {
		t.Error("short done accepted")
	}
	ready := make([]byte, 36)
	le.PutUint32(ready, 1)
	if _, err := parseReady(ready); err != nil {
		t.Error(err)
	}
	le.PutUint32(ready, 2)
	if _, err := parseReady(ready); err == nil {
		t.Error("protocol 2 accepted")
	}
}
