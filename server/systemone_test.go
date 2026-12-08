package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

// Expected values written by scripts/kev/gen_go_testdata.py (Python's number
// formatting, the request rendering, numpy head arithmetic).
type kevTestData struct {
	Numbers [][2]string `json:"numbers"`
	Round4  [][2]any    `json:"round4"`
	Render  []struct {
		JSON json.RawMessage `json:"json"`
		Text string          `json:"text"`
	} `json:"render"`
	UserText [][2]string `json:"user_text"`
	Requests []struct {
		Request   json.RawMessage `json:"request"`
		State     string          `json:"state"`
		Questions []struct {
			ID, Type, Instr string
			Keys, Options   []string
		} `json:"questions"`
	} `json:"requests"`
	Head struct {
		File        string   `json:"file"`
		Dim         int      `json:"dim"`
		HeadDim     int      `json:"head_dim"`
		Temperature float64  `json:"temperature"`
		IDs         []uint32 `json:"ids"`
		Cases       []struct {
			Questions []struct {
				Hidden [][]float32     `json:"hidden"`
				Logits []float64       `json:"logits"`
				P      []float64       `json:"p"`
				Answer json.RawMessage `json:"answer"`
			} `json:"questions"`
		} `json:"cases"`
	} `json:"head"`
	Confidence []struct {
		P             []float64
		Choice, Score float64
	} `json:"confidence"`
}

func loadKevTestData(t *testing.T) (*kevTestData, *KevHead) {
	t.Helper()
	raw, err := os.ReadFile("testdata/systemone.json")
	if err != nil {
		t.Fatal(err)
	}
	var d kevTestData
	if err := json.Unmarshal(raw, &d); err != nil {
		t.Fatal(err)
	}
	blob, _ := base64.StdEncoding.DecodeString(d.Head.File)
	path := filepath.Join(t.TempDir(), "m.asmbin.kev")
	if err := os.WriteFile(path, blob, 0o600); err != nil {
		t.Fatal(err)
	}
	h, err := loadKevHead(path, "")
	if err != nil {
		t.Fatal(err)
	}
	return &d, h
}

func ordered(t *testing.T, raw []byte) any {
	t.Helper()
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	v, err := decodeOrdered(dec, 0)
	if err != nil {
		t.Fatalf("%s: %v", raw, err)
	}
	return v
}

func TestKevPythonNumbers(t *testing.T) {
	d, _ := loadKevTestData(t)
	for _, c := range d.Numbers {
		if got := pyNumber(json.Number(c[0])); got != c[1] {
			t.Errorf("number %s: %q, Python prints %q", c[0], got, c[1])
		}
	}
	for _, c := range d.Round4 {
		if got := pyFloat(pyRound4(c[0].(float64))); got != c[1].(string) {
			t.Errorf("round(%v, 4): %q, Python gives %q", c[0], got, c[1])
		}
	}
	for _, c := range d.Confidence {
		if got := kevChoiceConfidence(c.P); math.Abs(got-c.Choice) > 1e-12 {
			t.Errorf("choice confidence of %v: %v, want %v", c.P, got, c.Choice)
		}
		if got := kevScoreConfidence(c.P); math.Abs(got-c.Score) > 1e-12 {
			t.Errorf("score confidence of %v: %v, want %v", c.P, got, c.Score)
		}
	}
}

func TestKevRender(t *testing.T) {
	d, _ := loadKevTestData(t)
	for _, c := range d.Render {
		if got := kevRender(ordered(t, c.JSON), 0); got != c.Text {
			t.Errorf("render %s:\n%q\nwant\n%q", c.JSON, got, c.Text)
		}
	}
	for _, c := range d.UserText {
		if got := string(kevUserText(c[0])); got != c[1] {
			t.Errorf("user text %q: %q, want %q", c[0], got, c[1])
		}
	}
	// a key written twice keeps its first place and its last value
	if got := kevRender(ordered(t, []byte(`{"a":1,"b":2,"a":3}`)), 0); got != "a: 3\nb: 2" {
		t.Errorf("duplicate key: %q", got)
	}
}

func segShow(s Segment) string {
	if s.Kind == segTokens {
		var b strings.Builder
		for _, t := range s.Tokens {
			b.WriteString("<" + string(rune('0'+t-10)) + ">")
		}
		return b.String()
	}
	return string(s.Text)
}

func TestKevPacking(t *testing.T) {
	d, h := loadKevTestData(t)
	s, _ := newTestServer(t, newFake(), nil)
	s.kev = h
	for i, c := range d.Requests {
		p, e := s.parseSystemOne(ordered(t, c.Request))
		if e != nil {
			t.Fatalf("request %d: %v", i, e.detail)
		}
		// delimiters <1> state <2> q <3> opt <4> /opt <5> decide; text pieces between them
		var pre strings.Builder
		for _, sg := range p.point.Prefix {
			pre.WriteString(segShow(sg))
		}
		if want := "<1>" + string(kevUserText(c.State)); pre.String() != want {
			t.Errorf("request %d prefix: %q, want %q", i, pre.String(), want)
		}
		if len(p.point.Groups) != len(c.Questions) {
			t.Fatalf("request %d: %d groups", i, len(p.point.Groups))
		}
		for j, q := range c.Questions {
			g := p.point.Groups[j]
			if len(g) != len(q.Options)+1 || !reflect.DeepEqual(p.questions[j].keys, q.Keys) || p.questions[j].typ != q.Type {
				t.Fatalf("request %d question %s: %d parts, keys %v", i, q.ID, len(g), p.questions[j].keys)
			}
			for k, part := range g {
				var b strings.Builder
				for _, sg := range part {
					if sg.Kind == segText && len(sg.Text) == 0 {
						t.Errorf("request %d: empty text segment", i)
					}
					b.WriteString(segShow(sg))
				}
				want := "<5>"
				if k < len(q.Options) {
					want = "<3>" + string(kevUserText(q.Options[k])) + "<4>"
					if k == 0 {
						want = "<2>" + string(kevUserText(q.Instr)) + want
					}
				}
				if b.String() != want {
					t.Errorf("request %d question %s part %d: %q, want %q", i, q.ID, k, b.String(), want)
				}
			}
		}
	}
}

func postSystemOne(t *testing.T, ts *httptest.Server, body string, hdr map[string]string) (*http.Response, []byte) {
	t.Helper()
	req, _ := http.NewRequest("POST", ts.URL+"/v1/systemone", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	return resp, raw
}

func TestKevHeadAndAnswers(t *testing.T) {
	d, h := loadKevTestData(t)
	if h.Dim != d.Head.Dim || h.HeadDim != d.Head.HeadDim || h.Temperature != d.Head.Temperature ||
		!reflect.DeepEqual([]uint32{h.State, h.Q, h.Opt, h.Close, h.Decide}, d.Head.IDs) || h.Base != "test/base" ||
		h.BaseRevision != "rev0" || !strings.HasPrefix(h.AdapterSHA, "000102") || !strings.HasPrefix(h.HeadSHA, "202122") {
		t.Fatalf("head header: %+v", h)
	}
	for i, c := range d.Requests {
		hc := d.Head.Cases[i]
		f := newFake()
		f.hidden = func(g, m int) []float32 { return hc.Questions[g].Hidden[m] }
		s, ts := newTestServer(t, f, nil)
		s.kev = h
		// the head arithmetic against numpy
		for j, q := range hc.Questions {
			n := len(q.Hidden) - 1
			z := h.Logits(q.Hidden[:n], q.Hidden[n])
			p := softmaxT(z, h.Temperature)
			for k := range z {
				if math.Abs(z[k]-q.Logits[k]) > 1e-9 || math.Abs(p[k]-q.P[k]) > 1e-12 {
					t.Errorf("request %d question %d option %d: logit %v p %v, numpy %v %v", i, j, k, z[k], p[k], q.Logits[k], q.P[k])
				}
			}
		}
		// the response: Kev's shape, key order and number formatting
		var with map[string]json.RawMessage
		_ = json.Unmarshal(c.Request, &with)
		with["logits"] = json.RawMessage("true")
		body, _ := json.Marshal(with)
		for pass, b := range [][]byte{c.Request, body} {
			resp, raw := postSystemOne(t, ts, string(b), map[string]string{"x-typesafe-request-id": "req-7"})
			if resp.StatusCode != 200 || resp.Header.Get("x-typesafe-request-id") != "req-7" ||
				resp.Header.Get("Content-Type") != "application/json" {
				t.Fatalf("request %d: %d %s", i, resp.StatusCode, raw)
			}
			var got struct {
				Model   string                     `json:"model"`
				Answers map[string]json.RawMessage `json:"answers"`
				Usage   struct {
					In  int `json:"input_tokens"`
					Out int `json:"output_tokens"`
				} `json:"usage"`
				Latency     *float64                      `json:"latency_ms"`
				Logits      map[string]map[string]float64 `json:"logits"`
				Temperature *float64                      `json:"temperature"`
			}
			if err := json.Unmarshal(raw, &got); err != nil {
				t.Fatalf("request %d: %v in %s", i, err, raw)
			}
			wantModel := "kev-latest"
			if i == 1 {
				wantModel = "jev-latest"
			}
			if got.Model != wantModel || got.Usage.In != 33 || got.Usage.Out != 0 || got.Latency == nil || *got.Latency != 6 {
				t.Errorf("request %d: model %q usage %+v latency %v", i, got.Model, got.Usage, got.Latency)
			}
			if (pass == 1) != (got.Logits != nil) || (pass == 1) != (got.Temperature != nil) {
				t.Errorf("request %d pass %d: logits %v", i, pass, got.Logits)
			}
			for j, q := range c.Questions {
				var want bytes.Buffer
				_ = json.Compact(&want, hc.Questions[j].Answer)
				// Python's json.dumps writes ", " and ": "; compare compacted, keys in order
				var have bytes.Buffer
				_ = json.Compact(&have, got.Answers[q.ID])
				if have.String() != want.String() {
					t.Errorf("request %d answer %s:\n%s\nwant\n%s", i, q.ID, have.String(), want.String())
				}
				if pass == 1 {
					for k, key := range q.Keys {
						if math.Abs(got.Logits[q.ID][key]-hc.Questions[j].Logits[k]) > 1e-9 {
							t.Errorf("request %d logits %s.%s: %v", i, q.ID, key, got.Logits[q.ID][key])
						}
					}
				}
			}
			// answers come in the order of the questions
			pos := -1
			for _, q := range c.Questions {
				k, _ := json.Marshal(q.ID)
				at := bytes.Index(raw, append(k, ':'))
				if at <= pos {
					t.Errorf("request %d: answer %s out of order in %s", i, q.ID, raw)
				}
				pos = at
			}
		}
	}
}

func TestKevValidation(t *testing.T) {
	_, h := loadKevTestData(t)
	f := newFake()
	f.dim = h.Dim
	s, ts := newTestServer(t, f, func(c *Config) { c.MaxBodyBytes = 2 * maxRequestPayload })
	q := `"questions":{"a":{"type":"noul"}}`
	resp, raw := postSystemOne(t, ts, `{"state":"x",`+q+`}`, nil)
	if resp.StatusCode != 404 || !strings.Contains(string(raw), "detail") {
		t.Fatalf("without a head: %d %s", resp.StatusCode, raw)
	}
	s.kev = h
	many := func(n int) string {
		var b strings.Builder
		for i := 0; i < n; i++ {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(`"k` + string(rune('a'+i/26/26)) + string(rune('a'+i/26%26)) + string(rune('a'+i%26)) + `":"v"`)
		}
		return b.String()
	}
	cases := []struct {
		name, body string
		status     int
	}{
		{"ok", `{"state":"x",` + q + `}`, 200},
		{"null state", `{"state":null,` + q + `}`, 200},
		{"unknown fields", `{"state":"x","extra":1,"questions":{"a":{"type":"noul","label":true}}}`, 200},
		{"255 options", `{"state":"x","questions":{"a":{"type":"choice","criteria":{` + many(255) + `}}}}`, 200},
		{"not json", `{`, 422},
		{"trailing data", `{"state":"x",` + q + `} 1`, 422},
		{"array body", `[]`, 422},
		{"no state", `{` + q + `}`, 422},
		{"no questions", `{"state":"x"}`, 422},
		{"empty questions", `{"state":"x","questions":{}}`, 422},
		{"questions list", `{"state":"x","questions":[{"type":"noul"}]}`, 422},
		{"question not an object", `{"state":"x","questions":{"a":"noul"}}`, 422},
		{"unknown type", `{"state":"x","questions":{"a":{"type":"bool"}}}`, 422},
		{"no type", `{"state":"x","questions":{"a":{"criteria":{"x":"y"}}}}`, 422},
		{"choice without criteria", `{"state":"x","questions":{"a":{"type":"choice"}}}`, 422},
		{"choice with a list", `{"state":"x","questions":{"a":{"type":"choice","criteria":["x"]}}}`, 422},
		{"empty choice", `{"state":"x","questions":{"a":{"type":"choice","criteria":{}}}}`, 422},
		{"256 options", `{"state":"x","questions":{"a":{"type":"choice","criteria":{` + many(256) + `}}}}`, 422},
		{"score with an object", `{"state":"x","questions":{"a":{"type":"score","criteria":{"x":"y"}}}}`, 422},
		{"empty score", `{"state":"x","questions":{"a":{"type":"score","criteria":[]}}}`, 422},
		{"noul with a list", `{"state":"x","questions":{"a":{"type":"noul","criteria":["x"]}}}`, 422},
		{"model not a string", `{"state":"x","model":3,` + q + `}`, 422},
		{"logits not a bool", `{"state":"x","logits":"yes",` + q + `}`, 422},
		{"too many markers", `{"state":"x","questions":{"a":{"type":"choice","criteria":{` + many(255) + `}},` +
			`"b":{"type":"choice","criteria":{` + many(255) + `}},"c":{"type":"choice","criteria":{` + many(255) + `}},` +
			`"d":{"type":"choice","criteria":{` + many(255) + `}}}}`, 422},
		{"frame too large", `{"state":"` + strings.Repeat("a", maxRequestPayload) + `",` + q + `}`, 422},
		{"deep nesting", `{"state":` + strings.Repeat("[", 70) + strings.Repeat("]", 70) + `,` + q + `}`, 422},
		{"body too large", `{"state":"` + strings.Repeat("a", 2*maxRequestPayload) + `",` + q + `}`, 413},
	}
	for _, c := range cases {
		resp, raw := postSystemOne(t, ts, c.body, nil)
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		if resp.StatusCode != c.status || (c.status != 200 && m["detail"] == nil) || resp.Header.Get("x-typesafe-request-id") == "" {
			t.Errorf("%s: %d %s, want %d", c.name, resp.StatusCode, raw, c.status)
		}
	}
	resp, err := http.Get(ts.URL + "/v1/systemone")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 405 || resp.Header.Get("Allow") != "POST" {
		t.Fatalf("GET /v1/systemone: %d", resp.StatusCode)
	}
	// engine errors
	for _, c := range []struct {
		err    error
		status int
	}{
		{&EngineError{Code: errPromptLen, Msg: "prompt too long"}, 422},
		{&EngineError{Code: errToken, Msg: "token id out of range"}, 422},
		{&EngineError{Code: errNoMem, Msg: "out of memory"}, 500},
		{errEngineUnavailable, 503},
		{errEngineDied, 500},
	} {
		f.err = c.err
		resp, raw := postSystemOne(t, ts, `{"state":"x",`+q+`}`, nil)
		if resp.StatusCode != c.status || !strings.Contains(string(raw), `"detail"`) {
			t.Errorf("engine error %v: %d %s", c.err, resp.StatusCode, raw)
		}
	}
	f.err = nil
	// counted like /v1/decide: questions answered, engine time, passes as prompt tokens
	mr, err := http.Get(ts.URL + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	mb, _ := io.ReadAll(mr.Body)
	mr.Body.Close()
	if !strings.Contains(string(mb), "asmllm_decisions_total 4") || !strings.Contains(string(mb), "asmllm_decide_seconds_count 4") ||
		!strings.Contains(string(mb), "asmllm_prompt_tokens_total 132") {
		t.Errorf("metrics after four answered requests:\n%s", mb)
	}
	// the model list names both Kev names next to the OpenAI list
	resp, err = http.Get(ts.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	var ml struct {
		Data   []map[string]any `json:"data"`
		Models []map[string]any `json:"models"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&ml)
	resp.Body.Close()
	if len(ml.Data) != 1 || len(ml.Models) != 2 || ml.Models[0]["name"] != "kev-latest" || ml.Models[1]["name"] != "jev-latest" {
		t.Errorf("model list: %+v", ml)
	}
}

func TestKevNeedsAPIKey(t *testing.T) {
	_, h := loadKevTestData(t)
	f := newFake()
	f.dim = h.Dim
	s, ts := newTestServer(t, f, func(c *Config) { c.APIKey = "sekret" })
	s.kev = h
	body := `{"state":"x","questions":{"a":{"type":"noul"}}}`
	if resp, _ := postSystemOne(t, ts, body, nil); resp.StatusCode != 401 {
		t.Fatalf("without a key: %d", resp.StatusCode)
	}
	if resp, raw := postSystemOne(t, ts, body, map[string]string{"Authorization": "Bearer sekret"}); resp.StatusCode != 200 {
		t.Fatalf("with the key: %d %s", resp.StatusCode, raw)
	}
}

func TestKevHeadFile(t *testing.T) {
	d, _ := loadKevTestData(t)
	blob, _ := base64.StdEncoding.DecodeString(d.Head.File)
	dir := t.TempDir()
	write := func(b []byte) string {
		p := filepath.Join(dir, "h.kev")
		_ = os.WriteFile(p, b, 0o600)
		return p
	}
	mut := func(f func(b []byte) []byte) error {
		_, err := loadKevHead(write(f(append([]byte(nil), blob...))), "")
		return err
	}
	bad := map[string]func(b []byte) []byte{
		"magic":       func(b []byte) []byte { b[0] = 'X'; return b },
		"version":     func(b []byte) []byte { b[8] = 2; return b },
		"short":       func(b []byte) []byte { return b[:len(b)-4] },
		"long":        func(b []byte) []byte { return append(b, 0, 0, 0, 0) },
		"header only": func(b []byte) []byte { return b[:200] },
		"zero dim":    func(b []byte) []byte { b[12], b[13] = 0, 0; return b },
		"temperature": func(b []byte) []byte { copy(b[48:56], make([]byte, 8)); return b },
		"nan weight":  func(b []byte) []byte { copy(b[256:260], []byte{0, 0, 0xc0, 0x7f}); return b },
	}
	for name, f := range bad {
		if mut(f) == nil {
			t.Errorf("head file with a bad %s was accepted", name)
		}
	}
	// bound to its model: size and dim of the .asmbin header
	model := filepath.Join(dir, "m.asmbin")
	mh := make([]byte, 256)
	copy(mh, "ASML")
	mh[8] = byte(d.Head.Dim)
	_ = os.WriteFile(model, mh, 0o600)
	if _, err := loadKevHead(write(blob), model); err == nil {
		t.Error("a head written for another model size was accepted")
	}
	b2 := append([]byte(nil), blob...)
	b2[240], b2[241] = 0, 1 // model size 256
	if _, err := loadKevHead(write(b2), model); err != nil {
		t.Errorf("matching model refused: %v", err)
	}
	mh[8] = 64
	_ = os.WriteFile(model, mh, 0o600)
	if _, err := loadKevHead(write(b2), model); err == nil {
		t.Error("a head for another dim was accepted")
	}
}

func TestPointProtocol(t *testing.T) {
	tk := func(ids ...uint32) Segment { return Segment{Kind: segTokens, Tokens: ids} }
	req := &PointRequest{Prefix: []Segment{tk(1, 2)},
		Groups: [][][]Segment{{{tk(3), {Kind: segText, Text: []byte("ab")}}, {tk(4)}}, {{tk(5)}}}}
	b, err := req.Encode()
	if err != nil {
		t.Fatal(err)
	}
	want := []byte{}
	u32 := func(v ...uint32) {
		for _, x := range v {
			want = append(want, byte(x), byte(x>>8), byte(x>>16), byte(x>>24))
		}
	}
	u32(0, 10, 0, 0)                  // flags, segments, reserved
	u32(segTokens, 2, 1, 2)           // prefix
	u32(segGroup, 0, segTokens, 1, 3) // group 0, part 0
	u32(segText, 2)
	want = append(want, 'a', 'b')
	u32(segMark, 0, segTokens, 1, 4, segMark, 0)
	u32(segGroup, 0, segTokens, 1, 5, segMark, 0)
	if b[4] != protoVersion || b[5] != framePoint || !bytes.Equal(b[8:], want) || int(b[0])|int(b[1])<<8 != len(want) {
		t.Fatalf("POINT frame:\n% x\nwant payload\n% x", b, want)
	}
	if _, err := (&PointRequest{Prefix: []Segment{tk(1)}}).Encode(); err == nil {
		t.Error("a POINT without groups was encoded")
	}
	big := &PointRequest{Groups: [][][]Segment{make([][]Segment, 1024)}}
	if _, err := big.Encode(); err == nil {
		t.Error("1025 markers were encoded")
	}
	p := make([]byte, 16+8)
	p[0], p[4], p[8], p[12] = 2, 3, 2, 9
	copy(p[16:], []byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0xc0})
	h, err := parseHidden(p)
	if err != nil || h.Group != 2 || h.Mark != 3 || h.Pos != 9 || !reflect.DeepEqual(h.Vec, []float32{1, -2}) {
		t.Fatalf("parseHidden: %+v %v", h, err)
	}
	for _, bad := range [][]byte{p[:15], p[:20], append(append([]byte(nil), p...), 0)} {
		if _, err := parseHidden(bad); err == nil {
			t.Errorf("malformed HIDDEN frame of %d bytes was accepted", len(bad))
		}
	}
}

func TestSupervisorPoint(t *testing.T) {
	s := newTestSupervisor(t, "normal", time.Second)
	waitReady(t, s, true)
	tk := func(ids ...uint32) Segment { return Segment{Kind: segTokens, Tokens: ids} }
	req := &PointRequest{Prefix: []Segment{tk(1, 2)},
		Groups: [][][]Segment{{{tk(3, 4)}, {tk(5)}}, {{tk(6), {Kind: segText, Text: []byte("ab")}}}}}
	hs, d, err := s.Point(context.Background(), req)
	if err != nil || d.Stop != stopPointed || d.NGen != 3 || len(hs) != 3 || d.NPrompt != 8 {
		t.Fatalf("point: %v %+v %+v", err, d, hs)
	}
	if hs[1].Group != 0 || hs[1].Mark != 1 || !reflect.DeepEqual(hs[1].Vec, []float32{0, 1, 5}) || hs[2].Group != 1 ||
		hs[2].Mark != 0 || hs[2].Pos != 7 || hs[2].At <= 0 {
		t.Fatalf("hidden %+v", hs)
	}
	// a SCORE and a GENERATE still work afterwards
	if _, d, err := s.Score(context.Background(), &ScoreRequest{Prefix: []Segment{tk(1)},
		Groups: []ScoreGroup{{Cands: [][]Segment{{tk(2)}}}}}); err != nil || d.Stop != stopScored {
		t.Fatalf("score after point: %v %+v", err, d)
	}
	if d, err := s.Generate(context.Background(), simpleReq(2), func(uint32, []byte) error { return nil }); err != nil || d.NGen != 2 {
		t.Fatalf("generate after point: %v %+v", err, d)
	}
}
