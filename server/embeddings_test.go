package main

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func postEmbed(t *testing.T, ts *httptest.Server, body string) (*http.Response, map[string]any) {
	t.Helper()
	resp, err := http.Post(ts.URL+"/v1/embeddings", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("non-JSON body (%d): %q", resp.StatusCode, raw)
	}
	return resp, m
}

func embVec(t *testing.T, m map[string]any, i int) []float64 {
	t.Helper()
	d := m["data"].([]any)[i].(map[string]any)
	if int(d["index"].(float64)) != i || d["object"] != "embedding" {
		t.Fatalf("data[%d] = %v", i, d)
	}
	switch e := d["embedding"].(type) {
	case []any:
		v := make([]float64, len(e))
		for j, x := range e {
			v[j] = x.(float64)
		}
		return v
	case string:
		raw, err := base64.StdEncoding.DecodeString(e)
		if err != nil || len(raw)%4 != 0 {
			t.Fatalf("base64: %v", err)
		}
		v := make([]float64, len(raw)/4)
		for j := range v {
			v[j] = float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[4*j:])))
		}
		return v
	}
	t.Fatalf("embedding of type %T", d["embedding"])
	return nil
}

func norm(v []float64) float64 {
	var s float64
	for _, x := range v {
		s += x * x
	}
	return math.Sqrt(s)
}

func TestEmbeddings(t *testing.T) {
	f := newFake()
	f.dim = 8
	f.hidden = func(g, m int) []float32 {
		v := make([]float32, 8)
		for i := range v {
			v[i] = float32(g+1) * float32(i+1)
		}
		return v
	}
	_, ts := newTestServer(t, f, nil)

	resp, m := postEmbed(t, ts, `{"input":"hello world"}`)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, m)
	}
	v := embVec(t, m, 0)
	if len(v) != 8 || math.Abs(norm(v)-1) > 1e-6 || v[7] <= v[0] {
		t.Fatalf("vector %v", v)
	}
	// one group, one part: the text then <|endoftext|> (EOS2), then the mark
	p := f.lastPoint
	if len(p.Prefix) != 0 || len(p.Groups) != 1 || len(p.Groups[0]) != 1 {
		t.Fatalf("point request %+v", p)
	}
	part := p.Groups[0][0]
	if len(part) != 2 || part[0].Kind != segText || string(part[0].Text) != "hello world" ||
		part[1].Kind != segTokens || len(part[1].Tokens) != 1 || part[1].Tokens[0] != f.Info().EOS2 {
		t.Fatalf("part %+v", part)
	}
	if u := m["usage"].(map[string]any); u["prompt_tokens"].(float64) != 33 {
		t.Fatalf("usage %v", u)
	}

	// several inputs, token ids, base64, dimensions (cut, then normalised again)
	resp, m = postEmbed(t, ts, `{"input":["a",[1,2,3],"c"],"encoding_format":"base64","dimensions":4}`)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, m)
	}
	if len(m["data"].([]any)) != 3 {
		t.Fatalf("data %v", m["data"])
	}
	for i := 0; i < 3; i++ {
		v := embVec(t, m, i)
		if len(v) != 4 || math.Abs(norm(v)-1) > 1e-6 {
			t.Fatalf("data[%d] %v", i, v)
		}
		want := 1 / math.Sqrt(1+4+9+16)
		if math.Abs(v[0]-want) > 1e-6 {
			t.Fatalf("data[%d][0] = %v, want %v", i, v[0], want)
		}
	}
	if g := f.lastPoint.Groups[1][0][0]; g.Kind != segTokens || len(g.Tokens) != 3 {
		t.Fatalf("token input %+v", g)
	}

	// one input of token ids
	resp, m = postEmbed(t, ts, `{"input":[5,6]}`)
	if resp.StatusCode != 200 || len(m["data"].([]any)) != 1 {
		t.Fatalf("status %d: %v", resp.StatusCode, m)
	}
}

func TestEmbeddingsValidation(t *testing.T) {
	f := newFake()
	f.dim = 8
	_, ts := newTestServer(t, f, func(c *Config) { c.MaxBodyBytes = 2 * maxRequestPayload })
	cases := []struct {
		body, code string
		status     int
	}{
		{`{}`, "invalid_value", 400},
		{`{"input":""}`, "invalid_value", 400},
		{`{"input":[]}`, "invalid_value", 400},
		{`{"input":[""]}`, "invalid_value", 400},
		{`{"input":[1,"a"]}`, "invalid_value", 400},
		{`{"input":[-1]}`, "invalid_value", 400},
		{`{"input":[999999999]}`, "invalid_value", 400},
		{`{"input":[{"a":1}]}`, "invalid_value", 400},
		{`{"input":"x","encoding_format":"hex"}`, "invalid_value", 400},
		{`{"input":"x","dimensions":0}`, "invalid_value", 400},
		{`{"input":"x","dimensions":9}`, "invalid_value", 400},
		{`{"input":"x","model":"other"}`, "model_not_found", 404},
		{`{"input":"` + strings.Repeat("x", maxRequestPayload) + `"}`, "context_length_exceeded", 400},
	}
	for _, c := range cases {
		resp, m := postEmbed(t, ts, c.body)
		if resp.StatusCode != c.status || errCode(m) != c.code {
			b := c.body
			if len(b) > 60 {
				b = b[:60]
			}
			t.Errorf("%s: %d %q, want %d %q", b, resp.StatusCode, errCode(m), c.status, c.code)
		}
	}
	resp, err := http.Get(ts.URL + "/v1/embeddings")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 405 {
		t.Fatalf("GET: %d", resp.StatusCode)
	}
}

// Many inputs split over several POINT frames, in order.
func TestEmbeddingsFrames(t *testing.T) {
	f := newFake()
	f.dim = 4
	f.hidden = func(g, m int) []float32 { return []float32{1, 0, 0, 0} }
	_, ts := newTestServer(t, f, func(c *Config) { c.MaxBodyBytes = 1 << 20 })
	in := make([]string, 700)
	for i := range in {
		in[i] = strings.Repeat("y", 150)
	}
	b, _ := json.Marshal(map[string]any{"input": in})
	resp, m := postEmbed(t, ts, string(b))
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, m)
	}
	if n := len(m["data"].([]any)); n != 700 {
		t.Fatalf("%d vectors", n)
	}
	if f.calls < 2 {
		t.Fatalf("%d POINT calls for 700 inputs", f.calls)
	}
	frames, first, e := embedFrames(func() [][]Segment {
		var s [][]Segment
		for range in {
			s = append(s, []Segment{{Kind: segText, Text: []byte(in[0])}})
		}
		return s
	}(), 7)
	if e != nil {
		t.Fatal(e)
	}
	n := 0
	for k, fr := range frames {
		if first[k] != n {
			t.Fatalf("frame %d starts at %d, want %d", k, first[k], n)
		}
		n += len(fr.Groups)
	}
	if n != 700 {
		t.Fatalf("frames hold %d inputs", n)
	}
}
