package main

import (
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func postRerank(t *testing.T, ts *httptest.Server, body string) (*http.Response, map[string]any) {
	t.Helper()
	resp, err := http.Post(ts.URL+"/v1/rerank", "application/json", strings.NewReader(body))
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

func TestRerank(t *testing.T) {
	f := newFake()
	// group g: lp(yes) = -1, lp(no) = -1 - (g - 1): P(yes) rises with g
	f.scores = func(g, c int) float64 {
		if c == 0 {
			return -1
		}
		return -1 - float64(g-1)
	}
	_, ts := newTestServer(t, f, nil)
	resp, m := postRerank(t, ts, `{"query":"capital of France?","documents":["Berlin",{"text":"Paris"},"Rome"],"top_n":2,"return_documents":true}`)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, m)
	}
	res := m["results"].([]any)
	if len(res) != 2 {
		t.Fatalf("results %v", res)
	}
	r0 := res[0].(map[string]any)
	if int(r0["index"].(float64)) != 2 || r0["document"].(map[string]any)["text"] != "Rome" {
		t.Fatalf("first %v", r0)
	}
	if want := 1 / (1 + math.Exp(-1)); math.Abs(r0["relevance_score"].(float64)-want) > 1e-12 {
		t.Fatalf("score %v, want %v", r0["relevance_score"], want)
	}
	if r1 := res[1].(map[string]any); int(r1["index"].(float64)) != 1 || math.Abs(r1["relevance_score"].(float64)-0.5) > 1e-12 {
		t.Fatalf("second %v", r1)
	}
	// the card's prompt: query in the shared prefix, each document a group
	sr := f.lastScore
	if len(sr.Groups) != 3 || len(sr.Prefix) != 6 {
		t.Fatalf("score request %+v", sr)
	}
	if p := string(sr.Prefix[5].Text); p != "user\n<Instruct>: "+rerankDefaultInstruct+"\n<Query>: capital of France?\n" {
		t.Fatalf("prefix text %q", p)
	}
	g := sr.Groups[1]
	if string(g.Own[0].Text) != "<Document>: Paris" || len(g.Cands) != 2 ||
		g.Cands[0][0].Tokens[0] != q3Yes || g.Cands[1][0].Tokens[0] != q3No {
		t.Fatalf("group %+v", g)
	}
	if g.Own[5].Tokens[0] != q3ThinkStart || g.Own[7].Tokens[0] != q3ThinkEnd {
		t.Fatalf("think block %+v", g.Own)
	}
}

func TestRerankValidation(t *testing.T) {
	_, ts := newTestServer(t, newFake(), func(c *Config) { c.MaxBodyBytes = 2 * maxRequestPayload })
	cases := []struct {
		body, code string
		status     int
	}{
		{`{"documents":["a"]}`, "invalid_value", 400},
		{`{"query":"","documents":["a"]}`, "invalid_value", 400},
		{`{"query":"q"}`, "invalid_value", 400},
		{`{"query":"q","documents":[]}`, "invalid_value", 400},
		{`{"query":"q","documents":[""]}`, "invalid_value", 400},
		{`{"query":"q","documents":[1]}`, "invalid_value", 400},
		{`{"query":"q","documents":["a"],"top_n":0}`, "invalid_value", 400},
		{`{"query":"q","documents":["a"],"instruction":""}`, "invalid_value", 400},
		{`{"query":"q","documents":["a"],"model":"x"}`, "model_not_found", 404},
		{`{"query":"q","documents":["` + strings.Repeat("d", maxRequestPayload) + `"]}`, "context_length_exceeded", 400},
	}
	for _, c := range cases {
		resp, m := postRerank(t, ts, c.body)
		if resp.StatusCode != c.status || errCode(m) != c.code {
			b := c.body
			if len(b) > 60 {
				b = b[:60]
			}
			t.Errorf("%s: %d %q, want %d %q", b, resp.StatusCode, errCode(m), c.status, c.code)
		}
	}
}

func TestRerankFrames(t *testing.T) {
	docs := make([]string, 900)
	for i := range docs {
		docs[i] = strings.Repeat("z", 100)
	}
	frames, first, e := rerankFrames(rerankDefaultInstruct, "q", docs)
	if e != nil {
		t.Fatal(e)
	}
	if len(frames) < 3 {
		t.Fatalf("%d frames", len(frames))
	}
	n := 0
	for k, f := range frames {
		if first[k] != n {
			t.Fatalf("frame %d starts at %d, want %d", k, first[k], n)
		}
		n += len(f.Groups)
	}
	if n != 900 {
		t.Fatalf("frames hold %d", n)
	}
}
