package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestParseResponseFormat(t *testing.T) {
	for _, c := range []struct {
		in, param, code string
		kind            uint32
		schema          string
	}{
		{in: ``},
		{in: `null`},
		{in: `{"type":"text"}`},
		{in: `{"type":"json_object"}`, kind: grammarJSONObject},
		{in: `{"type":"json_schema","json_schema":{"name":"x","schema":{ "type" : "object" },"strict":true}}`,
			kind: grammarJSONSchema, schema: `{"type":"object"}`},
		{in: `{"type":"json_schema","json_schema":{"schema":{"enum":["a b","c"]}}}`,
			kind: grammarJSONSchema, schema: `{"enum":["a b","c"]}`},
		{in: `"json"`, param: "response_format", code: "invalid_value"},
		{in: `{"type":"xml"}`, param: "response_format.type", code: "invalid_value"},
		{in: `{"type":"json_schema"}`, param: "response_format.json_schema", code: "invalid_value"},
		{in: `{"type":"json_schema","json_schema":{"name":"x"}}`, param: "response_format.json_schema.schema", code: "invalid_value"},
		{in: `{"type":"json_schema","json_schema":{"schema":` + `{"description":"` + strings.Repeat("x", 16400) + `"}}}`,
			param: "response_format", code: "invalid_schema"},
	} {
		g, e := parseResponseFormat(json.RawMessage(c.in))
		if c.param != "" {
			if e == nil || e.param != c.param || e.code != c.code || e.status != 400 {
				t.Errorf("%.60s: error %+v, want param %s code %s", c.in, e, c.param, c.code)
			}
			continue
		}
		if e != nil {
			t.Errorf("%.60s: %v", c.in, e)
			continue
		}
		if c.kind == 0 {
			if g != nil {
				t.Errorf("%s: grammar %+v, want none", c.in, g)
			}
			continue
		}
		if g == nil || g.Kind != c.kind || string(g.Schema) != c.schema {
			t.Errorf("%s: grammar %+v, want kind %d schema %s", c.in, g, c.kind, c.schema)
		}
	}
}

func TestEncodeGrammar(t *testing.T) {
	r := GenRequest{Segments: []Segment{{Kind: segChat, Text: []byte("hi")}}, MaxTokens: 5,
		Bias: []TokenBias{{ID: 7, Bias: 1}}, Grammar: &Grammar{Kind: grammarJSONSchema, Schema: []byte(`{"type":"null"}`)}}
	b, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	p := b[8:]
	if flags := binary.LittleEndian.Uint32(p); flags != flagBias|flagGrammar {
		t.Fatalf("flags %#x", flags)
	}
	// fixed part, one segment (8 + 2), the bias block (4 + 8), then the grammar block
	tail := p[32+10+12:]
	if binary.LittleEndian.Uint32(tail) != grammarJSONSchema || binary.LittleEndian.Uint32(tail[4:]) != 15 ||
		string(tail[8:]) != `{"type":"null"}` {
		t.Fatalf("grammar block %q", tail)
	}
	if int(binary.LittleEndian.Uint32(b)) != len(p) {
		t.Fatalf("frame length %d, payload %d", binary.LittleEndian.Uint32(b), len(p))
	}
	r.Grammar = &Grammar{Kind: grammarJSONObject}
	b, _ = r.Encode()
	if tail := b[8+32+10+12:]; !bytes.Equal(tail, []byte{1, 0, 0, 0, 0, 0, 0, 0}) {
		t.Fatalf("json_object block %v", tail)
	}
}

// invoiceSchema keeps every reply short (bounded strings and arrays), so
// that a synthetic model's random walk ends well inside max_tokens.
const invoiceSchema = `{"type":"object","properties":{
 "invoice_number":{"type":"string","maxLength":8},
 "date":{"type":"string","format":"date"},
 "currency":{"enum":["USD","EUR","GBP"]},
 "lines":{"type":"array","maxItems":2,"items":{"type":"object","properties":{
   "description":{"type":"string","maxLength":6},"amount":{"type":"number","minimum":0,"maximum":1000}},
   "required":["description","amount"],"additionalProperties":false}},
 "total":{"type":"number","minimum":0,"maximum":100000},
 "paid":{"type":"boolean"},
 "notes":{"type":["string","null"],"maxLength":4}},
 "required":["invoice_number","date","currency","lines","total","paid","notes"],"additionalProperties":false}`

func checkInvoice(t *testing.T, content string) {
	t.Helper()
	var v map[string]any
	if err := json.Unmarshal([]byte(content), &v); err != nil {
		t.Fatalf("reply is not JSON: %v\n%q", err, content)
	}
	for _, k := range []string{"invoice_number", "date", "currency", "lines", "total", "paid", "notes"} {
		if _, ok := v[k]; !ok {
			t.Fatalf("reply lacks %q: %s", k, content)
		}
	}
	if s, _ := v["invoice_number"].(string); len([]rune(s)) > 8 {
		t.Fatalf("invoice_number too long: %s", content)
	}
	if c := v["currency"]; c != "USD" && c != "EUR" && c != "GBP" {
		t.Fatalf("currency %v", c)
	}
	if d, _ := v["date"].(string); len(d) != 10 || d[4] != '-' || d[7] != '-' {
		t.Fatalf("date %q", d)
	}
	if tot, ok := v["total"].(float64); !ok || tot < 0 || tot > 100000 {
		t.Fatalf("total %v", v["total"])
	}
	if _, ok := v["paid"].(bool); !ok {
		t.Fatalf("paid %v", v["paid"])
	}
	lines, ok := v["lines"].([]any)
	if !ok || len(lines) > 2 {
		t.Fatalf("lines %v", v["lines"])
	}
	for _, l := range lines {
		m := l.(map[string]any)
		if a, ok := m["amount"].(float64); !ok || a < 0 || a > 1000 || len(m) != 2 {
			t.Fatalf("line %v", m)
		}
	}
}

func structuredBody(rf string, extra string) string {
	return `{"messages":[{"role":"user","content":"Extract the invoice: ACME-1, 2024-03-05, 3 widgets at 4.50 USD"}],` +
		`"max_tokens":400,"response_format":` + rf + extra + `}`
}

func TestIntegrationStructured(t *testing.T) {
	e := integrationEnv(t)
	_, _, ts := startReal(t, e, 512)
	rf := `{"type":"json_schema","json_schema":{"name":"invoice","strict":true,"schema":` + invoiceSchema + `}}`

	// greedy and sampled, plain and streamed: the reply parses and follows the schema
	var greedy string
	for _, extra := range []string{``, `,"temperature":0.9,"seed":3`, `,"temperature":1.5,"top_p":0.8,"seed":11`} {
		resp, m := post(t, ts, structuredBody(rf, extra))
		if resp.StatusCode != 200 {
			t.Fatalf("%s: status %d %v", extra, resp.StatusCode, m)
		}
		content, finish := chatContent(t, m)
		if finish != "stop" {
			t.Fatalf("%s: finish %q, content %q", extra, finish, content)
		}
		checkInvoice(t, content)
		if extra == `` {
			greedy = content
		}
	}
	r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(structuredBody(rf, `,"stream":true`)))
	if err != nil {
		t.Fatal(err)
	}
	if r.StatusCode != 200 || !strings.HasPrefix(r.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("stream: status %d %s", r.StatusCode, r.Header.Get("Content-Type"))
	}
	var sb strings.Builder
	for _, ev := range readSSE(t, r.Body) {
		if ev == "[DONE]" {
			continue
		}
		var c map[string]any
		if json.Unmarshal([]byte(ev), &c) != nil {
			t.Fatalf("event %q", ev)
		}
		if ch := c["choices"].([]any); len(ch) > 0 {
			if d, ok := ch[0].(map[string]any)["delta"].(map[string]any)["content"].(string); ok {
				sb.WriteString(d)
			}
		}
	}
	r.Body.Close()
	if sb.String() != greedy {
		t.Fatalf("streamed %q\nplain    %q", sb.String(), greedy)
	}

	// json_object: one object
	resp, m := post(t, ts, structuredBody(`{"type":"json_object"}`, `,"temperature":1.0,"seed":5,"max_tokens":600`))
	if resp.StatusCode != 200 {
		t.Fatalf("json_object: status %d %v", resp.StatusCode, m)
	}
	if content, finish := chatContent(t, m); finish == "stop" {
		var v map[string]any
		if err := json.Unmarshal([]byte(content), &v); err != nil {
			t.Fatalf("json_object reply %q: %v", content, err)
		}
	}

	// a schema the engine refuses: 400 with its message, plain and streamed
	bad := `{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{"a":{"type":"string","pattern":"(?=x)"}}}}}`
	for _, extra := range []string{``, `,"stream":true`} {
		resp, m := post(t, ts, structuredBody(bad, extra))
		er, _ := m["error"].(map[string]any)
		if resp.StatusCode != 400 || er == nil || er["code"] != "invalid_schema" || er["param"] != "response_format" ||
			er["message"] != "response_format: schema/properties/a: pattern: unsupported syntax at offset 1" {
			t.Fatalf("refused schema%s: %d %v", extra, resp.StatusCode, m)
		}
	}
	resp, m = post(t, ts, structuredBody(rf, `,"think":true`))
	if er, _ := m["error"].(map[string]any); resp.StatusCode != 400 || er["param"] != "response_format" {
		t.Fatalf("think with response_format: %d %v", resp.StatusCode, m)
	}
	// the engine goes on: a plain request after them
	resp, m = post(t, ts, `{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":4}`)
	if resp.StatusCode != 200 {
		t.Fatalf("after: %d %v", resp.StatusCode, m)
	}
}

// The same replies when the engine runs requests side by side in slots.
func TestIntegrationStructuredSlots(t *testing.T) {
	e := integrationEnv(t)
	_, _, ts1 := startReal(t, e, 512)
	_, _, ts := startRealSlots(t, e, 4)
	rf := `{"type":"json_schema","json_schema":{"name":"invoice","schema":` + invoiceSchema + `}}`
	bodies := []string{structuredBody(rf, ``), structuredBody(rf, `,"temperature":0.9,"seed":7`),
		structuredBody(`{"type":"json_object"}`, `,"temperature":0.7,"seed":2,"max_tokens":120`),
		`{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":16}`}
	want := make([]string, len(bodies))
	for i, b := range bodies {
		w, err := chatOnce(ts1, b)
		if err != nil {
			t.Fatalf("alone %d: %v", i, err)
		}
		want[i] = w
	}
	for _, b := range bodies[:2] {
		resp, m := post(t, ts1, b)
		if resp.StatusCode != 200 {
			t.Fatalf("status %d %v", resp.StatusCode, m)
		}
		c, _ := chatContent(t, m)
		checkInvoice(t, c)
	}
	got := make([]string, len(bodies))
	errs := make(chan error, len(bodies))
	for i, b := range bodies {
		go func(i int, b string) {
			s, err := chatOnce(ts, b)
			got[i] = s
			errs <- err
		}(i, b)
	}
	for range bodies {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
	for i := range bodies {
		if got[i] != want[i] {
			t.Fatalf("request %d in slots %q\nalone           %q", i, got[i], want[i])
		}
	}
}
