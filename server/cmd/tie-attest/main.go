// Command tie-attest checks a TIE server's attestation and receipts
// (docs/ATTESTATION.md). scripts/tie verify --attest runs it.
//
//	tie-attest verify --url URL [--token T] [--manifest BUILD.JSON] [--chat TEXT] [--save DIR] [expectations]
//	tie-attest offline --evidence FILE --nonce HEX [--receipt FILE --request FILE --text FILE] [expectations]
//
// Expectations: --engine-sha256 H, --server-sha256 H, --snp-measurement H
// (repeatable), --pcr N=H (repeatable), --allow-no-platform, --fetch-certs.
// Exit status 0 when every check passes, 1 when one fails, 2 on usage errors.
package main

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
)

type list []string

func (l *list) String() string     { return strings.Join(*l, ",") }
func (l *list) Set(v string) error { *l = append(*l, v); return nil }

type common struct {
	manifest, engine, server string
	snp, pcrs                list
	noPlatform, fetch        bool
	jsonOut                  bool
}

func (c *common) flags(fs *flag.FlagSet) {
	fs.StringVar(&c.manifest, "manifest", "", "expected build manifest (BUILD.JSON); default: the one the server serves")
	fs.StringVar(&c.engine, "engine-sha256", "", "expected sha256 of the engine binary")
	fs.StringVar(&c.server, "server-sha256", "", "expected sha256 of the server binary")
	fs.Var(&c.snp, "snp-measurement", "accepted SEV-SNP launch measurement, hex (repeatable)")
	fs.Var(&c.pcrs, "pcr", "pinned PCR value N=HEX (repeatable)")
	fs.BoolVar(&c.noPlatform, "allow-no-platform", false, "accept evidence without a platform report (a TPM simulator; proves nothing about hardware)")
	fs.BoolVar(&c.fetch, "fetch-certs", false, "fetch a missing VCEK from AMD's key distribution service")
	fs.BoolVar(&c.jsonOut, "json", false, "print the checks as JSON")
}

func (c *common) expect(nonce []byte) (verify.Expect, error) {
	e := verify.Expect{Nonce: nonce, EngineSHA256: c.engine, ServerSHA256: c.server, SNPMeasurements: c.snp,
		AllowNoPlatform: c.noPlatform, FetchCerts: c.fetch, PCRs: map[int]string{}}
	if c.manifest != "" {
		b, err := os.ReadFile(c.manifest)
		if err != nil {
			return e, err
		}
		e.Manifest = b
	}
	for _, p := range c.pcrs {
		n, v, ok := strings.Cut(p, "=")
		i, err := strconv.Atoi(n)
		if !ok || err != nil {
			return e, fmt.Errorf("--pcr %q: want N=HEX", p)
		}
		e.PCRs[i] = v
	}
	return e, nil
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: tie-attest verify --url URL [options] | tie-attest offline --evidence FILE --nonce HEX [options]")
	os.Exit(2)
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var ok bool
	var err error
	switch os.Args[1] {
	case "verify":
		ok, err = cmdVerify(os.Args[2:])
	case "offline":
		ok, err = cmdOffline(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "tie-attest:", err)
		os.Exit(2)
	}
	if !ok {
		os.Exit(1)
	}
}

var jsonOut bool

func show(title string, r *verify.Result) {
	if jsonOut {
		b, _ := json.Marshal(map[string]any{"section": title, "checks": r.Checks})
		fmt.Println(string(b))
		return
	}
	fmt.Println(title)
	for _, c := range r.Checks {
		fmt.Printf("  %-4s %s\n", c.Status, c.What)
	}
}

func request(method, url, token string, body []byte) ([]byte, error) {
	req, err := http.NewRequest(method, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := (&http.Client{Timeout: 10 * time.Minute}).Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s %s: %s: %s", method, url, resp.Status, strings.TrimSpace(string(b)))
	}
	return b, nil
}

func cmdVerify(args []string) (bool, error) {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	var c common
	c.flags(fs)
	url := fs.String("url", "", "server URL")
	token := fs.String("token", os.Getenv("TIE_TOKEN"), "bearer token (env TIE_TOKEN)")
	chat := fs.String("chat", "", "also send this chat message (greedy, 32 tokens) and check the answer's receipt")
	save := fs.String("save", "", "directory to write the evidence, nonce, request and answer into")
	fs.Parse(args)
	jsonOut = c.jsonOut
	if *url == "" {
		return false, fmt.Errorf("--url is required")
	}
	base := strings.TrimRight(*url, "/")
	nonce := make([]byte, 32)
	if _, err := rand.Read(nonce); err != nil {
		return false, err
	}
	raw, err := request("GET", base+"/v1/attestation?nonce="+hex.EncodeToString(nonce), *token, nil)
	if err != nil {
		return false, err
	}
	var ev attest.Evidence
	if err := json.Unmarshal(raw, &ev); err != nil {
		return false, fmt.Errorf("evidence: %v", err)
	}
	exp, err := c.expect(nonce)
	if err != nil {
		return false, err
	}
	res := verify.Verify(&ev, exp)
	show("attestation "+base, res)
	ok := res.OK()
	if *save != "" {
		os.MkdirAll(*save, 0o755)
		os.WriteFile(filepath.Join(*save, "evidence.json"), raw, 0o644)
		os.WriteFile(filepath.Join(*save, "nonce.hex"), []byte(hex.EncodeToString(nonce)+"\n"), 0o644)
	}
	if *chat != "" {
		reqBody, _ := json.Marshal(map[string]any{"messages": []map[string]string{{"role": "user", "content": *chat}},
			"max_tokens": 32, "temperature": 0})
		ans, err := request("POST", base+"/v1/chat/completions", *token, reqBody)
		if err != nil {
			return false, err
		}
		var a struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
			Receipt *attest.Receipt `json:"tie_receipt"`
		}
		if err := json.Unmarshal(ans, &a); err != nil || len(a.Choices) == 0 {
			return false, fmt.Errorf("chat answer: %v", err)
		}
		text := a.Choices[0].Message.Content
		if *save != "" {
			os.WriteFile(filepath.Join(*save, "request.json"), reqBody, 0o644)
			os.WriteFile(filepath.Join(*save, "answer.json"), ans, 0o644)
		}
		rr := &verify.Result{}
		if a.Receipt == nil {
			rr.Checks = append(rr.Checks, verify.Check{Status: "FAIL", What: "the answer carries tie_receipt (TIE_RECEIPTS=1)"})
		} else {
			rr = verify.VerifyReceipt(a.Receipt, res, reqBody, &text)
		}
		show(fmt.Sprintf("receipt for %q -> %q", *chat, text), rr)
		ok = ok && rr.OK()
	}
	verdict(ok)
	return ok, nil
}

func verdict(ok bool) {
	if jsonOut {
		return
	}
	if ok {
		fmt.Println("verified")
	} else {
		fmt.Println("NOT verified")
	}
}

func cmdOffline(args []string) (bool, error) {
	fs := flag.NewFlagSet("offline", flag.ExitOnError)
	var c common
	c.flags(fs)
	evFile := fs.String("evidence", "", "evidence JSON (GET /v1/attestation)")
	nonceHex := fs.String("nonce", "", "the nonce it was asked with, hex")
	rcFile := fs.String("receipt", "", "an answer JSON with tie_receipt, or a receipt JSON")
	reqFile := fs.String("request", "", "the request body the answer was for")
	textFile := fs.String("text", "", "file holding the answer text (default: the answer JSON's first choice)")
	fs.Parse(args)
	jsonOut = c.jsonOut
	nonce, err := hex.DecodeString(strings.TrimSpace(*nonceHex))
	if err != nil || *evFile == "" {
		return false, fmt.Errorf("--evidence and --nonce (hex) are required")
	}
	raw, err := os.ReadFile(*evFile)
	if err != nil {
		return false, err
	}
	var ev attest.Evidence
	if err := json.Unmarshal(raw, &ev); err != nil {
		return false, err
	}
	exp, err := c.expect(nonce)
	if err != nil {
		return false, err
	}
	res := verify.Verify(&ev, exp)
	show("attestation "+*evFile, res)
	ok := res.OK()
	if *rcFile != "" {
		b, err := os.ReadFile(*rcFile)
		if err != nil {
			return false, err
		}
		var a struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
			Receipt *attest.Receipt `json:"tie_receipt"`
		}
		var rc attest.Receipt
		var text *string
		if json.Unmarshal(b, &a) == nil && a.Receipt != nil {
			rc = *a.Receipt
			if len(a.Choices) > 0 {
				text = &a.Choices[0].Message.Content
			}
		} else if err := json.Unmarshal(b, &rc); err != nil {
			return false, fmt.Errorf("%s: neither an answer with tie_receipt nor a receipt", *rcFile)
		}
		if *textFile != "" {
			t, err := os.ReadFile(*textFile)
			if err != nil {
				return false, err
			}
			s := string(t)
			text = &s
		}
		var req []byte
		if *reqFile != "" {
			if req, err = os.ReadFile(*reqFile); err != nil {
				return false, err
			}
		}
		rr := verify.VerifyReceipt(&rc, res, req, text)
		show("receipt "+*rcFile, rr)
		ok = ok && rr.OK()
	}
	verdict(ok)
	return ok, nil
}
