#!/usr/bin/env python3
"""arch_test.py -- the engine on real llama / qwen2 GGUF files (Llama 3.x,
Mistral v0.3, Qwen2.5, Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen) against
scripts/arch_ref.py. Either engine: the ARM64 builds (make test-arch-a64) or
the x86 default build (make test-arch-x86; no SentencePiece files); the
command line and output they share.

  arch_test.py --gguf FILE [--gguf FILE ...] --bin NAME=PATH [--bin ...]
               [--run "qemu-aarch64 -cpu max"] [-t N] [--quick]

Per file and engine binary:

  ready   the worker's READY frame (--worker): 64 bytes, the kind of the
          file's template and its special-token ids (DESIGN.md "Worker
          mode") as the reference vocabulary has them, the end-of-turn ids
  tok     raw text (--raw): the engine's PROMPT_TOKENS are the reference
          tokenizer's ids (the file's vocabulary and merges, the
          pre-tokenizer of tokenizer.ggml.pre; a SentencePiece vocabulary:
          BOS and the text as one piece), on texts with numbers,
          punctuation, whitespace runs, contractions and non-ASCII letters
  chat    the chat prompt: the engine's ids are those of the file's own
          tokenizer.chat_template rendered by jinja2 (one user message,
          add_generation_prompt) and tokenized with special tokens
          (skipped, and said so, without the jinja2 package)
  logits  --dump-logits of the chat prompt against the numpy forward pass
          (activations rounded to Q8_0 as the engine's kernels do): the same
          most likely token, KL divergence at most --max-kl
  gen     greedy answer to "What is the capital of France?" contains "Paris"
          (--gen-n, default 96: a DeepSeek-R1 distill thinks first); says
          whether it stopped at an end-of-turn token before --gen-n

--quick runs two tok texts and skips nothing else. Exit status 1 on any
failure.
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import arch_ref  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402

TOK_TEXTS = [
    "Hello world",
    "The year 2024 had 366 days; 1234567 is a number, 3.14159 too.",
    "  leading spaces,\ttabs\nand\n\nnewlines   ",
    "I'm sure they'll say it's done, WE'RE ready -- aren't we?",
    "Ünïcödé façade naïve: Привет мир, 你好世界, café 42€",
    "def f(x):\n    return x**2 + 1  # comment\n",
]
CHAT = "What is the capital of France?"


def run(cmd, timeout):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def ptoks(err):
    for line in err.split(b"\n"):
        if line.startswith(b"PROMPT_TOKENS:"):
            v = line.split(b":", 1)[1].strip()
            return [int(t) for t in v.split(b",")] if v else []
    return None


# READY's template kinds: what the file's template writes (the rules of
# gguf.s gg_tpl_rules), the special tokens READY lists, the end-of-turn tokens
READY_KINDS = [
    (1, ("<|start_header_id|>", "Cutting Knowledge Date"),
     ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"], ["<|eot_id|>", "<|end_of_text|>"]),
    (2, ("<|start_header_id|>",),
     ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"], ["<|eot_id|>", "<|end_of_text|>"]),
    (4, ("<｜Assistant｜><think>",),
     ["<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "<｜end▁of▁sentence｜>"],
     ["<｜end▁of▁sentence｜>"] * 2),
    (3, ("<｜Assistant｜>",),
     ["<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>"], ["<｜end▁of▁sentence｜>"] * 2),
    (5, ("<|im_start|>", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."),
     ["<|im_start|>", "<|im_end|>"], ["<|im_end|>", "<|endoftext|>"]),
    (6, ("<|im_start|>",), ["<|im_start|>", "<|im_end|>"], ["<|im_end|>", "<|endoftext|>"]),
    (7, ("[INST]", "[/INST]"), ["<s>", "[INST]", "[/INST]", "</s>"], ["</s>", "</s>"]),
]


def check_ready(eng, g, tok, timeout):
    """-> (ok, message): the READY frame of `eng --worker` against the file."""
    tpl = g.kv["tokenizer.chat_template"].decode()
    kind, specials, ends = next((k, sp, e) for k, needles, sp, e in READY_KINDS if all(n in tpl for n in needles))
    p = subprocess.Popen(eng + ["-c", "64", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        hdr = p.stdout.read(8)
        n = struct.unpack("<I", hdr[:4])[0] if len(hdr) == 8 else 0
        pl = p.stdout.read(n)
    finally:
        p.stdin.close()
        p.wait(timeout)
    if len(hdr) != 8 or hdr[5] != 0x81 or n != 64 or len(pl) != 64:
        return False, "READY header %r, %d payload bytes" % (hdr, len(pl))
    w = struct.unpack("<16I", pl)
    want_ids = [tok.id[t] for t in specials] + [0] * (6 - len(specials))
    want_eos = [tok.id[t] for t in ends]
    ok = w[1] == len(tok.tokens) and list(w[5:7]) == want_eos and w[9] == kind and list(w[10:16]) == want_ids
    return ok, "kind %d ids %s eos %s%s" % (w[9], list(w[10:16]), list(w[5:7]),
                                            "" if ok else ", want kind %d ids %s eos %s" % (kind, want_ids, want_eos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", action="append", required=True)
    ap.add_argument("--bin", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--run", default="")
    ap.add_argument("-t", "--threads", type=int, default=0)
    ap.add_argument("--max-kl", type=float, default=5e-3)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gen-n", type=int, default=96, help="tokens of the greedy answer")
    a = ap.parse_args()
    runner = shlex.split(a.run)
    thr = ["-t", str(a.threads)] if a.threads else []
    try:
        import jinja2  # noqa: F401
        have_jinja = True
    except ImportError:
        have_jinja = False
    fails = 0

    def report(ok, what):
        nonlocal fails
        print("%s  %s" % ("PASS" if ok else "FAIL", what), flush=True)
        fails += 0 if ok else 1

    texts = TOK_TEXTS[:2] if a.quick else TOK_TEXTS
    for path in a.gguf:
        g = ga.GGUF(path)
        tok = arch_ref.tokenizer(g)
        name = os.path.basename(path)
        ref_logits = None
        chat_ids = None
        if have_jinja:
            chat_ids = tok.encode(arch_ref.chat_prompt(g, CHAT))
        for bname, bpath in (b.split("=", 1) for b in a.bin):
            eng = runner + [bpath, "-m", path] + thr
            ok, msg = check_ready(eng, g, tok, a.timeout)
            report(ok, "%s %s ready: %s" % (name, bname, msg))
            for i, text in enumerate(texts):
                rc, out, err = run(eng + ["--raw", "-p", text, "-n", "1", "--print-tokens"], a.timeout)
                got, want = ptoks(err), tok.raw(text)
                report(rc == 0 and got == want, "%s %s tok[%d]%s" % (name, bname, i,
                       "" if got == want else ": engine %s, reference %s" % (got, want)))
            with tempfile.TemporaryDirectory() as td:
                lf = os.path.join(td, "logits.f32")
                rc, out, err = run(eng + ["-p", CHAT, "-n", "1", "--print-tokens", "--dump-logits", lf],
                                   a.timeout)
                got = ptoks(err)
                if rc != 0 or got is None:
                    report(False, "%s %s chat: engine failed (%d): %s" % (name, bname, rc, err[-300:]))
                    continue
                if chat_ids is None:
                    print("SKIP  %s %s chat: no jinja2 package to render the template" % (name, bname))
                else:
                    report(got == chat_ids, "%s %s chat%s" % (name, bname, "" if got == chat_ids else
                           ": engine %s, reference %s" % (got, chat_ids)))
                if ref_logits is None:
                    ref_logits = arch_ref.forward(g, got, aq=True, verbose=False)
                e = np.fromfile(lf, np.float32).astype(np.float64)[:len(ref_logits)]
            lp, le = arch_ref.logsm(ref_logits), arch_ref.logsm(e)
            kl = float((np.exp(lp) * (lp - le)).sum())
            d = np.abs(e - ref_logits).max() / (ref_logits.max() - ref_logits.min())
            same = int(np.argmax(e)) == int(np.argmax(ref_logits))
            report(same and kl <= a.max_kl, "%s %s logits: top token %s (%d), KL %.2e, max diff %.2e of the spread"
                   % (name, bname, "same" if same else "DIFFERENT", int(np.argmax(e)), kl, d))
            rc, out, err = run(eng + ["-p", CHAT, "-n", str(a.gen_n), "--print-tokens"], a.timeout)
            text = out.decode("utf-8", "replace")
            gen = [ln for ln in err.split(b"\n") if ln.startswith(b"GEN_TOKENS:")]
            ngen = len(gen[0].split(b":", 1)[1].split(b",")) if gen and gen[0].strip() != b"GEN_TOKENS:" else 0
            stop = "stopped at an end-of-turn token after %d" % ngen if ngen < a.gen_n else "%d (-n)" % ngen
            report(rc == 0 and "Paris" in text, "%s %s gen: %r, %s tokens" % (name, bname, text.strip()[:160], stop))
    print("%s: %d failure(s)" % ("FAIL" if fails else "PASS", fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
