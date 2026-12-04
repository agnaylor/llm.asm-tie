#!/usr/bin/env python3
"""arch_test.py -- the engine on llama / qwen2 / qwen3 / granite / phi3 GGUF files
(Llama 3.x, Mistral v0.3, SmolLM2, Qwen2.5, Qwen2.5-Coder,
DeepSeek-R1-Distill-Qwen, Qwen3, Granite 3.x, Phi-4-mini) against
scripts/arch_ref.py. Either engine: the ARM64 builds (make test-arch-a64) or
the x86 default build (make test-arch-x86; Llama and Qwen2 files only); the
command line and output they share.

  arch_test.py --gguf FILE [--gguf FILE ...] --bin NAME=PATH [--bin ...]
               [--run "qemu-aarch64 -cpu max"] [-t N] [--quick] [--synth]

Per file and engine binary:

  ready   the worker's READY frame (--worker): 64 bytes, the kind of the
          file's template and its special-token ids (DESIGN.md "Worker
          mode") as the reference vocabulary has them, the end-of-turn ids;
          a Qwen3 file: the 36-byte frame (no template block), its vocabulary
          size and the ids of <|im_end|> and <|endoftext|>
  tok     raw text (--raw): the engine's PROMPT_TOKENS are the reference
          tokenizer's ids (the file's vocabulary and merges, the
          pre-tokenizer of tokenizer.ggml.pre; a SentencePiece vocabulary:
          BOS and the text as one piece), on texts with numbers,
          punctuation, whitespace runs, contractions and non-ASCII letters
  hf      smollm / refact files: the reference tokenizer gives the ids of
          Hugging Face `tokenizers` (Digits(individual_digits), ByteLevel,
          BPE on the file's vocabulary and merges) on the tok texts and the
          hand-written cases of pretok_test.py (skipped, and said so,
          without the package)
  chat    the chat prompt: the engine's ids are those of the file's own
          tokenizer.chat_template rendered by jinja2 (one user message,
          add_generation_prompt; a Qwen3 file with enable_thinking false, as
          the engine's chat without --think) and tokenized with special tokens
          (skipped, and said so, without the jinja2 package)
  logits  --dump-logits of the chat prompt against the numpy forward pass
          (activations rounded to Q8_0 as the engine's kernels do): the same
          most likely token, KL divergence at most --max-kl
  gen     greedy answer to "What is the capital of France?" contains "Paris"
          (--gen-n, default 96: a DeepSeek-R1 distill thinks first); says
          whether it stopped at an end-of-turn token before --gen-n

--quick runs two tok texts and skips nothing else. --synth is for the small
random models of gen_gguf.py (make test-gguf-a64, test-arch-tok-a64): no gen;
the tok check also takes pretok_test.py's hand-written cases (the first
binary only: the tokenizer is the same code in every build); the logits
must also be within --max-diff (2e-2) of the reference's spread, and those
of a raw prompt with three threads too; and

  slots   a binary that takes --slots: two sampled GENERATE requests with
          LOGPROBS side by side in two slots (their decode steps one batched
          forward pass) give the bytes each gives alone, and the first
          token's log-probability is the reference's

Exit status 1 on any failure.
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
from pretok_test import CASES  # noqa: E402

TOK_TEXTS = [
    "Hello world",
    "The year 2024 had 366 days; 1234567 is a number, 3.14159 too.",
    "  leading spaces,\ttabs\nand\n\nnewlines   ",
    "I'm sure they'll say it's done, WE'RE ready -- aren't we?",
    "Ünïcödé façade naïve: Привет мир, 你好世界, café 42€",
    "def f(x):\n    return x**2 + 1  # comment\n",
    "HELLOworld helloWorld \u00c9COLE \u00e9coLE they'RE 12345 \u4f60\u597d \U0001F600 cafe\u0301",
]
CHAT = "What is the capital of France?"
# digits next to spaces, letters and punctuation; space runs before digits and letters (GPT-2's
# expression after llama.cpp's digit split for smollm / refact)
GPT2_TEXTS = [
    "a 1 b  2 c   3d4e 56 789", "x  y   z\t\tw \n\n v", "  12  ab  ", "1 2  3   ", "it's 1's 'll 'S 'Re ok",
    "a1.5b -3 +4 x=10;y=20", "  \u00e9t\u00e9 2024 \u0661\u0662 \u00bd", "!!  ??  1!", "\u4f60\u597d 42 \u4e16\u754c",
    # bytes some vocabularies have no token for (SmolLM2: 0x04, 0x13, 0xF1; Granite: 0xF1): dropped
    "a\x04b \x13c \U00040000d \U00048000",
]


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
    (8, ("<|im_start|>", "You are a helpful AI assistant named SmolLM, trained by Hugging Face"),
     ["<|im_start|>", "<|im_end|>"], ["<|im_end|>", "<|endoftext|>"]),
    (6, ("<|im_start|>",), ["<|im_start|>", "<|im_end|>"], ["<|im_end|>", "<|endoftext|>"]),
    (7, ("[INST]", "[/INST]"), ["<s>", "[INST]", "[/INST]", "</s>"], ["</s>", "</s>"]),
    (9, ("Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM.", "<|end_of_text|> '"),
     ["<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"], ["<|end_of_text|>"] * 2),
    (10, ("<|assistant|>", "|>' + message['content'] + '<|end|>'"),
     ["<|user|>", "<|end|>", "<|assistant|>", "<|system|>"], ["<|end|>", "<|endoftext|>"]),
]


def check_ready(eng, g, tok, timeout):
    """-> (ok, message): the READY frame of `eng --worker` against the file."""
    tpl = g.kv["tokenizer.chat_template"].decode()
    qwen3 = g.kv["general.architecture"] == b"qwen3"
    if not qwen3:
        kind, specials, ends = next((k, sp, e) for k, needles, sp, e in READY_KINDS
                                    if all(n in tpl for n in needles))
    p = subprocess.Popen(eng + ["-c", "64", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        hdr = p.stdout.read(8)
        n = struct.unpack("<I", hdr[:4])[0] if len(hdr) == 8 else 0
        pl = p.stdout.read(n)
    finally:
        p.stdin.close()
        p.wait(timeout)
    if qwen3:        # the Qwen3 frame: no template block (the template is built in)
        if len(hdr) != 8 or hdr[5] != 0x81 or n != 36 or len(pl) != 36:
            return False, "READY header %r, %d payload bytes (want 36)" % (hdr, len(pl))
        w = struct.unpack("<9I", pl)
        want_eos = [tok.id["<|im_end|>"], tok.id["<|endoftext|>"]]
        ok = w[1] == len(tok.tokens) and list(w[5:7]) == want_eos
        return ok, "36 bytes, vocab %d eos %s%s" % (w[1], list(w[5:7]), "" if ok else ", want vocab %d eos %s"
                                                     % (len(tok.tokens), want_eos))
    if len(hdr) != 8 or hdr[5] != 0x81 or n != 64 or len(pl) != 64:
        return False, "READY header %r, %d payload bytes" % (hdr, len(pl))
    w = struct.unpack("<16I", pl)
    want_ids = [tok.id[t] for t in specials] + [0] * (6 - len(specials))
    want_eos = [tok.id[t] for t in ends]
    ok = w[1] == len(tok.tokens) and list(w[5:7]) == want_eos and w[9] == kind and list(w[10:16]) == want_ids
    return ok, "kind %d ids %s eos %s%s" % (w[9], list(w[10:16]), list(w[5:7]),
                                            "" if ok else ", want kind %d ids %s eos %s" % (kind, want_ids, want_eos))


def hf_tokenizer(g):
    """Hugging Face `tokenizers` for a smollm / refact file (its tokenizer.json's pre-tokenizer:
    Digits(individual_digits), then ByteLevel with GPT-2's expression), or None."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    toks = [t.decode() for t in g.kv["tokenizer.ggml.tokens"]]
    vocab = {}
    for i, t in enumerate(toks):
        vocab.setdefault(t, i)
    merges = [tuple(m.decode().split(" ")) for m in g.kv["tokenizer.ggml.merges"]]
    t = Tokenizer(models.BPE(vocab, merges, fuse_unk=False))
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                               pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
    return t


class Worker:
    """asm-llm --worker: frames in, frames out (aarch64/DESIGN.md, "Worker mode")."""

    def __init__(self, cmd):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self):
        h = self.p.stdout.read(8)
        if len(h) < 8:
            return None, None, None
        n, _, t, slot = struct.unpack("<IBBH", h)
        return t, slot, self.p.stdout.read(n)

    def send(self, t, payload, slot=0):
        self.p.stdin.write(struct.pack("<IBBH", len(payload), 1, t, slot) + payload)
        self.p.stdin.flush()

    def close(self):
        self.p.stdin.close()
        self.p.wait(600)


def generate(text, seed):
    """GENERATE: RESET | SEED | LOGPROBS, 6 tokens at temperature 0.9, top_p 0.95, top 3, one CHAT segment."""
    return struct.pack("<IIffQII", 1 | 4 | 8, 6, 0.9, 0.95, seed, 1, 3) + struct.pack("<II", 3, len(text)) + text


def slot_runs(eng, reqs, slots):
    """-> per request [its LOGPROBS and TOKEN frames (type, payload), its DONE stop reason]; side by
    side in `slots` slots, or one after another without --slots. None: no READY (no --slots here)."""
    w = Worker(eng + ["-c", "256", "--worker"] + (["--slots", str(slots)] if slots else []))
    try:
        t, _, pl = w.read()
        if t != 0x81 or (slots and (len(pl) < 68 or struct.unpack_from("<I", pl, 64)[0] != slots)):
            return None
        out = [[[], None] for _ in reqs]
        for i in range(0, len(reqs), slots or 1):
            group = range(i, min(i + (slots or 1), len(reqs)))
            for j in group:
                w.send(0x01, reqs[j], j - i if slots else 0)
            left = len(group)
            while left:
                t, slot, pl = w.read()
                if t is None:
                    return None
                j = i + (slot if slots else 0)
                if t in (0x82, 0x86):
                    out[j][0].append((t, pl))
                elif t == 0x83:
                    out[j][1] = struct.unpack_from("<I", pl)[0]
                    left -= 1
                elif t == 0x84:
                    out[j][1] = -1
                    left -= 1
        return out
    finally:
        w.close()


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
    ap.add_argument("--synth", action="store_true", help="a small random model (gen_gguf.py)")
    ap.add_argument("--max-diff", type=float, default=2e-2,
                    help="--synth: largest logit difference, as a fraction of the reference's spread")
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
        gpt2 = getattr(tok, "gpt2", False)   # smollm / refact (not a SentencePiece vocabulary)
        all_texts = texts + (GPT2_TEXTS + CASES if a.synth and not a.quick else
                             GPT2_TEXTS if gpt2 and not a.quick else [])
        if gpt2:
            try:
                hf = hf_tokenizer(g)
            except ImportError:
                hf = None
                print("SKIP  %s hf: no tokenizers package" % name)
            if hf is not None:
                bad = [t for t in all_texts if hf.encode(t).ids != tok.raw(t)]
                report(not bad, "%s hf: reference tokenizer gives Hugging Face's ids on %d texts%s"
                       % (name, len(all_texts), "" if not bad else ", not on %r" % bad[:3]))
        for k, (bname, bpath) in enumerate(b.split("=", 1) for b in a.bin):
            eng = runner + [bpath, "-m", path] + thr
            ok, msg = check_ready(eng, g, tok, a.timeout)
            report(ok, "%s %s ready: %s" % (name, bname, msg))
            for i, text in enumerate(all_texts if k == 0 or not a.synth else texts[:2]):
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
            report(same and kl <= a.max_kl and (not a.synth or d <= a.max_diff),
                   "%s %s logits: top token %s (%d), KL %.2e, max diff %.2e of the spread"
                   % (name, bname, "same" if same else "DIFFERENT", int(np.argmax(e)), kl, d))
            if a.synth:
                with tempfile.TemporaryDirectory() as td:
                    lf = os.path.join(td, "logits.f32")
                    text = TOK_TEXTS[1]
                    rc, out, err = run(runner + [bpath, "-m", path, "-t", "3", "--raw", "-p", text, "-n", "1",
                                                 "--dump-logits", lf], a.timeout)
                    r = arch_ref.forward(g, tok.raw(text), aq=True, verbose=False)
                    e2 = np.fromfile(lf, np.float32).astype(np.float64)[:len(r)] if rc == 0 else np.zeros(len(r))
                lr, l2 = arch_ref.logsm(r), arch_ref.logsm(e2)
                kl2 = float((np.exp(lr) * (lr - l2)).sum())
                d2 = np.abs(e2 - r).max() / (r.max() - r.min())
                same = int(np.argmax(e2)) == int(np.argmax(r))
                report(rc == 0 and same and kl2 <= a.max_kl and d2 <= a.max_diff,
                       "%s %s logits -t 3 --raw: top token %s, KL %.2e, max diff %.2e of the spread"
                       % (name, bname, "same" if same else "DIFFERENT", kl2, d2))
                reqs = [generate(CHAT.encode(), 5), generate(b"Hello there", 9)]
                both = slot_runs(eng, reqs, 2)
                if both is None:
                    print("SKIP  %s %s slots: no --slots in this binary" % (name, bname))
                else:
                    alone = slot_runs(eng, reqs, 0)
                    fr = both[0][0]
                    ok = len(fr) >= 2 and fr[0][0] == 0x86 and fr[1][0] == 0x82
                    got_lp = struct.unpack_from("<d", fr[0][1])[0] if ok else float("nan")
                    tid = struct.unpack_from("<I", fr[1][1])[0] if ok else -1
                    want = float(lp[tid]) if 0 <= tid < len(lp) else float("nan")
                    report(both == alone and all(x[1] in (1, 2) for x in both) and
                           abs(got_lp - want) <= 0.02 * max(1.0, abs(want)),
                           "%s %s slots: two slots give the bytes of single runs (%s); first token %d ln p %.5f, "
                           "reference %.5f" % (name, bname, "same" if both == alone else "DIFFERENT", tid, got_lp,
                                               want))
                continue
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
