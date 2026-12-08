#!/usr/bin/env python3
"""Prompts longer than the token buffer in bytes.

    python3 scripts/test_long_prompt.py --bin build/asm-llm --model build/synth/long_ctx.asmbin
    python3 scripts/test_long_prompt.py --bin build/a64/asm-llm --model ... --run "qemu-aarch64 -cpu max"

BPE starts with one token per byte, so a piece of text longer than the room
for tokens was once cut to that room: without the pre-tokenizer (--no-pretok)
the whole prompt is one piece, and everything past byte 8192 (8176 with the
chat template) was dropped without a word; with it, one long word was. The
engine's PROMPT_TOKENS (--print-tokens) must be the reference's ids for texts
of more than 8192 bytes, and a prompt of more tokens than the buffer holds
(the larger of 8192 and the context: 8448 here) must be refused (exit status
3, "prompt too long") rather than cut.

The reference reads the model file's own byte map and merge table
(verify_ref.AsmBinModel) and merges the lowest-ranked pair, the leftmost of
equal ones, as the engine does, with a heap instead of a scan (it is checked
against verify_ref's scan on short texts). For --pretok the texts are ASCII,
where Qwen's pre-tokenizer expression is Python's `re` with ASCII classes.
Python 3 and numpy; the model needs a context of more than 8192 tokens
(long_ctx.asmbin of gen_synth_model.py: max_seq 8448), since PROMPT_TOKENS
shows the prompt as cut to the context. The engine is stopped once it has
printed PROMPT_TOKENS: the ids are the test, not the prefill.

--gguf FILE (repeatable): a real llama / qwen2 GGUF file, whose chat
template the engine takes from its own table (tok_tpl_chat). The reference
is scripts/arch_ref.py: its tokenizer for the ids, and the file's
tokenizer.chat_template rendered with jinja2 for the chat prompt. Raw text
and the chat prompt of 9918 bytes with and without the pre-tokenizer
(without it, the template's own ids are those it gives a short prompt), and
a prompt of more than 8192 tokens refused, raw and with the template. There
is no generated file of these families, so these cases need a real one.
"""
import argparse
import heapq
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from verify_ref import AsmBinModel  # noqa: E402

CTX = 8448                      # -c of every run, long_ctx.asmbin's max_seq
PROMPT_CAP = max(8192, CTX)     # the engine's prompt buffer (MAX_PROMPT_TOKENS or the context)
# QWEN_RE of test_pretok.py with \p{L} = [A-Za-z], \p{N} = [0-9]: exact for ASCII text
ASCII_RE = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*"
                      r"|\s*[\r\n]+|\s+(?!\S)|\s+")


class Reference:
    def __init__(self, path):
        m = AsmBinModel(path)
        self.b2t = [int(x) for x in m.byte_to_tok]
        live = m.ht_rank != 0xFFFFFFFF
        self.pairs = {(int(k) >> 32, int(k) & 0xFFFFFFFF): (int(r), int(c))
                      for k, r, c in zip(m.ht_keys[live], m.ht_rank[live], m.ht_merged[live])}
        self.slow = m

    def bpe(self, data):
        """Lowest rank first, the leftmost of equal ranks: the engine's scan, as a heap over a linked list."""
        tok = [self.b2t[b] for b in data]
        n = len(tok)
        nxt = list(range(1, n + 1))
        prv = list(range(-1, n - 1))
        alive = [True] * n
        heap = []

        def push(i):
            j = nxt[i]
            if j < n:
                hit = self.pairs.get((tok[i], tok[j]))
                if hit:
                    heapq.heappush(heap, (hit[0], i, j, tok[i], tok[j], hit[1]))
        for i in range(n - 1):
            push(i)
        while heap:
            _, i, j, a, b, c = heapq.heappop(heap)
            if not (alive[i] and alive[j] and nxt[i] == j and tok[i] == a and tok[j] == b):
                continue
            tok[i] = c
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] < n:
                prv[nxt[j]] = i
            if prv[i] >= 0:
                push(prv[i])
            push(i)
        return [tok[i] for i in range(n) if alive[i]]

    def pretok(self, text):
        assert text.isascii()
        out, pos = [], 0
        while pos < len(text):
            piece = ASCII_RE.match(text, pos).group(0)
            out += self.bpe(piece.encode())
            pos += len(piece)
        return out


def corpus(n_bytes):
    """ASCII text of n_bytes from scripts/eval_texts, repeated."""
    d = os.path.join(HERE, "eval_texts")
    text = "".join(open(os.path.join(d, f), encoding="utf-8").read() for f in sorted(os.listdir(d)))
    assert text.isascii()
    return (text * (n_bytes // len(text) + 1))[:n_bytes]


def gguf_cases(path, run, same, refused, check):
    """A llama / qwen2 GGUF file: its own chat template (tok_tpl_chat) and, for llama-bpe, tok_whole."""
    import arch_ref
    import gguf_to_asmbin
    g = gguf_to_asmbin.GGUF(path)
    tok = arch_ref.Tokenizer(g)
    name = os.path.basename(path)
    # arch_ref's merge ranks as id pairs, for the heap (its own scan is slow on a 10 KB piece)
    ref = Reference.__new__(Reference)
    ref.b2t = [tok.id[tok.alpha[b]] for b in range(256)]
    ref.pairs = {}
    for (x, y), r in tok.rank.items():
        if x + y in tok.id:
            ref.pairs.setdefault((tok.id[x], tok.id[y]), (r, tok.id[x + y]))
    for t in ([] if tok.ignore_merges else ["hello world", corpus(500)]):
        check("%s: heap == arch_ref's scan, %d bytes" % (name, len(t)), ref.bpe(t.encode()) == tok.bpe(t))
    text = corpus(9918)
    same("%s --pretok, raw, %d bytes" % (name, len(text)), text, tok.encode(text, specials=False), "--pretok",
         model=path)
    if not tok.ignore_merges:       # llama-bpe: a whole text that is a token is that token; not here
        same("%s --no-pretok, raw, %d bytes" % (name, len(text)), text, ref.bpe(text.encode()), "--no-pretok",
             model=path)
    try:
        want = tok.encode(arch_ref.chat_prompt(g, text))
    except ImportError:
        print("SKIP  %s: no jinja2 package to render the template" % name)
    else:
        same("%s --pretok, chat template, %d bytes" % (name, len(text)), text, want, "--pretok", chat=True,
             model=path)
    if not tok.ignore_merges:
        short = "hello"
        rc, ids, err = run(short, "--no-pretok", chat=True, model=path)
        k = len(ref.bpe(short.encode()))
        at = None if ids is None else next((i for i in reversed(range(len(ids)))
                                            if ids[i:i + k] == ref.bpe(short.encode())), None)
        if at is None:
            check("%s --no-pretok, chat template: the short prompt" % name, False, "exit %d" % rc)
        else:
            pre, post = ids[:at], ids[at + k:]
            same("%s --no-pretok, chat template, %d bytes" % (name, len(text)), text,
                 pre + ref.bpe(text.encode()) + post, "--no-pretok", chat=True, model=path)
    big = corpus(60000)
    assert len(tok.encode(big, specials=False)) > PROMPT_CAP
    refused("%s --pretok, raw, %d bytes" % (name, len(big)), big, "--pretok", model=path)
    refused("%s --pretok, chat template, %d bytes" % (name, len(big)), big, "--pretok", chat=True, model=path)
    refused("%s --no-pretok, chat template, %d bytes" % (name, len(big)), big, "--no-pretok", chat=True,
            model=path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True, help="a model with a context of more than 8192 tokens")
    ap.add_argument("--run", default="")
    ap.add_argument("--gguf", action="append", default=[], help="a real llama / qwen2 GGUF file")
    a = ap.parse_args()
    ref = Reference(a.model)
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", name, (": " + detail) if detail and not ok else ""))

    def run(text, *flags, chat=False, model=None):
        """(exit status, PROMPT_TOKENS ids or None, stderr); the engine is stopped once it printed the ids"""
        cmd = shlex.split(a.run) + [a.bin, "-m", model or a.model, "-p", text, "-n", "1", "-t", "2", "-c", str(CTX),
                                    "--print-tokens"] + ([] if chat else ["--raw"]) + list(flags)
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        err, ids = b"", None
        for line in p.stderr:
            err += line
            if line.startswith(b"PROMPT_TOKENS:"):
                ids = [int(x) for x in line[14:].split(b",")]
                p.kill()
                break
        p.stderr.close()
        rc = p.wait(timeout=3600)
        return (0 if ids is not None else rc), ids, err

    def same(name, text, want, *flags, chat=False, model=None):
        rc, got, err = run(text, *flags, chat=chat, model=model)
        if got is None:
            return check(name, False, "exit %d, %r" % (rc, err[-200:]))
        i = next((k for k in range(min(len(want), len(got))) if want[k] != got[k]), min(len(want), len(got)))
        check(name, got == want,
              "%d reference ids, %d from the engine, first difference at %d" % (len(want), len(got), i))

    def refused(name, text, *flags, chat=False, model=None):
        rc, got, err = run(text, *flags, chat=chat, model=model)
        check(name, rc == 3 and got is None and b"prompt too long" in err, "exit %d, %r" % (rc, err[-200:]))

    # the heap against verify_ref's scan
    for t in ["hello world", corpus(700), "a" * 300, "ab" * 150 + "abab", "The capital of France is Paris."]:
        check("reference heap == scan, %d bytes" % len(t), ref.bpe(t.encode()) == ref.slow.encode_bpe(t))

    long_text = corpus(9918)                                    # one piece without the pre-tokenizer
    word = "".join(c for c in corpus(30000) if c.isalpha())[:9000]  # one piece with it
    plain = ref.bpe(long_text.encode())
    print("%d bytes: %d ids without the pre-tokenizer, %d with it; a word of %d letters: %d ids"
          % (len(long_text), len(plain), len(ref.pretok(long_text)), len(word), len(ref.bpe(word.encode()))))
    same("--no-pretok, %d bytes" % len(long_text), long_text, plain, "--no-pretok")
    same("--pretok, %d bytes" % len(long_text), long_text, ref.pretok(long_text), "--pretok")
    same("--pretok, one word of %d bytes" % len(word), word, ref.bpe(word.encode()), "--pretok")
    same("--no-pretok, one word of %d bytes" % len(word), word, ref.bpe(word.encode()), "--no-pretok")
    same("--pretok, the word after 2000 bytes of text", corpus(2000) + " " + word,
         ref.pretok(corpus(2000) + " " + word), "--pretok")
    # chat template: 3 ids before the text, 9 after it (think off)
    rc, got, err = run(long_text, "--no-pretok", chat=True)
    check("--no-pretok, chat template, %d bytes" % len(long_text),
          got is not None and len(got) == len(plain) + 12 and got[3:-9] == plain,
          "exit %d, %s ids" % (rc, len(got) if got else None))
    # more tokens than the buffer: refused, in both modes and with the template
    big = corpus(20000)
    n_big = len(ref.pretok(big))
    assert n_big > PROMPT_CAP and len(ref.bpe(big.encode())) > PROMPT_CAP
    refused("--pretok, %d bytes (%d ids)" % (len(big), n_big), big, "--pretok")
    refused("--no-pretok, %d bytes" % len(big), big, "--no-pretok")
    refused("chat template, %d bytes" % len(big), big, "--no-pretok", chat=True)
    # at the limit: the most whole pieces that fit in the buffer, then one piece more
    pieces, pos = [], 0
    while pos < len(big):
        pieces.append(ASCII_RE.match(big, pos).group(0))
        pos += len(pieces[-1])
    n = k = 0
    while n + len(ref.bpe(pieces[k].encode())) <= PROMPT_CAP:
        n += len(ref.bpe(pieces[k].encode()))
        k += 1
    edge = "".join(pieces[:k])
    same("--pretok, %d bytes, %d ids (the most whole pieces that fit)" % (len(edge), n), edge,
         ref.pretok(edge), "--pretok")
    refused("--pretok, %d bytes, one piece more" % (len(edge) + len(pieces[k])), edge + pieces[k], "--pretok")
    for path in a.gguf:
        gguf_cases(path, run, same, refused, check)
    print("test_long_prompt: %d failure(s)" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
