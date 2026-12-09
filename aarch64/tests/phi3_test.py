#!/usr/bin/env python3
"""phi3_test.py -- Phi-4-mini's architecture (GGUF phi3) on small generated files.

  phi3_test.py --out DIR --bin NAME=PATH [--bin ...] [--run "qemu-aarch64 -cpu max"]
               [--vocab-from REAL.gguf] [--texts FILE ...]

Writes into DIR the files below (python3 + numpy; the GGUF writer of
gen_gguf.py) and checks each engine binary on them against
scripts/arch_ref.py:

  synth-phi3.gguf     dim 128, two layers, heads of 64 with RoPE on the
                      first 48 dims, LongRoPE short and long factors,
                      rope.scaling.attn_factor, context 8192 of which 256 are
                      the original one, a tied embedding, a vocabulary of
                      1024 made up here with Phi-4-mini's special tokens and
                      chat template
  synth-phi3-k.gguf   dim 256, the fused matrices Q4_K (attn_qkv, ffn_up,
                      attn_output), ffn_down Q6_K, an untied output.weight,
                      RoPE on the whole head, no LongRoPE

  ready   the worker's READY frame: kind 10, the ids of <|user|> <|end|>
          <|assistant|> <|system|>, the end-of-turn ids (<|end|>,
          <|endoftext|>), the context (256: the original one)
  logits  --tokens of a 24-token prompt: --dump-logits against the numpy
          forward pass with activations rounded to Q8_0 and, for a binary
          whose NAME starts with "fast", K and V rows rounded to float16 as
          its default KV cache stores them; then each greedy token against
          the reference's next token (skipped where the top two are closer
          than 1e-3)
  same    the logits at 1 and 3 threads: the bytes of the 2-thread run; for
          an exact binary also with --no-batch-prompt (a fast build reads
          Q4_K rows in prompt chunks with arithmetic of its own)
  slots   the worker with --slots 2: the same prompt twice, on both slots at
          once where READY grants two (fast build, Q8_0: prompt reading and
          decode steps batched), else one after the other; greedy tokens as
          the CLI's, each token's LOGPROBS value within 0.05 of the
          reference's and the top ids led by it
  chat    -p TEXT: the ids of the file's template rendered by jinja2
  tok     --raw texts: the reference tokenizer's ids
  refuse  broken phi3 files, each refused with its one line (exit 2)

--vocab-from REAL.gguf (Phi-4-mini's GGUF file, or only its first megabytes:
the key / value table is read) adds synth-phi3-v.gguf: dim 64 with the real
file's 200,064 tokens, merges, special tokens and template. On it the
engine's ids of hand-written texts (digits, whitespace runs, CJK, emoji,
contractions, case changes, combining marks), of --random texts of 800
characters drawn from all of those, and of --texts files cut at line ends
must be the reference tokenizer's, and with the Hugging Face
`tokenizers` package installed also those of tokenizers itself given the
same vocabulary, merges and o200k expression (else said SKIP).
"""
import argparse
import json
import math
import os
import random
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
sys.path.insert(0, HERE)
import arch_ref  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402
from gen_gguf import (ARR, BOOL, F32, I32, STR, T_F32, T_Q4_K, T_Q6_K, T_Q8_0, U32,  # noqa: E402
                      b2u, kv, q4k_tensor, q6k_tensor, q8_tensor, s)
from worker_test import T_DONE, T_GENERATE, T_LOGPROBS, T_READY, T_TOKEN, generate_payload, seg_tokens  # noqa: E402

# Phi-4-mini-instruct's tokenizer.chat_template
TEMPLATE = (b"{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message and "
            b"message['tools'] is not none %}{{ '<|' + message['role'] + '|>' + message['content'] + "
            b"'<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}{% else %}{{ '<|' + message['role'] + "
            b"'|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}"
            b"{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %}")
SPECIALS = [b"<|endoftext|>", b"<|endofprompt|>", b"<|assistant|>", b"<|end|>", b"<|user|>", b"<|system|>",
            b"<|tool|>", b"<|/tool|>"]
VOCAB = 1024
SPECIAL_AT = 1000
O200K_RE = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
CHAT = "What is the capital of France?"
TOK_TEXTS = [
    "Hello world", "it's IT'S they'll we'Re I'M you'd can't", "HELLOworld helloWorld XMLHttpRequest iPhone",
    "The year 2024 had 366 days; 1234567 is 1,234,567 and 3.14159 too.", "  leading,\ttabs\nand\n\n\nnewlines   ",
    "a/b//c\n/ x =/= y", "def f(x):\n    return x**2 + 1  # comment\n",
    "\u00dcn\u00efc\u00f6d\u00e9 fa\u00e7ade \u00c9COLE \u00c9cole \u00e9coLE \u041f\u0440\u0438\u0432\u0435\u0442 \u041c\u0418\u0420",
    "\u4f60\u597d\u4e16\u754c\uff0c\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8 \ud55c\uad6d\uc5b4 abc\u4e2d\u6587",
    "emoji \U0001F600\U0001F680 \u2764\ufe0f\u200d\U0001f525 \U0001f44d\U0001f3fd 1\ufe0f\u20e3 \U0001f1eb\U0001f1f7!",
    "cafe\u0301 nai\u0308ve \u0301abc \u0939\u093f\u0928\u094d\u0926\u0940 \u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22",
    "!!! ??? ... --- ;;;\n\n### $$$ (foo) [bar] {baz} <qux> \"q\" 'q' `q` it'\u017f",
    "\u01c4a \u01c5a \u01c6a \u02b0a a\u02b0B \u2160\u2161 x\u00b2 \u0663\u0664\u0665",
    "tabs\tand nbsp\u00a0em\u3000ideographic\u2028line", "'", "''", "'s", " ", "  ", "\n", "x\r\n\r\ny",
]
# what the random texts are drawn from: characters of every class the expression tells apart, and contractions
POOL = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789      .,;:!?'\"()[]{}<>/\\-_=+*&%$#@~`|^")
        + list("\n\n\r\t\u00a0\u3000\u2028\u0085\x0b\u00e9\u00c9\u00df\u0130\u01c5\u02b0\u02bc\u00aa\u0301\u0308\u20dd\ufe0f"
               "\u200d\u4e2d\u6587\u65e5\u30c6\u3042\ud55c\u0928\u093f\u094d\u0e17\u0e35\u0e48\u0627\u064e\u0663"
               "\u2160\u00b2\u00bd\u20ac\u00a9\u2014\u2019\U0001f600\U0001f44d\U0001f3fd\U0001f1eb\u017f\u0436\u0416")
        + ["'s", "'S", "'re", "'VE", "'ll", "'d", "'M", "'t", "'\u017f", " the", " The", " THE", "\n\n", "  ", "123", "4567"])


# ---------------------------------------------------------------- files
def vocabulary(rng):
    """tokens, types, merges: the 256 bytes at their values, merges of common characters from 256 on,
    Phi-4-mini's special tokens (CONTROL) from 1000 on, UNUSED entries for the rest."""
    enc = b2u()
    tokens = [b"[PAD%d]" % i for i in range(VOCAB)]
    types = [5] * VOCAB
    raw = {}

    def put(i, text, t=1):
        tokens[i], types[i], raw[i] = (b"".join(enc[c] for c in text) if t == 1 else text), t, text
    for b in range(256):
        put(b, bytes([b]))
    for i, sp in enumerate(SPECIALS):
        put(SPECIAL_AT + i, sp, 3)
    merges, seen, nxt = [], {tokens[i] for i in raw}, 256
    pool = list(b" etaoinshrdlucmfwypvbgkTWAHI,.?\n")
    while nxt < 900:
        a, b = (pool[int(i)] for i in rng.integers(0, len(pool), 2))
        text = raw[a] + raw[b]
        if b"".join(enc[c] for c in text) in seen or len(text) > 10:
            continue
        put(nxt, text)
        merges.append(tokens[a] + b" " + tokens[b])
        seen.add(tokens[nxt])
        pool.append(nxt)
        nxt += 1
    return tokens, types, merges


def real_vocabulary(path):
    g = ga.GGUF(path)
    k = g.kv
    return (k["tokenizer.ggml.tokens"], k["tokenizer.ggml.token_type"], k["tokenizer.ggml.merges"],
            k["tokenizer.chat_template"], k["tokenizer.ggml.eos_token_id"])


def build(rng, shape=(128, 160, 2, 2, 1, 64), rot=48, ctx=8192, orig=256, factors=True, attn_factor=True,
          vocab=None, template=TEMPLATE, eos=SPECIAL_AT, mtypes=None, untied=False, arch=b"phi3", pre=b"gpt-4o",
          drop_key=None, extra_keys=(), key_as_string=None, split_qkv=False, up_rows=2, rope_freqs=False):
    dim, hidden, layers, heads, kv_heads, hd = shape
    tokens, types, merges = vocab or vocabulary(rng)
    nv = len(tokens)
    p = arch.decode() + "."
    keys = [("general.architecture", STR, arch), ("general.name", STR, b"synthetic phi3"),
            (p + "context_length", U32, ctx), (p + "embedding_length", U32, dim),
            (p + "feed_forward_length", U32, hidden), (p + "block_count", U32, layers),
            (p + "attention.head_count", U32, heads), (p + "attention.head_count_kv", U32, kv_heads),
            (p + "attention.layer_norm_rms_epsilon", F32, 1e-5), (p + "rope.freq_base", F32, 10000.0),
            (p + "attention.sliding_window", U32, 262144)]
    if rot is not None:
        keys.append((p + "rope.dimension_count", U32, rot))
    if orig is not None:
        keys.append((p + "rope.scaling.original_context_length", U32, orig))
    if attn_factor:
        f = math.sqrt(1 + math.log(ctx / orig) / math.log(orig))
        keys.append((p + "rope.scaling.attn_factor", F32, f))
    keys += list(extra_keys)
    keys += [("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, pre),
             ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, types)),
             ("tokenizer.ggml.merges", ARR, (STR, merges)), ("tokenizer.ggml.bos_token_id", U32, eos),
             ("tokenizer.ggml.eos_token_id", U32, eos), ("tokenizer.ggml.add_bos_token", BOOL, False),
             ("tokenizer.chat_template", STR, template), ("general.file_type", U32, 7)]
    keys = [k for k in keys if k[0] != drop_key]
    keys = [(k, STR, b"48") if k == key_as_string else (k, t, v) for k, t, v in keys]
    q, kvd = heads * hd, kv_heads * hd
    half = (rot or hd) // 2
    tens = [("output_norm.weight", T_F32, [dim], None), ("token_embd.weight", T_Q8_0, [dim, nv], None)]
    if factors:
        tens += [("rope_factors_long.weight", T_F32, [half], rng.uniform(4.0, 40.0, half)),
                 ("rope_factors_short.weight", T_F32, [half], rng.uniform(1.0, 3.0, half))]
    if rope_freqs:
        tens.append(("rope_freqs.weight", T_F32, [half], None))
    if untied:
        tens.append(("output.weight", T_Q8_0, [dim, nv], None))
    for l in range(layers):
        b = "blk.%d." % l
        tens += [(b + "attn_norm.weight", T_F32, [dim], None), (b + "attn_output.weight", T_Q8_0, [q, dim], None),
                 (b + "ffn_down.weight", T_Q8_0, [hidden, dim], None), (b + "ffn_norm.weight", T_F32, [dim], None),
                 (b + "ffn_up.weight", T_Q8_0, [dim, up_rows * hidden], None)]
        if split_qkv:
            tens += [(b + "attn_q.weight", T_Q8_0, [dim, q], None), (b + "attn_k.weight", T_Q8_0, [dim, kvd], None),
                     (b + "attn_v.weight", T_Q8_0, [dim, kvd], None)]
        else:
            tens.append((b + "attn_qkv.weight", T_Q8_0, [dim, q + 2 * kvd], None))
    make = {T_Q8_0: q8_tensor, T_Q4_K: q4k_tensor, T_Q6_K: q6k_tensor}
    data, infos = bytearray(), b""
    for name, t, dims, vals in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        if len(dims) == 1:
            v = rng.uniform(0.5, 1.5, dims[0]) if vals is None else vals
            data += np.asarray(v, np.float32).tobytes()
        else:
            for suffix, ty in (mtypes or {}).items():
                if name.endswith(suffix):
                    t = ty
            data += make[t](rng, dims[1], dims[0])
        infos += s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data)


E = "error: GGUF "
REFUSE = {
    "bad-phi3-rot.gguf": (dict(rot=40),
                          E + "phi3.rope.dimension_count is larger than the head or not a multiple of 16, "
                          "which is not supported"),
    "bad-phi3-rot2.gguf": (dict(rot=80),
                           E + "phi3.rope.dimension_count is larger than the head or not a multiple of 16, "
                           "which is not supported"),
    "bad-phi3-scale.gguf": (dict(extra_keys=[("phi3.rope.scaling.type", STR, b"yarn")]),
                            E + "file asks for RoPE scaling (rope.scaling.type), which is not supported"),
    "bad-phi3-keytype.gguf": (dict(key_as_string="phi3.rope.dimension_count"),
                              E + "metadata key phi3.rope.dimension_count is missing or has an unexpected type"),
    "bad-phi3-nokey.gguf": (dict(drop_key="phi3.embedding_length"),
                            E + "metadata key phi3.embedding_length is missing or has an unexpected type"),
    "bad-phi3-prefix.gguf": (dict(extra_keys=[("llama.block_count", U32, 2)]),
                             E + "metadata is malformed, or the file ends inside it"),
    "bad-phi3-qkv.gguf": (dict(split_qkv=True), E + "tensor blk.0.attn_qkv.weight is missing"),
    "bad-phi3-up.gguf": (dict(up_rows=1),
                         E + "tensor blk.0.ffn_up.weight does not have the shape the model's dimensions give"),
    "bad-phi3-freqs.gguf": (dict(rope_freqs=True),
                            E + "phi3 file with rope_freqs.weight, which llama.cpp's phi3 does not read"),
    "bad-phi3-pre.gguf": (dict(pre=b"jais"),
                          E + "tokenizer.ggml.pre names a pre-tokenizer the engine does not have "
                          "(it has llama-bpe, qwen2, deepseek-r1-qwen, smollm, refact, gpt-4o)"),
    "bad-phi3-template.gguf": (dict(template=b"{% for m in messages %}{{ m['content'] }}{% endfor %}"),
                               "error: the chat template in the GGUF file is none the engine knows "
                               "(Llama 3, ChatML, DeepSeek-R1, Mistral, Granite, Phi-4-mini, gpt-oss)"),
    "bad-phi2.gguf": (dict(arch=b"phi2"),
                      "error: not a Qwen3 or Qwen3.5 GGUF file (general.architecture is not qwen3 or qwen35)"),
}


# ---------------------------------------------------------------- checks
def run(cmd, timeout=1800):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def ids_of(err, tag):
    for line in err.split(b"\n"):
        if line.startswith(tag):
            v = line.split(b":", 1)[1].strip()
            return [int(t) for t in v.split(b",")] if v else []
    return None


def ready(eng, timeout=600):
    p = subprocess.Popen(eng + ["-c", "1024", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        hdr = p.stdout.read(8)
        n = struct.unpack("<I", hdr[:4])[0] if len(hdr) == 8 else 0
        pl = p.stdout.read(n)
    finally:
        p.stdin.close()
        p.wait(timeout)
    return hdr, pl


def slots_run(eng, prompt, n, timeout=900):
    """The prompt as two GENERATE requests to `eng --worker --slots 2`: on slots 0 and 1 together when
    READY grants two slots, else one after the other -> (slots, [(token ids, [(logprob, top ids)])] * 2),
    or an error string."""
    p = subprocess.Popen(eng + ["--worker", "--slots", "2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    out = {0: ([], []), 1: ([], [])}
    try:
        def read():
            h = p.stdout.read(8)
            if len(h) < 8:
                return None
            n_, ver, t, slot = struct.unpack("<IBBH", h)
            return t, slot, p.stdout.read(n_)
        f = read()
        if f is None or f[0] != T_READY or len(f[2]) not in (68, 72):
            return "no READY"
        slots = struct.unpack("<I", f[2][64:68])[0]
        body = generate_payload([seg_tokens(prompt)], max_tokens=n, top_n=5)

        def send(slot):
            p.stdin.write(struct.pack("<IBBH", len(body), 1, T_GENERATE, slot) + body)
            p.stdin.flush()
        send(0)
        if slots > 1:
            send(1)
        done = 0
        while done < 2:
            f = read()
            if f is None:
                return "worker ended early"
            t, slot, pl = f
            if slots == 1 and done == 1:
                slot = 1
            ids, lps = out[slot]
            if t == T_LOGPROBS:
                lp, k, _ = struct.unpack("<dII", pl[:16])
                top, o = [], 16
                for _ in range(k):
                    tid, nb, _tlp = struct.unpack("<IId", pl[o:o + 16])
                    top.append(tid)
                    o += 16 + nb
                lps.append((lp, top))
            elif t == T_TOKEN:
                ids.append(struct.unpack("<I", pl[:4])[0])
            elif t == T_DONE:
                done += 1
                if slots == 1 and done == 1:
                    send(0)
            else:
                return "frame 0x%x on slot %d" % (t, slot)
        return slots, out
    finally:
        p.stdin.close()
        p.wait(timeout)


def hf_reference(g):
    """tokenizers given the file's vocabulary and merges and the o200k expression, or None."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    toks = [t.decode() for t in g.kv["tokenizer.ggml.tokens"]]
    types = g.kv["tokenizer.ggml.token_type"]
    vocab = {}
    for i, t in enumerate(toks):
        if types[i] == 1:
            vocab.setdefault(t, i)
    bl = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False)
    tj = dict(version="1.0", truncation=None, padding=None, added_tokens=[], normalizer=None,
              pre_tokenizer=dict(type="Sequence", pretokenizers=[
                  dict(type="Split", pattern=dict(Regex=O200K_RE), behavior="Isolated", invert=False), bl]),
              post_processor=None, decoder=bl,
              model=dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="",
                         end_of_word_suffix="", fuse_unk=False, byte_fallback=False, ignore_merges=False,
                         vocab=vocab, merges=[m.decode().split(" ") for m in g.kv["tokenizer.ggml.merges"]]))
    return Tokenizer.from_str(json.dumps(tj))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--run", default="")
    ap.add_argument("--vocab-from")
    ap.add_argument("--texts", nargs="*", default=[])
    ap.add_argument("--random", type=int, default=12, help="random texts on the real vocabulary")
    ap.add_argument("--max-kl", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runner = shlex.split(a.run)
    bins = [b.split("=", 1) for b in a.bin]
    fails = 0

    def report(ok, what):
        nonlocal fails
        print("%s  %s" % ("PASS" if ok else "FAIL", what), flush=True)
        fails += 0 if ok else 1

    try:
        import jinja2  # noqa: F401
        have_jinja = True
    except ImportError:
        have_jinja = False

    files = [("synth-phi3.gguf", dict(), 256),
             ("synth-phi3-k.gguf", dict(shape=(256, 512, 2, 4, 2, 64), rot=None, orig=None, factors=False,
                                        attn_factor=False, untied=True,
                                        mtypes={"attn_qkv.weight": T_Q4_K, "ffn_up.weight": T_Q4_K,
                                                "attn_output.weight": T_Q4_K, "ffn_down.weight": T_Q6_K}),
              1024)]
    for name, kw, ctx in files:
        path = os.path.join(a.out, name)
        open(path, "wb").write(build(np.random.default_rng(a.seed), **kw))
        g = ga.GGUF(path)
        tok = arch_ref.Tokenizer(g)
        rng = np.random.default_rng(a.seed + 1)
        prompt = [int(t) for t in rng.integers(0, 900, 24)]
        refs_by_kv = {}
        for bname, bpath in bins:
            kv16 = bname.startswith("fast")         # --fast stores K and V rows in 16 bits by default
            eng = runner + [bpath, "-m", path, "-t", "2"]
            hdr, pl = ready(eng)
            want = [tok.id[t] for t in ("<|user|>", "<|end|>", "<|assistant|>", "<|system|>")] + [0, 0]
            w = struct.unpack("<%dI" % (len(pl) // 4), pl) if len(pl) % 4 == 0 else ()
            ok = len(hdr) == 8 and hdr[5] == 0x81 and len(pl) == 64 and w[9] == 10 and list(w[10:16]) == want \
                and list(w[5:7]) == [tok.id["<|end|>"], tok.id["<|endoftext|>"]] and w[2] == ctx
            report(ok, "%s %s ready: %s" % (name, bname, "kind 10 ids %s, context %d" % (want[:4], ctx) if ok
                                            else "header %r payload %r" % (hdr, w)))
            with tempfile.TemporaryDirectory() as td:
                lf = os.path.join(td, "logits.f32")
                rc, out, err = run(eng + ["--tokens", ",".join(map(str, prompt)), "-n", "6", "--print-tokens",
                                          "--dump-logits", lf])
                gen = ids_of(err, b"GEN_TOKENS:") if rc == 0 else None
                if rc != 0 or not os.path.exists(lf):
                    report(False, "%s %s logits: engine failed (%d): %r" % (name, bname, rc, err[-300:]))
                    continue
                e = np.fromfile(lf, np.float32).astype(np.float64)
                eb, diff = open(lf, "rb").read(), []
                variants = [("t1", ["-t", "1"]), ("t3", ["-t", "3"])]
                if not kv16:
                    variants.append(("no-batch", ["--no-batch-prompt"]))
                for tag, extra in variants:
                    vf = os.path.join(td, "logits-%s.f32" % tag)
                    rc, out, err = run((eng[:-2] + extra if tag != "no-batch" else eng + extra)
                                       + ["--tokens", ",".join(map(str, prompt)), "-n", "0", "--dump-logits", vf])
                    if rc != 0 or not os.path.exists(vf) or open(vf, "rb").read() != eb:
                        diff.append(tag)
                report(not diff, "%s %s same: logits at 1 and 3 threads%s: %s"
                       % (name, bname, "" if kv16 else " and with --no-batch-prompt",
                          "the 2-thread bytes" if not diff else "differ: %s" % ", ".join(diff)))
            if kv16 not in refs_by_kv:
                refs_by_kv[kv16] = arch_ref.forward(g, prompt, aq=True, verbose=False, kv16=kv16)
            ref = refs_by_kv[kv16]
            lp, le = arch_ref.logsm(ref), arch_ref.logsm(e[:len(ref)])
            kl = float((np.exp(lp) * (lp - le)).sum())
            same = int(np.argmax(e)) == int(np.argmax(ref))
            report(same and kl <= a.max_kl and len(e) == len(ref),
                   "%s %s logits: top token %s, KL %.2e" % (name, bname, "same" if same else "DIFFERENT", kl))
            if gen is None:
                report(False, "%s %s greedy: no GEN_TOKENS line: %r" % (name, bname, err[-300:]))
            else:
                seq, bad, checked, refs = list(prompt), [], 0, []
                for t in gen:
                    r = arch_ref.forward(g, seq, aq=True, verbose=False, kv16=kv16)
                    refs.append(arch_ref.logsm(r))
                    top2 = np.sort(r)[-2:]
                    if top2[1] - top2[0] >= 1e-3:
                        checked += 1
                        if int(np.argmax(r)) != t:
                            bad.append((len(seq), t, int(np.argmax(r))))
                    seq.append(t)
                report(not bad and checked > 0, "%s %s greedy: %d of %d tokens checked%s"
                       % (name, bname, checked, len(gen), ", differ at %s" % bad if bad else ""))
                res = slots_run(eng, prompt, len(gen))
                if isinstance(res, str):
                    report(False, "%s %s slots: %s" % (name, bname, res))
                else:
                    nslots, res = res
                    worst, why = 0.0, []
                    for slot, (ids, lps) in res.items():
                        if ids != gen or len(lps) != len(gen):
                            why.append("slot %d ids %s, CLI %s" % (slot, ids, gen))
                            continue
                        for j, (lp, top) in enumerate(lps):
                            worst = max(worst, abs(lp - refs[j][gen[j]]))
                            if not top or top[0] != gen[j]:
                                why.append("slot %d token %d top %s" % (slot, j, top))
                    report(not why and worst <= 0.05, "%s %s slots (%s): both requests the CLI's tokens, logprobs "
                           "within %.1e of the reference%s" % (name, bname, "side by side" if nslots > 1 else
                                                               "one slot", worst, "; " + "; ".join(why) if why else ""))
            if have_jinja and name == "synth-phi3.gguf":
                rc, out, err = run(eng + ["-p", CHAT, "-n", "1", "--print-tokens"])
                got, want = ids_of(err, b"PROMPT_TOKENS:"), tok.encode(arch_ref.chat_prompt(g, CHAT))
                report(rc == 0 and got == want, "%s %s chat%s" % (name, bname, "" if got == want else
                                                                  ": engine %s, reference %s" % (got, want)))
                for i, text in enumerate(TOK_TEXTS[:6]):
                    rc, out, err = run(eng + ["--raw", "-p", text, "-n", "1", "--print-tokens"])
                    got, want = ids_of(err, b"PROMPT_TOKENS:"), tok.encode(text, specials=False)
                    report(rc == 0 and got == want, "%s %s tok[%d]%s" % (name, bname, i, "" if got == want else
                                                                         ": engine %s, reference %s" % (got, want)))
            elif not have_jinja:
                print("SKIP  %s %s chat: no jinja2 package to render the template" % (name, bname))

    for f, (kw, line) in sorted(REFUSE.items()):
        path = os.path.join(a.out, f)
        open(path, "wb").write(build(np.random.default_rng(a.seed), **kw))
        for bname, bpath in bins:
            rc, out, err = run(runner + [bpath, "-m", path, "-p", "hello", "-n", "2"])
            # the x86 engine reads no SentencePiece file: its template list has no Mistral
            ok = err in (line.encode() + b"\n", line.replace("Mistral, ", "").encode() + b"\n")
            report(rc == 2 and out == b"" and ok,
                   "%s %s: exit 2, %r%s" % (f, bname, line, "" if ok else " (rc %d, %r)" % (rc, err)))

    if a.vocab_from:
        tokens, types, merges, template, eos = real_vocabulary(a.vocab_from)
        path = os.path.join(a.out, "synth-phi3-v.gguf")
        open(path, "wb").write(build(np.random.default_rng(a.seed), shape=(64, 96, 1, 1, 1, 64), rot=48,
                                     ctx=131072, orig=4096, vocab=(tokens, types, merges), template=template,
                                     eos=eos))
        g = ga.GGUF(path)
        tok = arch_ref.Tokenizer(g)
        hf = hf_reference(g)
        texts = list(TOK_TEXTS)
        from pretok_test import CASES
        texts += [c for c in CASES if c not in texts]
        rnd = random.Random(a.seed)
        texts += ["".join(rnd.choice(POOL) for _ in range(800)) for _ in range(a.random)]
        for fn in a.texts:                          # pieces of at most 1200 characters, cut at line ends
            cur = ""
            for line in open(fn, encoding="utf-8").read().splitlines(keepends=True):
                if cur and len(cur) + len(line) > 1200:
                    texts.append(cur)
                    cur = ""
                cur += line
            texts.append(cur)
        if hf is None:
            print("SKIP  synth-phi3-v.gguf tokenizers: no tokenizers package; the reference tokenizer only")
        else:
            bad = [t for t in texts if hf.encode(t, add_special_tokens=False).ids != tok.encode(t, specials=False)]
            report(not bad, "synth-phi3-v.gguf reference tokenizer against tokenizers on %d texts%s"
                   % (len(texts), "" if not bad else ": differ on %r" % bad[:3]))
        for bname, bpath in bins:
            eng = runner + [bpath, "-m", path, "-t", "2"]
            hdr, pl = ready(eng)
            want = [tok.id[t] for t in ("<|user|>", "<|end|>", "<|assistant|>", "<|system|>")] + [0, 0]
            w = struct.unpack("<%dI" % (len(pl) // 4), pl) if len(pl) == 64 else ()
            ok = len(pl) == 64 and w[1] == len(tokens) and w[9] == 10 and list(w[10:16]) == want \
                and list(w[5:7]) == [tok.id["<|end|>"], tok.id["<|endoftext|>"]] and w[2] == 1024
            report(ok, "synth-phi3-v.gguf %s ready: %s" % (bname, "ids %s" % want[:4] if ok else repr(w)))
            if have_jinja:
                rc, out, err = run(eng + ["-p", CHAT, "-n", "1", "--print-tokens"])
                got, want = ids_of(err, b"PROMPT_TOKENS:"), tok.encode(arch_ref.chat_prompt(g, CHAT))
                report(rc == 0 and got == want, "synth-phi3-v.gguf %s chat: %s" % (bname, got if got == want else
                                                 "engine %s, reference %s" % (got, want)))
            bad = []
            for text in texts:
                rc, out, err = run(eng + ["--raw", "-p", text, "-n", "1", "--print-tokens"])
                got, want = ids_of(err, b"PROMPT_TOKENS:"), tok.encode(text, specials=False)
                if rc != 0 or got != want:
                    bad.append((text, got, want))
            report(not bad, "synth-phi3-v.gguf %s tok: %d texts%s" % (bname, len(texts), "" if not bad else
                   ", %d differ: %r" % (len(bad), bad[:3])))
    print("%s: %d failure(s)" % ("FAIL" if fails else "PASS", fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
