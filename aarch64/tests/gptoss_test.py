#!/usr/bin/env python3
"""gptoss_test.py -- OpenAI's gpt-oss architecture (GGUF gpt-oss) on small generated files.

  gptoss_test.py --out DIR --bin NAME=PATH [--bin ...] [--native NAME=PATH ...]
                 [--run "qemu-aarch64 -cpu max"] [--only CHECK,...] [--long N]
                 [--vocab-from REAL.gguf]

Writes into DIR the files below (python3 + numpy; the GGUF writer of
gen_gguf.py) and checks each engine binary on them against the numpy
forward pass of this script, written from llama.cpp's gpt-oss graph
(src/models/openai-moe.cpp, build_moe_ffn with LLM_FFN_SWIGLU_OAI_MOE and
LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT, ggml's rope_yarn and its soft
max with sinks) and against scripts/arch_ref.py's tokenizer (o200k). --bin
binaries run under --run, --native ones without it (the x86 engine beside
the ARM64 builds under qemu); PATH may carry flags. A binary whose NAME
starts with "fast" runs in fast mode and is held to the reference only; the
others (exact mode) must give each other's logits byte for byte.

  synth-go.gguf      dim 192, four layers (sliding-window, full, sliding,
                     full; window 5), 4 heads of 64 with 2 KV heads, q, k,
                     v and attention-output biases, attention sinks, YaRN
                     RoPE (base 150000, factor 32, original context 4096,
                     beta 32 / 1), 8 experts of width 160, 4 per token,
                     MXFP4 expert matrices with F32 biases, an F32 router
                     with a bias, Q8_0 attention matrices and an untied Q8_0
                     output.weight; a vocabulary of 1100 made up here with
                     gpt-oss's special tokens and its chat template
  synth-go-z.gguf    dim 128, experts of width 96 (no whole group of four
                     blocks), 32 experts, 4 per token, MXFP4 scale bytes
                     from 100 to 149 and 0 / 1 (subnormal scales), blocks of
                     zero codes with any scale byte

  logits  --dump-all-logits of a prompt of 24 tokens (and on synth-go.gguf
          one of --long, default 700, past one attention chunk of 512
          positions) against the numpy forward pass with matmul inputs
          rounded to Q8_0 blocks; the exact binaries' logits the same bytes
  same    the logits and tokens of 8 tokens after a 41-token prompt, at 1
          and 3 threads, the same bytes for every exact binary
  chunk   a prompt read in chunks (1 and 3 threads) against one token at a
          time (--no-batch-prompt): the same final logits and tokens
  chat    -p TEXT: the ids of the file's template rendered by jinja2 (the
          system message with the date TIE_DATE gives)
  tok     --raw texts: the reference tokenizer's ids
  refuse  broken gpt-oss files, each refused with its one line (exit 2)

--vocab-from REAL.gguf (a gpt-oss GGUF file, or only its first megabytes:
the key / value table is read) adds synth-go-v.gguf: dim 64 with the real
file's 201,088 tokens, 446,189 merges, special tokens and template; tok and
chat run on it too.
"""
import argparse
import math
import os
import shlex
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
sys.path.insert(0, HERE)
import arch_ref  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402
from gen_gguf import ARR, F32, I32, STR, T_F32, T_Q8_0, U32, b2u, kv, q8_tensor, s  # noqa: E402

T_MXFP4 = 39
TEMPLATE = open(os.path.join(HERE, "gptoss_chat_template.jinja"), "rb").read()
SPECIALS = [b"<|startoftext|>", b"<|endoftext|>", b"<|reserved_200000|>", b"<|reserved_200001|>", b"<|return|>",
            b"<|constrain|>", b"<|reserved_200004|>", b"<|channel|>", b"<|start|>", b"<|end|>", b"<|message|>",
            b"<|reserved_200009|>", b"<|reserved_200010|>", b"<|reserved_200011|>", b"<|call|>"]
SPECIAL_AT = 1000
VOCAB = 1100
DATE = "2026-12-08"
KVALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float64)
TOK_TEXTS = [
    "Hello world", "it's IT'S they'll we'Re I'M you'd can't", "HELLOworld helloWorld XMLHttpRequest",
    "The year 2024 had 366 days; 1234567 is 1,234,567.", "  leading,\ttabs\nand\n\n\nnewlines   ",
    "def f(x):\n    return x**2 + 1  # comment\n", "café 中文 \U0001F600!", "<|start|> is text here",
]


# ---------------------------------------------------------------- files
def vocabulary(rng):
    """tokens, types, merges: the 256 bytes at their values, merges of common characters and of the
    harmony words from 256 on, gpt-oss's special tokens (CONTROL) from 1000 on, UNUSED entries after."""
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
    merges, seen, ids, nxt = [], {tokens[i] for i in raw}, {raw[i]: i for i in raw}, 256

    def word(text):
        nonlocal nxt
        cur = text[:1]
        for ch in text[1:]:
            nw = cur + bytes([ch])
            if nw not in ids:
                put(nxt, nw)
                ids[nw] = nxt
                merges.append(tokens[ids[cur]] + b" " + tokens[ids[bytes([ch])]])
                seen.add(tokens[nxt])
                nxt += 1
            cur = nw
    for w in (b"system", b"user", b"assistant", b"analysis", b"final", b"commentary", b" the", b" model"):
        word(w)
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
    return k["tokenizer.ggml.tokens"], k["tokenizer.ggml.token_type"], k["tokenizer.ggml.merges"]


def mxfp4_tensor(rng, M, K, edge=False):
    """Random MXFP4 blocks (an E8M0 scale byte, 16 bytes of 4-bit codes). edge: scale bytes from 100 to
    149, every 11th block with scale byte 0 or 1 (a subnormal float32 scale), every 7th block of zero
    codes with a scale byte from 0 to 200 (llama.cpp's kernels, as the engine's, multiply the block's
    zero total by the scale times the activations' scale: past 2^127 that is NaN in both)."""
    n = K // 32
    if edge:
        e = rng.integers(100, 150, (M, n, 1), dtype=np.uint8)
        t = (np.arange(M * n).reshape(M, n) % 11) == 5
        e[t, 0] = rng.integers(0, 2, int(t.sum()), dtype=np.uint8)
    else:
        lo = int(round(128 - 2 - math.log2(math.sqrt(K))))
        e = rng.integers(lo - 2, lo + 1, (M, n, 1), dtype=np.uint8)
    q = rng.integers(0, 256, (M, n, 16), dtype=np.uint8)
    if edge:
        z = (np.arange(M * n).reshape(M, n) % 7) == 3
        q[z] = 0
        e[z, 0] = rng.integers(0, 201, int(z.sum()), dtype=np.uint8)
    return np.concatenate([e, q], axis=2).tobytes()


def build(rng, dim=192, heads=4, kvh=2, hd=64, layers=4, experts=8, used=4, ffn=160, window=5, ctx=4096,
          vocab=None, template=TEMPLATE, edge=False, drop_key=None, extra_keys=(), key_as_string=None,
          drop_tensor=None, retype=None, scaling=b"yarn", pattern=None, ebad=None):
    tokens, types, merges = vocab or vocabulary(rng)
    nv = len(tokens)
    p = "gpt-oss."
    keys = [("general.architecture", STR, b"gpt-oss"), ("general.name", STR, b"synthetic gpt-oss"),
            (p + "block_count", U32, layers), (p + "context_length", U32, ctx), (p + "embedding_length", U32, dim),
            (p + "feed_forward_length", U32, ffn), (p + "attention.head_count", U32, heads),
            (p + "attention.head_count_kv", U32, kvh), (p + "rope.scaling.type", STR, scaling),
            (p + "rope.scaling.factor", F32, 32.0), (p + "rope.scaling.original_context_length", U32, 4096),
            (p + "rope.scaling.yarn_beta_fast", F32, 32.0), (p + "rope.scaling.yarn_beta_slow", F32, 1.0),
            (p + "rope.freq_base", F32, 150000.0), (p + "attention.layer_norm_rms_epsilon", F32, 1e-5),
            (p + "expert_count", U32, experts), (p + "expert_used_count", U32, used),
            (p + "attention.key_length", U32, hd), (p + "attention.value_length", U32, hd),
            (p + "attention.sliding_window", U32, window), (p + "expert_feed_forward_length", U32, ffn)]
    keys += list(extra_keys)
    keys += [("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, b"gpt-4o"),
             ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, types)),
             ("tokenizer.ggml.merges", ARR, (STR, merges)),
             ("tokenizer.ggml.bos_token_id", U32, tokens.index(b"<|startoftext|>")),
             ("tokenizer.ggml.eos_token_id", U32, tokens.index(b"<|return|>")),
             ("tokenizer.ggml.padding_token_id", U32, tokens.index(b"<|endoftext|>")),
             ("tokenizer.chat_template", STR, template), ("general.file_type", U32, 38)]
    keys = [k for k in keys if k[0] != drop_key]
    keys = [(k, STR, b"64") if k == key_as_string else (k, t, v) for k, t, v in keys]
    q, kvd = heads * hd, kvh * hd
    tens = [("output.weight", T_Q8_0, [dim, nv], None), ("output_norm.weight", T_F32, [dim], None),
            ("token_embd.weight", T_Q8_0, [dim, nv], None)]
    for l in range(layers):
        b = "blk.%d." % l
        tens += [(b + "attn_k.bias", T_F32, [kvd], "bias"), (b + "attn_k.weight", T_Q8_0, [dim, kvd], None),
                 (b + "attn_norm.weight", T_F32, [dim], None), (b + "attn_output.bias", T_F32, [dim], "bias"),
                 (b + "attn_output.weight", T_Q8_0, [q, dim], None), (b + "attn_q.bias", T_F32, [q], "bias"),
                 (b + "attn_q.weight", T_Q8_0, [dim, q], None), (b + "attn_sinks.weight", T_F32, [heads], "sink"),
                 (b + "attn_v.bias", T_F32, [kvd], "bias"), (b + "attn_v.weight", T_Q8_0, [dim, kvd], None),
                 (b + "ffn_down_exps.bias", T_F32, [dim, experts], "bias"),
                 (b + "ffn_down_exps.weight", T_MXFP4, [ffn, dim, experts], None),
                 (b + "ffn_gate_exps.bias", T_F32, [ffn, experts], "bias"),
                 (b + "ffn_gate_exps.weight", T_MXFP4, [dim, ffn, experts], None),
                 (b + "ffn_gate_inp.bias", T_F32, [experts], "bias"),
                 (b + "ffn_gate_inp.weight", T_F32, [dim, experts], "router"),
                 (b + "ffn_up_exps.bias", T_F32, [ffn, experts], "bias"),
                 (b + "ffn_up_exps.weight", T_MXFP4, [dim, ffn, experts], None),
                 (b + "post_attention_norm.weight", T_F32, [dim], None)]
    tens = [t for t in tens if t[0] != drop_tensor]
    data, infos = bytearray(), b""
    for name, t, dims, kind in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        n = int(np.prod(dims))
        if t == T_F32:
            if kind == "bias":
                v = rng.normal(0, 0.1, n)
            elif kind == "sink":
                v = rng.normal(0, 1.5, n)
            elif kind == "router":
                v = rng.normal(0, 1.0 / math.sqrt(dims[0]), n)
            else:
                v = rng.uniform(0.5, 1.5, n)
            data += np.asarray(v, np.float32).tobytes()
        elif t == T_MXFP4:
            blob = mxfp4_tensor(rng, dims[1] * dims[2], dims[0], edge=edge)
            if ebad is not None and name.endswith(ebad[0]):
                b2 = bytearray(blob)
                b2[17 * 5] = ebad[1]
                b2[17 * 5 + 1] = 0x77
                blob = bytes(b2)
            data += blob
        else:
            data += q8_tensor(rng, dims[1], dims[0])
        if name == retype:
            t = retype_to(t)
        infos += s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data)


def retype_to(t):
    return T_MXFP4 if t == T_Q8_0 else T_Q8_0


# ---------------------------------------------------------------- reference
class G:
    """The tensors of a gpt-oss file as the engine computes with them: Q8_0 matrices (the file's rows),
    MXFP4 expert matrices with their exact values (2 * E2M1 code times 2^(e - 128)), F32 vectors; float64."""

    def __init__(self, path):
        self.g = ga.GGUF(path)
        self.kv = {k: (v.decode() if isinstance(v, bytes) and k != "tokenizer.chat_template" else v)
                   for k, v in self.g.kv.items()}
        self.t = self.g.tensors
        self.cache = {}

    def get(self, name):
        if name in self.cache:
            return self.cache[name]
        dims, ty, off = self.t[name]
        n = int(np.prod(dims))
        if ty == T_F32:
            w = np.frombuffer(bytes(self.g.raw(name, 4 * n)), "<f4").astype(np.float64).reshape(dims[::-1])
        elif ty == T_MXFP4:
            blk = np.frombuffer(bytes(self.g.raw(name, n // 32 * 17)), np.uint8).reshape(-1, 17)
            e = blk[:, 0].astype(np.int64)
            sc = np.where(e < 2, np.ldexp(1.0, -128) * (1 << e), np.ldexp(1.0, e - 128))
            lo, hi = KVALUES[blk[:, 1:] & 15], KVALUES[blk[:, 1:] >> 4]
            w = (np.concatenate([lo, hi], axis=1) * sc[:, None]).reshape(dims[::-1])
        else:
            K, M = dims
            rows, wt = ga.rows_for(self.g, name, M, K)
            w = ga.dequant(rows, wt, K).astype(np.float64)
        self.cache[name] = w
        return w


def act_quant(x):
    s_ = x.shape
    b = x.reshape(-1, 32)
    m = np.abs(b).max(axis=1, keepdims=True)
    d = (m / 127.0).astype(np.float32).astype(np.float64)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0)
    q = np.clip(np.rint(b * inv), -127, 127)
    return (q * d).reshape(s_)


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def yarn_tables(kv, n, hd):
    """cos, sin [n, hd / 2] of ggml's rope_yarn for the file's keys (ext_factor 1, attn_factor 1)."""
    p = "gpt-oss."
    base = kv[p + "rope.freq_base"]
    fs = 1.0 / kv[p + "rope.scaling.factor"]
    orig = kv[p + "rope.scaling.original_context_length"]
    bf, bs = kv[p + "rope.scaling.yarn_beta_fast"], kv[p + "rope.scaling.yarn_beta_slow"]

    def corr(beta):
        return hd * math.log(orig / (beta * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = max(0.0, math.floor(corr(bf))), min(hd - 1.0, math.ceil(corr(bs)))
    i = np.arange(hd // 2)
    ramp = 1 - np.clip((i - lo) / max(0.001, hi - lo), 0, 1)
    inv = base ** (-2.0 * i / hd)
    mix = fs * (1 - ramp) + ramp
    ms = 1.0 + 0.1 * math.log(1.0 / fs)
    if kv.get(p + "rope.scaling.type", "none") != "yarn":
        mix, ms = np.ones_like(mix), 1.0
    a = np.arange(n)[:, None] * (inv * mix)[None, :]
    return np.cos(a) * ms, np.sin(a) * ms


def rope(x, c, sn):
    """NeoX halves: x [n, heads, hd], c / sn [n, hd / 2]."""
    h = x.shape[-1] // 2
    c, sn = c[:, None, :], sn[:, None, :]
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * c - x2 * sn, x2 * c + x1 * sn], axis=-1)


def swiglu_oai(g, u, alpha=1.702, limit=7.0):
    x = np.minimum(g, limit)
    y = np.clip(u, -limit, limit)
    return x / (1 + np.exp(-alpha * x)) * (y + 1)


def forward(g, ids, quant=True, routes=None):
    """Logits after each position of ids (llama.cpp's gpt-oss graph, float64). routes: a list that gets
    the experts each (position, layer) picks, in rank order."""
    kv = g.kv
    p = "gpt-oss."
    L, dim = kv[p + "block_count"], kv[p + "embedding_length"]
    heads, nk, hd = kv[p + "attention.head_count"], kv[p + "attention.head_count_kv"], kv[p + "attention.key_length"]
    win, eps = kv[p + "attention.sliding_window"], kv[p + "attention.layer_norm_rms_epsilon"]
    E, K = kv[p + "expert_count"], kv[p + "expert_used_count"]
    aq = act_quant if quant else (lambda v: v)
    n = len(ids)
    x = g.get("token_embd.weight")[ids].copy()
    c, sn = yarn_tables(kv, n, hd)
    for l in range(L):
        b = "blk.%d." % l
        swa = l % 2 == 0
        h = rms(x, g.get(b + "attn_norm.weight"), eps)
        hq = aq(h)
        q = hq @ g.get(b + "attn_q.weight").T + g.get(b + "attn_q.bias")
        k = hq @ g.get(b + "attn_k.weight").T + g.get(b + "attn_k.bias")
        v = hq @ g.get(b + "attn_v.weight").T + g.get(b + "attn_v.bias")
        q = rope(q.reshape(n, heads, hd), c, sn)
        k = rope(k.reshape(n, nk, hd), c, sn)
        v = v.reshape(n, nk, hd)
        sink = g.get(b + "attn_sinks.weight")
        att = np.zeros((n, heads, hd))
        gr = heads // nk
        for t in range(n):
            lo = max(0, t - win + 1) if swa else 0
            for hh in range(heads):
                sc = (k[lo:t + 1, hh // gr] @ q[t, hh]) / math.sqrt(hd)
                m = max(sc.max(), sink[hh])
                e = np.exp(sc - m)
                att[t, hh] = (e / (e.sum() + math.exp(sink[hh] - m))) @ v[lo:t + 1, hh // gr]
        o = aq(att.reshape(n, heads * hd)) @ g.get(b + "attn_output.weight").T + g.get(b + "attn_output.bias")
        x = x + o
        h2 = rms(x, g.get(b + "post_attention_norm.weight"), eps)
        lg = h2 @ g.get(b + "ffn_gate_inp.weight").T + g.get(b + "ffn_gate_inp.bias")
        gw, uw, dw = g.get(b + "ffn_gate_exps.weight"), g.get(b + "ffn_up_exps.weight"), g.get(b + "ffn_down_exps.weight")
        gb, ub, db = g.get(b + "ffn_gate_exps.bias"), g.get(b + "ffn_up_exps.bias"), g.get(b + "ffn_down_exps.bias")
        hq2 = aq(h2)
        out = np.zeros_like(x)
        for t in range(n):
            sel = sorted(range(E), key=lambda e_: (-lg[t, e_], e_))[:K]
            if routes is not None:
                routes.append(sel)
            w = np.exp(lg[t, sel] - lg[t, sel].max())
            w /= w.sum()
            for wi, e_ in zip(w, sel):
                a = swiglu_oai(gw[e_] @ hq2[t] + gb[e_], uw[e_] @ hq2[t] + ub[e_])
                out[t] += wi * (dw[e_] @ aq(a) + db[e_])
        x = x + out
    return aq(rms(x, g.get("output_norm.weight"), eps)) @ g.get("output.weight").T


def chat_reference(tok, g, text):
    """The file's template, rendered by jinja2 as llama.cpp renders it (strftime_now = DATE)."""
    try:
        import jinja2
    except ImportError:
        return None
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["strftime_now"] = lambda fmt: DATE
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(g.g.kv["tokenizer.chat_template"].decode())
    rendered = tpl.render(messages=[{"role": "user", "content": text}], add_generation_prompt=True)
    return tok.encode(rendered)


# ---------------------------------------------------------------- engine runs
def run(cmd, timeout=1800):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout, env=dict(os.environ, TIE_DATE=DATE))
    return r.returncode, r.stdout, r.stderr


def engine_logits(eng, model, ids, out, threads=1, n=0, extra=()):
    cmd = eng + ["-m", model, "--tokens", ",".join(map(str, ids)), "-n", str(n), "-t", str(threads),
                 "--dump-all-logits", out] + list(extra)
    rc, so, se = run(cmd)
    if rc != 0:
        raise SystemExit("engine failed (%d): %s\n%s" % (rc, " ".join(cmd), se.decode(errors="replace")))
    return np.fromfile(out, dtype="<f4"), so, se


def print_tokens(eng, model, text, raw=True):
    cmd = eng + ["-m", model, "-p", text, "-n", "0", "--print-tokens"] + (["--raw"] if raw else [])
    rc, so, se = run(cmd)
    if rc != 0:
        raise SystemExit("engine failed (%d): %s" % (rc, se.decode(errors="replace")))
    for line in (so + se).decode(errors="replace").splitlines():
        if line.startswith("PROMPT_TOKENS:"):
            return [int(x) for x in line.split(":", 1)[1].replace(",", " ").split()]
    raise SystemExit("no token line from --print-tokens:\n" + (so + se).decode(errors="replace"))


def lsm(z):
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def kl(a, b):
    la, lb = lsm(a), lsm(b)
    return float((np.exp(la) * (la - lb)).sum())


def compare(name, ref, refnq, eng, V):
    """KL of the engine's distribution from the reference's (matmul inputs rounded to Q8_0 blocks as the
    engine's int8 kernels do), bounded by the reference's own distance from its unrounded pass (as
    gemma_test.py); the argmax must agree where the reference's top two are clearly apart."""
    n = ref.shape[0]
    eng = eng.reshape(-1, V).astype(np.float64)
    if eng.shape[0] != n:
        print("FAIL %s: %d positions of logits, want %d" % (name, eng.shape[0], n))
        return False
    d = np.array([kl(ref[p], eng[p]) for p in range(n)])
    q = np.array([kl(ref[p], refnq[p]) for p in range(n)])
    md, mq = np.median(d), max(np.median(q), 1e-6)
    pd, pq = np.percentile(d, 95), max(np.percentile(q, 95), 1e-5)
    ok = d.mean() <= max(1e-3, 2 * q.mean()) and md <= 3 * mq and pd <= 3 * pq
    checked = bad = 0
    for p in range(n):
        top = np.sort(ref[p])[-2:]
        if top[1] - top[0] > max(0.05, 4 * np.abs(ref[p] - refnq[p]).max()):
            checked += 1
            bad += int(np.argmax(eng[p]) != np.argmax(ref[p]))
    ok = ok and bad == 0
    print("%s %s: %d positions, KL mean / median / p95 %.1e / %.1e / %.1e (reference rounded or not: "
          "%.1e / %.1e / %.1e); argmax %d of %d differ" % ("ok  " if ok else "FAIL", name, n, d.mean(), md, pd,
                                                           q.mean(), mq, pq, bad, checked))
    return ok


E_ = "error: GGUF "
REFUSE = {
    "bad-go-scale.gguf": (dict(scaling=b"linear"),
                          E_ + "file asks for RoPE scaling (rope.scaling.type), which is not supported"),
    "bad-go-nokey.gguf": (dict(drop_key="gpt-oss.attention.sliding_window"),
                          E_ + "metadata key gpt-oss.attention.sliding_window is missing or has an unexpected type"),
    "bad-go-keytype.gguf": (dict(key_as_string="gpt-oss.expert_count"),
                            E_ + "metadata key gpt-oss.expert_count is missing or has an unexpected type"),
    "bad-go-sinks.gguf": (dict(drop_tensor="blk.1.attn_sinks.weight"), E_ + "tensor blk.1.attn_sinks.weight is missing"),
    "bad-go-obias.gguf": (dict(drop_tensor="blk.0.attn_output.bias"), E_ + "tensor blk.0.attn_output.bias is missing"),
    "bad-go-dense.gguf": (dict(retype="blk.0.attn_q.weight"),
                          E_ + "tensor blk.0.attn_q.weight has type MXFP4, which is not supported"),
    "bad-go-experts.gguf": (dict(experts=300, used=4),
                            "error: unsupported mixture of experts (needs 1 to 256 experts, 1 to 16 of them per "
                            "token, expert widths a multiple of 32 up to 4096)"),
    "bad-go-template.gguf": (dict(template=b"{% for m in messages %}{{ m['content'] }}{% endfor %}"),
                             "error: the chat template in the GGUF file is none the engine knows "
                             "(Llama 3, ChatML, DeepSeek-R1, Mistral, Granite, Phi-4-mini, gpt-oss)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", action="append", default=[], help="NAME=PATH [FLAGS]")
    ap.add_argument("--run", default="")
    ap.add_argument("--native", action="append", default=[], help="NAME=PATH, run without --run")
    ap.add_argument("--only", default="")
    ap.add_argument("--long", type=int, default=700)
    ap.add_argument("--vocab-from", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    bins = [(b.split("=", 1)[0], shlex.split(a.run) + shlex.split(b.split("=", 1)[1])) for b in a.bin]
    bins += [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in a.native]
    rng = np.random.default_rng(5)
    vocab = vocabulary(rng)
    files = {}
    p = os.path.join(a.out, "synth-go.gguf")
    open(p, "wb").write(build(rng, vocab=vocab))
    files["go"] = p
    p = os.path.join(a.out, "synth-go-z.gguf")
    open(p, "wb").write(build(rng, vocab=vocab, edge=True, experts=32, used=4, dim=128, ffn=96))
    files["go-z"] = p
    if a.vocab_from:
        p = os.path.join(a.out, "synth-go-v.gguf")
        open(p, "wb").write(build(rng, vocab=real_vocabulary(a.vocab_from), dim=64, ffn=64, layers=2, experts=4,
                                  used=2))
        files["go-v"] = p
    V = len(vocab[0])
    fails = 0
    want = lambda c: only is None or c in only   # noqa: E731

    if want("tok"):
        for key in [k for k in ("go", "go-v") if k in files]:
            tok = arch_ref.Tokenizer(ga.GGUF(files[key]))
            for name, eng in bins:
                bad = 0
                for t in TOK_TEXTS:
                    got = print_tokens(eng, files[key], t)
                    exp = tok.raw(t)
                    if got != exp:
                        print("FAIL tok %s %s %r: %s, reference %s" % (key, name, t, got, exp))
                        bad += 1
                fails += bad
                if not bad:
                    print("ok   tok %s %s: %d texts" % (key, name, len(TOK_TEXTS)))
    if want("chat"):
        for key in [k for k in ("go", "go-v") if k in files]:
            g = G(files[key])
            tok = arch_ref.Tokenizer(g.g)
            for text in ("What is the capital of France?", "hello  world\n\nok"):
                exp = chat_reference(tok, g, text)
                if exp is None:
                    print("SKIP chat (no jinja2)")
                    break
                for name, eng in bins:
                    got = print_tokens(eng, files[key], text, raw=False)
                    if got != exp:
                        print("FAIL chat %s %s %r: %s, want %s" % (key, name, text, got, exp))
                        fails += 1
                    else:
                        print("ok   chat %s %s %r: %d ids" % (key, name, text, len(got)))
    if want("logits"):
        for key in ("go", "go-z"):
            g = G(files[key])
            Vk = len(g.kv["tokenizer.ggml.tokens"])
            prng = np.random.default_rng(11)
            for n in ((24, a.long) if key == "go" else (24,)):
                if n <= 0:
                    continue
                ids = list(prng.integers(256, 900, n))
                ref = forward(g, ids)
                refnq = forward(g, ids, quant=False)
                got = {}
                for name, eng in bins:
                    out = os.path.join(a.out, "lg-%s-%s-%d.f32" % (key, name, n))
                    lg, so, se = engine_logits(eng, files[key], ids, out)
                    got[name] = lg.tobytes()
                    if not compare("logits %s %s n=%d" % (name, key, n), ref, refnq, lg, Vk):
                        fails += 1
                ex = {k: v for k, v in got.items() if not k.startswith("fast")}
                bad = [k for k, v in ex.items() if v != next(iter(ex.values()))]
                if bad:
                    print("FAIL exact %s n=%d: %s differ from %s" % (key, n, bad, next(iter(ex))))
                    fails += 1
                elif len(ex) > 1:
                    print("ok   exact %s n=%d: %s byte-identical" % (key, n, ", ".join(ex)))
    if want("same"):
        res = {}
        ids = list(range(300, 341))
        for name, eng in bins:
            for t in (1, 3):
                out = os.path.join(a.out, "same-%s-%d.f32" % (name, t))
                lg, so, se = engine_logits(eng, files["go"], ids, out, threads=t, n=8)
                res[(name, t)] = (lg.tobytes(), so)
        bad = [k for k, v in res.items() if v != res[(k[0], 1)]]
        ex = [k for k in res if not k[0].startswith("fast")]
        bad += [k for k in ex if res[k] != res[ex[0]]]
        if bad:
            print("FAIL same: %s differ" % sorted(set(bad)))
            fails += 1
        else:
            print("ok   same: %d runs, the same logits and tokens" % len(res))
    if want("chunk"):
        for key in ("go", "go-z"):
            for n in ((2, 33, 129, 600) if key == "go" else (33, 129)):
                prng = np.random.default_rng(100 + n)
                ids = ",".join(map(str, prng.integers(256, 900, n)))
                res = {}
                for name, eng in bins:
                    for tag, extra in (("chunks1", ["-t", "1"]), ("chunks3", ["-t", "3"]),
                                       ("tokens", ["-t", "2", "--no-batch-prompt"])):
                        out = os.path.join(a.out, "chunk-%s-%s-%d-%s.f32" % (key, name, n, tag))
                        rc, so, se = run(eng + ["-m", files[key], "--tokens", ids, "-n", "6",
                                                "--dump-logits", out, "--print-tokens"] + extra)
                        gen = [l for l in (so + se).decode(errors="replace").splitlines() if l.startswith("GEN_TOKENS:")]
                        res[(name, tag)] = (open(out, "rb").read() if rc == 0 else b"", gen)
                bad = [k for k, v in res.items() if not v[0] or not v[1] or v != res[(k[0], "tokens")]]
                ex = [k for k in res if not k[0].startswith("fast")]
                bad += [k for k in ex if res[k] != res[ex[0]]]
                if bad:
                    print("FAIL chunk %s n=%d: %s differ" % (key, n, sorted(set(bad))))
                    fails += 1
                else:
                    print("ok   chunk %s n=%d: %d runs, the same logits and tokens" % (key, n, len(res)))
    if want("refuse"):
        for fname, (kw, line) in REFUSE.items():
            p = os.path.join(a.out, fname)
            open(p, "wb").write(build(np.random.default_rng(3), vocab=vocab, **kw))
            for name, eng in bins:
                rc, so, se = run(eng + ["-m", p, "-p", "x", "-n", "1"])
                msg = se.decode(errors="replace").strip()
                if rc != 2 or msg.splitlines()[-1:] != [line]:
                    print("FAIL refuse %s %s: exit %d, %r (want %r)" % (fname, name, rc, msg[-300:], line))
                    fails += 1
                else:
                    print("ok   refuse %s %s" % (fname, name))
    print("FAILED" if fails else "PASS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
