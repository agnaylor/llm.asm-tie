#!/usr/bin/env python3
"""gemma_test.py -- Gemma 4's dense text architecture (GGUF gemma4) on small generated files.

  gemma_test.py --out DIR --bin NAME=PATH [--bin ...] [--native NAME=PATH ...]
                [--run "qemu-aarch64 -cpu max"] [--only CHECK,...] [--long N]

Writes into DIR the files below (python3 + numpy; the GGUF writer of
gen_gguf.py) and checks each engine binary on them against the numpy
forward pass and tokenizer of this script, written from llama.cpp's gemma4
graph (src/models/gemma4.cpp) and its gemma4 tokenizer (llama-vocab.cpp).
--bin binaries run under --run, --native ones without it (the x86 engine
beside the ARM64 builds under qemu); PATH may carry flags ("fastn=asm-llm
--fast-native"). A binary whose NAME starts with "fast" runs in fast mode:
checked against the reference, not byte for byte; those whose NAME starts
with "fastn" (--fast-native on either engine) must give each other's logits
byte for byte.

  synth-gm.gguf      dim 128, six layers in the pattern of the real files
                     (two sliding-window layers of heads 32 wide with 2 KV
                     heads, then a global layer of heads 64 wide with one KV
                     head and no attn_v), window 5, softcapping 3, a
                     vocabulary of 1024 made up here (SentencePiece-style
                     texts, merges, the 256 byte tokens, Gemma 4's special
                     tokens and chat template), all matrices Q8_0
  synth-gm-k.gguf    dim 256, attn_q, attn_k, attn_output, ffn_gate, ffn_up
                     Q4_K, attn_v Q5_K, ffn_down Q6_K, the embedding Q4_K:
                     attn_output, gate | up and the embedding stay Q4_K
                     rows, q | k | v and down become Q8_0 rows
  synth-gm-k2.gguf   the same shape, q | k | v and ffn_down Q4_K (kept),
                     attn_output Q6_K, ffn_up Q5_K beside a Q4_K ffn_gate,
                     the embedding Q6_K (converted)
  synth-gm-k3.gguf   the same shape, a Q4_K_M file's mix: attn_v and
                     ffn_down Q6_K beside Q4_K (q | k | v and down become
                     Q8_0 rows; --fast-native generates from copies, q | k
                     Q4_K + v Q6_K and down Q6_K)

  logits  --dump-all-logits of a prompt of 24 tokens (and on the first two
          files one of --long, default 1100, past the window and past one
          attention chunk of 512 positions) against the numpy forward pass
          with matmul inputs rounded to Q8_0 blocks; the exact binaries'
          logits the same bytes
  same    the logits and tokens of 8 tokens after a 41-token prompt, at 1
          and 3 threads, the same bytes for every exact binary
  chunk   a prompt read in chunks (1 and 3 threads) against one token at a
          time (--no-batch-prompt): the same final logits and tokens
  tok     --raw texts (spaces, newline runs, tabs, a byte with no token,
          digits, punctuation): the reference tokenizer's ids
  chat    -p TEXT: the ids of <bos><|turn>user\\n TEXT <turn|>\\n<|turn>model\\n
          <|channel>thought\\n<channel|>, as the file's template renders it
  refuse  per-layer embeddings (E2B / E4B), experts (26B-A4B), a missing
          key, KV rows of a global layer that do not fit, --kv q8: one
          line each (exit 2)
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
sys.path.insert(0, HERE)
from gen_gguf import (ARR, BOOL, F32, STR, T_BF16, T_F32, T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0, U32,  # noqa: E402
                      float_tensor, kv, q4k_tensor, q5k_tensor, q6k_tensor, q8_tensor, s)

ESC = "▁"
SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|turn>", "<turn|>", "<|channel>", "<channel|>",
            "<|think|>"]
USER_DEFINED = {"<|channel>", "<channel|>"}
TEMPLATE = (b"{{- bos_token -}}{%- for message in messages -%}{{- '<|turn>' + message['role'] + '\\n' -}}"
            b"{{- message['content'] | trim -}}{{- '<turn|>\\n' -}}{%- endfor -%}"
            b"{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- if not enable_thinking -%}"
            b"{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}{%- endif -%}")
WORDS = ["the", "hello", "world", "model", "user", "thought", "gemma", "engine", "token", "assembly", "cat",
         "dog", "and", "of", "in", "is", "it", "to", "on", "fast", "exact", "bytes", "same", "window"]


# ---------------------------------------------------------------------------- vocabulary
def vocabulary(n=1024):
    """Tokens (text, type), merges ("left right" in rank order): Gemma 4's layout in small."""
    toks = [(t, 4 if t in USER_DEFINED else 3) for t in SPECIALS]
    toks += [("<0x%02X>" % b, 6) for b in range(256)]
    seen = {t for t, _ in toks}
    merges = []

    def add(t):
        if t not in seen:
            seen.add(t)
            toks.append((t, 1))
    chars = [ESC, "\n", "\t"] + [chr(c) for c in range(33, 127)] + ["ä", "中"]
    for c in chars:
        add(c)
    add("\n\n")
    add("\n\n\n")                                   # a run that is a token but no merge makes
    merges.append("\n \n")
    for w in WORDS:                                 # ▁w, built left to right, and w alone
        for word in (ESC + w, w):
            cur = word[0]
            for ch in word[1:]:
                nxt = cur + ch
                if nxt not in seen:
                    merges.append(cur + " " + ch)
                    add(nxt)
                cur = nxt
    for a in "0123456789":                          # some digit pairs, a doubled ▁
        for b in "02468":
            if a + b not in seen:
                merges.append(a + " " + b)
                add(a + b)
    merges.append(ESC + " " + ESC)
    add(ESC + ESC)
    while len(toks) < n:
        toks.append(("<unused%d>" % (len(toks)), 5))
    return toks[:n], merges


def real_vocabulary(path):
    f = open(path, "rb")
    T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rd(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

    def rstr():
        (n,) = rd("Q")
        return f.read(n)

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("IQ")
            return [rval(et) for _ in range(n)]
        return rd(T[t])[0]
    f.read(4)
    _, _, nkv = rd("IQQ")
    out = {}
    for _ in range(nkv):
        k = rstr().decode()
        (t,) = rd("I")
        out[k] = rval(t)
    toks = [(t.decode("utf-8", "surrogateescape"), y) for t, y in
            zip(out["tokenizer.ggml.tokens"], out["tokenizer.ggml.token_type"])]
    merges = [m.decode("utf-8", "surrogateescape") for m in out["tokenizer.ggml.merges"]]
    return toks, merges, out["tokenizer.chat_template"]


class Tok:
    """llama.cpp's gemma4 tokenizer: spaces as U+2581, the text cut into runs of
    newlines and the rest, a newline run that is a token taken whole, BPE by merge
    rank over UTF-8 characters (lowest rank, then leftmost), symbols that are no
    token as their <0xNN> byte tokens."""

    def __init__(self, toks, merges):
        self.id = {}
        for i, (t, _) in enumerate(toks):
            self.id[t] = i                          # the later id of a text, as the engine's hash
        self.rank = {}
        for r, m in enumerate(merges):
            a, b = m.split(" ", 1) if not m.startswith(" ") else (m[0], m[2:])
            self.rank.setdefault((a, b), r)
        self.toks = toks

    def bpe(self, word):
        sym = list(word)
        while True:
            best = None
            for i in range(len(sym) - 1):
                r = self.rank.get((sym[i], sym[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            i = best[1]
            sym[i:i + 2] = [sym[i] + sym[i + 1]]
        return sym

    def encode(self, text):
        text = text.replace(" ", ESC)
        out = []
        i = 0
        while i < len(text):
            j = i
            nl = text[i] == "\n"
            while j < len(text) and (text[j] == "\n") == nl:
                j += 1
            word = text[i:j]
            i = j
            if nl and word in self.id:
                out.append(self.id[word])
                continue
            for sy in self.bpe(word):
                if sy in self.id:
                    out.append(self.id[sy])
                else:
                    out += [self.id["<0x%02X>" % b] for b in sy.encode("utf-8", "surrogateescape")]
        return out


# ---------------------------------------------------------------------------- the file
def arr(key, et, items):
    out = s(key.encode()) + struct.pack("<IIQ", ARR, et, len(items))
    if et == BOOL:
        return out + bytes(1 if x else 0 for x in items)
    if et == STR:
        return out + b"".join(s(x) for x in items)
    if et == F32:
        return out + np.asarray(items, dtype="<f4").tobytes()
    return out + np.asarray(items, dtype="<u4").tobytes()


def build(rng, dim=128, hidden=256, pattern=(1, 1, 0, 1, 1, 0), heads=4, kvs=2, hds=32, kvg=1, hdg=64,
          window=5, softcap=3.0, vocab=None, merges=None, template=TEMPLATE, types=None, drop_key=None,
          extra=(), kvg_override=None, no_v_global=True, ctx=4096, ple=0, shared=0, moe=None, drop_tensor=None):
    """A gemma4 GGUF file in bytes. types: {kind: GGUF type} for the matrices (default Q8_0).
    hidden: one width or one per layer; ple: per-layer embedding width (E2B / E4B), shared: layers
    at the end that read another layer's KV; moe: (experts, used, width) for 26B-A4B's layers."""
    types = types or {}
    hid = list(hidden) if isinstance(hidden, (list, tuple)) else [hidden] * len(pattern)
    if vocab is None:
        vocab, merges = vocabulary()
    L = len(pattern)
    kvh = [kvs if p else (kvg_override or kvg) for p in pattern]
    keys = [
        (b"general.architecture", STR, b"gemma4"),
        (b"gemma4.block_count", U32, L), (b"gemma4.context_length", U32, ctx),
        (b"gemma4.embedding_length", U32, dim),
        (b"gemma4.attention.head_count", U32, heads),
        (b"gemma4.rope.freq_base", F32, 1000000.0), (b"gemma4.rope.freq_base_swa", F32, 10000.0),
        (b"gemma4.attention.layer_norm_rms_epsilon", F32, 1e-6),
        (b"gemma4.attention.key_length", U32, hdg), (b"gemma4.attention.value_length", U32, hdg),
        (b"gemma4.final_logit_softcapping", F32, softcap), (b"gemma4.attention.sliding_window", U32, window),
        (b"gemma4.attention.shared_kv_layers", U32, shared), (b"gemma4.embedding_length_per_layer_input", U32, ple),
        (b"gemma4.attention.key_length_swa", U32, hds), (b"gemma4.attention.value_length_swa", U32, hds),
        (b"gemma4.rope.dimension_count", U32, hdg), (b"gemma4.rope.dimension_count_swa", U32, hds),
        (b"tokenizer.ggml.model", STR, b"gemma4"),
        (b"tokenizer.ggml.bos_token_id", U32, 2), (b"tokenizer.ggml.eos_token_id", U32, 1),
        (b"tokenizer.chat_template", STR, template),
        (b"tokenizer.ggml.add_space_prefix", BOOL, False), (b"tokenizer.ggml.add_bos_token", BOOL, True),
    ] + list(extra)
    if moe:
        keys += [(b"gemma4.expert_count", U32, moe[0]), (b"gemma4.expert_used_count", U32, moe[1]),
                 (b"gemma4.expert_feed_forward_length", U32, moe[2])]
    blobs = []
    for k, t, v in keys:
        if k == drop_key:
            continue
        blobs.append(kv(k.decode(), t, v))
    if len(set(hid)) == 1:
        blobs.append(kv("gemma4.feed_forward_length", U32, hid[0]))
    else:
        blobs.append(arr("gemma4.feed_forward_length", U32, hid))
    if drop_key != b"gemma4.attention.head_count_kv":
        blobs.append(arr("gemma4.attention.head_count_kv", U32, kvh))
    if drop_key != b"gemma4.attention.sliding_window_pattern":
        blobs.append(arr("gemma4.attention.sliding_window_pattern", BOOL, [bool(p) for p in pattern]))
    blobs.append(arr("tokenizer.ggml.tokens", STR, [t.encode("utf-8", "surrogateescape") for t, _ in vocab]))
    blobs.append(arr("tokenizer.ggml.scores", F32, [0.0] * len(vocab)))
    blobs.append(arr("tokenizer.ggml.token_type", 5, [y for _, y in vocab]))
    blobs.append(arr("tokenizer.ggml.merges", STR, [m.encode("utf-8", "surrogateescape") for m in merges]))

    tensors = []                                    # (name, dims, type, bytes)

    def mat(name, M, K, kind, E=0):
        if name == drop_tensor:
            return
        t = types.get(kind, {"router": T_F32, "ple_proj": T_BF16}.get(kind, T_Q8_0))
        mk = {T_Q8_0: q8_tensor, T_Q4_K: q4k_tensor, T_Q6_K: q6k_tensor, T_Q5_K: q5k_tensor,
              T_F32: float_tensor("<f4"), T_BF16: float_tensor("bf16")}[t]
        if E:
            tensors.append((name, (K, M, E), t, mk(rng, M * E, K)))
        else:
            tensors.append((name, (K, M), t, mk(rng, M, K)))

    def vec(name, n, lo=0.6, hi=1.4):
        if name == drop_tensor:
            return
        tensors.append((name, (n,), T_F32, rng.uniform(lo, hi, n).astype("<f4").tobytes()))
    V = len(vocab)
    mat("token_embd.weight", V, dim, "emb")
    if ple:
        mat("per_layer_token_embd.weight", V, ple * L, "ple_emb")
        mat("per_layer_model_proj.weight", ple * L, dim, "ple_proj")
        vec("per_layer_proj_norm.weight", ple)
    vec("output_norm.weight", dim)
    nrot = int(hdg * 0.25 / 2)
    ff = np.array([1.0] * nrot + [1e30] * (hdg // 2 - nrot), dtype="<f4")
    tensors.append(("rope_freqs.weight", (hdg // 2,), T_F32, ff.tobytes()))
    for l, p in enumerate(pattern):
        hd = hds if p else hdg
        kv_n = kvh[l]
        b = "blk.%d." % l
        vec(b + "attn_norm.weight", dim)
        vec(b + "attn_q_norm.weight", hd)
        vec(b + "attn_k_norm.weight", hd)
        vec(b + "ffn_norm.weight", dim)
        vec(b + "post_attention_norm.weight", dim)
        vec(b + "post_ffw_norm.weight", dim)
        tensors.append((b + "layer_output_scale.weight", (1,), T_F32,
                        np.array([rng.uniform(0.5, 1.5)], dtype="<f4").tobytes()))
        mat(b + "attn_q.weight", heads * hd, dim, "q")
        mat(b + "attn_k.weight", kv_n * hd, dim, "k")
        if p or not no_v_global:
            mat(b + "attn_v.weight", kv_n * hd, dim, "v")
        mat(b + "attn_output.weight", dim, heads * hd, "o")
        mat(b + "ffn_gate.weight", hid[l], dim, "gate")
        mat(b + "ffn_up.weight", hid[l], dim, "up")
        mat(b + "ffn_down.weight", dim, hid[l], "down")
        if moe:
            E, _, F = moe
            vec(b + "pre_ffw_norm_2.weight", dim)
            vec(b + "post_ffw_norm_1.weight", dim)
            vec(b + "post_ffw_norm_2.weight", dim)
            vec(b + "ffn_gate_inp.scale", dim)
            mat(b + "ffn_gate_inp.weight", E, dim, "router")
            mat(b + "ffn_gate_up_exps.weight", 2 * F, dim, "gu_exps", E)
            mat(b + "ffn_down_exps.weight", dim, F, "down_exps", E)
            vec(b + "ffn_down_exps.scale", E, 0.5, 1.5)
        if ple:
            mat(b + "inp_gate.weight", ple, dim, "ple_gate")
            mat(b + "proj.weight", dim, ple, "ple_out")
            vec(b + "post_norm.weight", dim)
    head = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(blobs)) + b"".join(blobs)
    off = 0
    tinfo = b""
    for name, dims, t, data in tensors:
        tinfo += s(name.encode()) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        tinfo += struct.pack("<IQ", t, off)
        off += (len(data) + 31) // 32 * 32
    out = head + tinfo
    out += b"\0" * ((-len(out)) % 32)
    for _, _, _, data in tensors:
        out += data + b"\0" * ((-len(data)) % 32)
    return out


# ---------------------------------------------------------------------------- reference
class G:
    """The tensors of a gemma4 file as the engine computes with them: a matrix
    whose tensors are all Q4_K (q | k | v, attn_output, gate | up, ffn_down)
    with the file's Q4_K values, and so the embedding (the LM head) when it is
    Q4_K; every other one in Q8_0 rows (the K-quants through gguf_to_asmbin.py's
    conversion, the one both loaders have); vectors as they are; float64."""

    def __init__(self, path):
        sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
        import gguf_to_asmbin as ga
        self.ga = ga
        self.g = ga.GGUF(path)
        self.kv = {k: (v.decode() if isinstance(v, bytes) and k != "tokenizer.chat_template" else v)
                   for k, v in self.g.kv.items()}
        self.t = self.g.tensors
        self.cache = {}

    def native(self, name):
        """The loaders' rule: Q4_K rows where every tensor of the matrix is Q4_K."""
        group = {"attn_q": ("attn_q", "attn_k", "attn_v"), "attn_k": ("attn_q", "attn_k", "attn_v"),
                 "attn_v": ("attn_q", "attn_k", "attn_v"), "ffn_gate": ("ffn_gate", "ffn_up"),
                 "ffn_up": ("ffn_gate", "ffn_up"), "attn_output": ("attn_output",), "ffn_down": ("ffn_down",)}
        if name == "token_embd.weight" or name.endswith("_exps.weight"):
            return self.t[name][1] == T_Q4_K
        parts = name.split(".")
        if len(parts) != 4 or parts[0] != "blk" or parts[2] not in group:
            return False
        names = ["blk.%s.%s.weight" % (parts[1], k) for k in group[parts[2]]]
        return all(self.t[n][1] == T_Q4_K for n in names if n in self.t)

    def get(self, name):
        if name in self.cache:
            return self.cache[name]
        dims, ty, off = self.t[name]
        if ty == T_F32 and len(dims) == 1:
            n = int(np.prod(dims))
            w = np.frombuffer(bytes(self.g.raw(name, 4 * n)), "<f4").astype(np.float64)
        elif len(dims) == 3:                        # stacked experts: [E, rows, K]
            K, M, E = dims
            self.g.tensors[name] = ([K, M * E], ty, off)
            rows, wt = self.ga.rows_for(self.g, name, M * E, K, q4k_to_q8=not self.native(name))
            self.g.tensors[name] = (dims, ty, off)
            w = self.ga.dequant(rows, wt, K).astype(np.float64).reshape(E, M, K)
        elif ty == T_F32 and name.endswith("ffn_gate_inp.weight"):   # the router: float32 as it is
            K, M = dims
            w = np.frombuffer(bytes(self.g.raw(name, 4 * K * M)), "<f4").astype(np.float64).reshape(M, K)
        else:
            K, M = dims
            rows, wt = self.ga.rows_for(self.g, name, M, K, q4k_to_q8=not self.native(name))
            w = self.ga.dequant(rows, wt, K).astype(np.float64)
        self.cache[name] = w
        return w


def act_quant(x):
    s_ = x.shape
    b = x.reshape(-1, 32)
    m = np.abs(b).max(axis=1, keepdims=True)
    d = (m / 127.0).astype(np.float16).astype(np.float64)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0)
    q = np.clip(np.rint(b * inv), -127, 127)
    return (q * d).reshape(s_)


def rms(x, w=None, eps=1e-6):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y * w if w is not None else y


def rope(x, pos, theta, ff=None):
    """NeoX halves over the whole head (x: [n, hd]); frequencies divided by ff."""
    hd = x.shape[-1]
    inv = theta ** (-np.arange(0, hd, 2) / hd)
    if ff is not None:
        inv = inv / ff
    a = pos * inv
    c, sn = np.cos(a), np.sin(a)
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return np.concatenate([x1 * c - x2 * sn, x2 * c + x1 * sn], axis=-1)


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def forward(g, ids, quant=True):
    """Logits after each position of ids (llama.cpp's gemma4 graph, float64)."""
    kv = g.kv
    L = kv["gemma4.block_count"]
    dim = kv["gemma4.embedding_length"]
    heads = kv["gemma4.attention.head_count"]
    kvh = kv["gemma4.attention.head_count_kv"]
    pat = kv["gemma4.attention.sliding_window_pattern"]
    win = kv["gemma4.attention.sliding_window"]
    hds, hdg = kv["gemma4.attention.key_length_swa"], kv["gemma4.attention.key_length"]
    cap = kv.get("gemma4.final_logit_softcapping", 0.0)
    eps = kv["gemma4.attention.layer_norm_rms_epsilon"]
    aq = act_quant if quant else (lambda v: v)
    E = g.get("token_embd.weight")
    ff = g.get("rope_freqs.weight")
    n = len(ids)
    x = E[ids] * float(np.float32(np.sqrt(np.float32(dim))))
    ple = kv.get("gemma4.embedding_length_per_layer_input", 0)
    S = L - kv.get("gemma4.attention.shared_kv_layers", 0)
    nexp = kv.get("gemma4.expert_count", 0)
    if ple:
        # llama.cpp project_per_layer_inputs: rmsnorm(W x, eps * dim) * (w / sqrt 2) + row * sqrt(ple) / sqrt 2
        pp = (aq(x) @ g.get("per_layer_model_proj.weight").T).reshape(n, L, ple)
        pw = g.get("per_layer_proj_norm.weight") * float(np.float32(1) / np.sqrt(np.float32(2)))
        pp = rms(pp, pw, eps * dim)
        tsc = float(np.float32(np.sqrt(np.float32(ple))) / np.sqrt(np.float32(2)))
        pin = pp + g.get("per_layer_token_embd.weight")[ids].reshape(n, L, ple) * tsc
    kvs = {}
    for l in range(L):
        b = "blk.%d." % l
        swa = bool(pat[l])
        hd = hds if swa else hdg
        nk = kvh[l] if isinstance(kvh, list) else kvh
        h = rms(x, g.get(b + "attn_norm.weight"), eps)
        q = aq(h) @ g.get(b + "attn_q.weight").T
        q = rms(q.reshape(n, heads, hd), g.get(b + "attn_q_norm.weight"), eps)
        theta = kv["gemma4.rope.freq_base_swa"] if swa else kv["gemma4.rope.freq_base"]
        pos = np.arange(n)[:, None, None]
        q = rope(q, pos, theta, None if swa else ff)
        if l < S:
            k = aq(h) @ g.get(b + "attn_k.weight").T
            v = aq(h) @ g.get(b + "attn_v.weight").T if (b + "attn_v.weight") in g.t else k.copy()
            k = rms(k.reshape(n, nk, hd), g.get(b + "attn_k_norm.weight"), eps)
            v = rms(v.reshape(n, nk, hd), None, eps)
            k = rope(k, pos, theta, None if swa else ff)
            kvs[l] = (k, v)
        else:                                       # the KV of layer S - 2 (sliding) or S - 1 (global)
            k, v = kvs[S - (2 if swa else 1)]
        att = np.zeros((n, heads, hd))
        g_ = heads // nk
        for p in range(n):
            lo = max(0, p - win + 1) if swa else 0
            for hh in range(heads):
                sc = k[lo:p + 1, hh // g_] @ q[p, hh]
                sc = np.exp(sc - sc.max())
                sc /= sc.sum()
                att[p, hh] = sc @ v[lo:p + 1, hh // g_]
        o = aq(att.reshape(n, heads * hd)) @ g.get(b + "attn_output.weight").T
        x = x + rms(o, g.get(b + "post_attention_norm.weight"), eps)
        h2 = rms(x, g.get(b + "ffn_norm.weight"), eps)
        gt = aq(h2) @ g.get(b + "ffn_gate.weight").T
        up = aq(h2) @ g.get(b + "ffn_up.weight").T
        d = aq(gelu_tanh(gt) * up) @ g.get(b + "ffn_down.weight").T
        if nexp:
            d = rms(d, g.get(b + "post_ffw_norm_1.weight"), eps)
            K_ = kv["gemma4.expert_used_count"]
            F = kv["gemma4.expert_feed_forward_length"]
            xr = rms(x, None, eps) * float(np.float32(1) / np.sqrt(np.float32(dim))) * g.get(b + "ffn_gate_inp.scale")
            lg = xr @ g.get(b + "ffn_gate_inp.weight").T            # [n, E], float32 router
            xe = aq(rms(x, g.get(b + "pre_ffw_norm_2.weight"), eps))
            gu, dn = g.get(b + "ffn_gate_up_exps.weight"), g.get(b + "ffn_down_exps.weight")
            dsc = g.get(b + "ffn_down_exps.scale")
            mo = np.zeros((n, dim))
            for p in range(n):
                sel = sorted(range(nexp), key=lambda e: (-lg[p, e], e))[:K_]
                w = np.exp(lg[p, sel] - lg[p].max())
                w = w / w.sum()
                for j, e in enumerate(sel):
                    a2 = gu[e] @ xe[p]
                    he = aq(gelu_tanh(a2[:F]) * a2[F:])
                    mo[p] += (dn[e] @ he) * dsc[e] * w[j]
            d = d + rms(mo, g.get(b + "post_ffw_norm_2.weight"), eps)
        x = x + rms(d, g.get(b + "post_ffw_norm.weight"), eps)
        if ple:
            gp = aq(x) @ g.get(b + "inp_gate.weight").T
            gp = aq(gelu_tanh(gp) * pin[:, l])
            x = x + rms(gp @ g.get(b + "proj.weight").T, g.get(b + "post_norm.weight"), eps)
        x = x * g.get(b + "layer_output_scale.weight")[0]
    z = aq(rms(x, g.get("output_norm.weight"), eps)) @ E.T
    if cap:
        z = cap * np.tanh(z / cap)
    return z


# ---------------------------------------------------------------------------- engine runs
def run(cmd, timeout=1800):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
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
    """The KL divergence of the engine's distribution from the reference's
    (matmul inputs rounded to Q8_0 blocks as the engine's int8 kernels do). The
    engine rounds in float32 where the reference computes in float64, and a
    small random model amplifies such differences at some positions, so the
    bound is the reference's own distance from its unrounded forward pass:
    median and 95th percentile over the positions at most three times that
    (and the mean at most twice, at least 1e-3). A wrong window, RoPE or scale
    is orders of magnitude off. The argmax must agree where the reference's top
    two are further apart than four times the largest change of a logit
    between the rounded and the unrounded reference at that position."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", action="append", default=[], help="NAME=PATH [FLAGS]")
    ap.add_argument("--run", default="")
    ap.add_argument("--native", action="append", default=[], help="NAME=PATH, run without --run (x86 beside ARM)")
    ap.add_argument("--only", default="")
    ap.add_argument("--long", type=int, default=1100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    bins = [(b.split("=", 1)[0], shlex.split(a.run) + shlex.split(b.split("=", 1)[1])) for b in a.bin]
    bins += [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in a.native]
    rng = np.random.default_rng(7)
    vocab, merges = vocabulary()
    files = {}
    p = os.path.join(a.out, "synth-gm.gguf")
    open(p, "wb").write(build(rng, vocab=vocab, merges=merges))
    files["gm"] = p
    p = os.path.join(a.out, "synth-gm-k.gguf")
    open(p, "wb").write(build(rng, dim=256, hidden=512, heads=8, vocab=vocab, merges=merges, softcap=30.0,
                              types={"q": T_Q4_K, "k": T_Q4_K, "v": T_Q5_K, "o": T_Q4_K, "gate": T_Q4_K,
                                     "up": T_Q4_K, "down": T_Q6_K, "emb": T_Q4_K}))
    files["gm-k"] = p
    p = os.path.join(a.out, "synth-gm-k2.gguf")
    open(p, "wb").write(build(rng, dim=256, hidden=512, heads=8, vocab=vocab, merges=merges, softcap=30.0,
                              types={"q": T_Q4_K, "k": T_Q4_K, "v": T_Q4_K, "o": T_Q6_K, "gate": T_Q4_K,
                                     "up": T_Q5_K, "down": T_Q4_K, "emb": T_Q6_K}))
    files["gm-k2"] = p
    p = os.path.join(a.out, "synth-gm-k3.gguf")
    open(p, "wb").write(build(rng, dim=256, hidden=512, heads=8, vocab=vocab, merges=merges, softcap=30.0,
                              types={"q": T_Q4_K, "k": T_Q4_K, "v": T_Q6_K, "o": T_Q4_K, "gate": T_Q4_K,
                                     "up": T_Q4_K, "down": T_Q6_K, "emb": T_Q4_K}))
    files["gm-k3"] = p
    # E2B / E4B in small: per-layer embeddings, global KV rows wider than the sliding ones, v in
    # every layer, the last three layers on the KV of layers 3 (sliding) and 4 (global), the
    # shared layers' feed-forward twice as wide
    ple_kw = dict(pattern=(1, 0, 1, 1, 0, 1, 1, 0), heads=4, kvs=1, hds=32, kvg=1, hdg=64, no_v_global=False,
                  hidden=[256] * 5 + [512] * 3, ple=64, shared=3)
    p = os.path.join(a.out, "synth-gm-ple.gguf")
    open(p, "wb").write(build(rng, vocab=vocab, merges=merges, **ple_kw))
    files["gm-ple"] = p
    # 26B-A4B in small: 8 experts of width 96 (three Q8_0 blocks), 2 per token, beside the dense
    # feed-forward (the shared expert)
    moe_kw = dict(hidden=160, moe=(8, 2, 96))
    p = os.path.join(a.out, "synth-gm-moe.gguf")
    open(p, "wb").write(build(rng, vocab=vocab, merges=merges, **moe_kw))
    files["gm-moe"] = p
    # the 4-bit files' mixes: experts' gate | up Q4_K (kept), down Q8_0, dense Q4_K; and an E4B
    # Q4_K_M file's: Q4_K embedding, Q5_K per-layer embeddings, BF16 projection, F32 inp_gate /
    # proj, attn_v and ffn_down Q6_K beside Q4_K
    p = os.path.join(a.out, "synth-gm-moek.gguf")
    open(p, "wb").write(build(rng, dim=256, hidden=256, heads=8, vocab=vocab, merges=merges, softcap=30.0,
                              moe=(8, 2, 96), types={"q": T_Q4_K, "k": T_Q4_K, "o": T_Q4_K, "gate": T_Q4_K,
                                                     "up": T_Q4_K, "gu_exps": T_Q4_K, "emb": T_Q4_K}))
    files["gm-moek"] = p
    plk = dict(ple_kw, hidden=[512] * 5 + [1024] * 3, heads=8)
    p = os.path.join(a.out, "synth-gm-plek.gguf")
    open(p, "wb").write(build(rng, dim=256, vocab=vocab, merges=merges, softcap=30.0, **plk,
                              types={"q": T_Q4_K, "k": T_Q4_K, "v": T_Q6_K, "o": T_Q4_K, "gate": T_Q4_K,
                                     "up": T_Q4_K, "down": T_Q6_K, "emb": T_Q4_K, "ple_emb": T_Q5_K,
                                     "ple_gate": T_F32, "ple_out": T_F32}))
    files["gm-plek"] = p
    tok = Tok(vocab, merges)
    V = len(vocab)
    fails = 0
    want = lambda c: only is None or c in only   # noqa: E731

    if want("tok"):
        texts = ["hello world", "the  model\n\n\nis fast", "\tgemma engine 2024!", "tab\tand\nnewline\n",
                 "café 中文", "   leading spaces", "trailing   ", "a\n\n\n\nb", "", "x"]
        for name, eng in bins:
            for t in texts:
                if not t:
                    continue
                got = print_tokens(eng, files["gm"], t)
                exp = [2] + tok.encode(t)
                if got != exp:
                    print("FAIL tok %s %r: %s, reference %s" % (name, t, got, exp))
                    fails += 1
            print("ok   tok %s: %d texts" % (name, len(texts) - 1))
    if want("chat"):
        for name, eng in bins:
            t = "hello world"
            got = print_tokens(eng, files["gm"], t, raw=False)
            ids = tok.id
            exp = ([ids["<bos>"], ids["<|turn>"]] + tok.encode("user\n" + t) +
                   [ids["<turn|>"]] + tok.encode("\n") + [ids["<|turn>"]] + tok.encode("model\n") +
                   [ids["<|channel>"]] + tok.encode("thought\n") + [ids["<channel|>"]])
            if got != exp:
                print("FAIL chat %s: %s, want %s" % (name, got, exp))
                fails += 1
            else:
                print("ok   chat %s" % name)
    if want("logits"):
        for key in ("gm", "gm-k", "gm-k2", "gm-k3", "gm-ple", "gm-moe", "gm-moek", "gm-plek"):
            g = G(files[key])
            prng = np.random.default_rng(11)
            for n in ((24, a.long) if key in ("gm", "gm-k", "gm-ple") else (24, 200) if key == "gm-moe" else (24,)):
                if n <= 0:
                    continue
                ids = [2] + list(prng.integers(266, 400, n - 1))
                ref = forward(g, ids)
                refnq = forward(g, ids, quant=False)
                got = {}
                for name, eng in bins:
                    out = os.path.join(a.out, "lg-%s-%s-%d.f32" % (key, name, n))
                    lg, so, se = engine_logits(eng, files[key], ids, out)
                    got[name] = lg.tobytes()
                    if not compare("logits %s %s n=%d" % (name, key, n), ref, refnq, lg, V):
                        fails += 1
                # every --fast-native binary (NAME fastn*, both engines): the same bytes
                fn = {k: v for k, v in got.items() if k.startswith("fastn")}
                if len(fn) > 1:
                    if len(set(fn.values())) > 1:
                        print("FAIL fast-native %s n=%d: %s differ" % (key, n, ", ".join(fn)))
                        fails += 1
                    else:
                        print("ok   fast-native %s n=%d: %s byte-identical" % (key, n, ", ".join(fn)))
                # every binary in exact mode (all but a fast build, NAME fast*): the same bytes
                got = {k: v for k, v in got.items() if not k.startswith("fast")}
                bad = [k for k, v in got.items() if v != next(iter(got.values()))]
                if bad:
                    print("FAIL exact %s n=%d: %s differ from %s" % (key, n, bad, next(iter(got))))
                    fails += 1
                elif len(got) > 1:
                    print("ok   exact %s n=%d: %s byte-identical" % (key, n, ", ".join(got)))
    if want("same"):
        res = {}
        ids = [2] + list(range(300, 340))
        for name, eng in bins:
            for t in (1, 3):
                out = os.path.join(a.out, "same-%s-%d.f32" % (name, t))
                lg, so, se = engine_logits(eng, files["gm"], ids, out, threads=t, n=8)
                res[(name, t)] = (lg.tobytes(), so)
        # each binary at 1 and 3 threads; the exact ones (all but fast*) also with each other
        bad = [k for k, v in res.items() if v != res[(k[0], 1)]]
        ex = [k for k in res if not k[0].startswith("fast")]
        bad += [k for k in ex if res[k] != res[ex[0]]]
        if bad:
            print("FAIL same: %s differ" % sorted(set(bad)))
            fails += 1
        else:
            print("ok   same: %d runs, the same logits and tokens" % len(res))
    if want("chunk"):
        # a prompt read in chunks (1 and 3 threads) against one token at a time
        # (--no-batch-prompt): the same final logits and tokens; the exact
        # binaries also with each other
        for key in ("gm", "gm-k", "gm-k2", "gm-k3", "gm-ple", "gm-moe", "gm-moek", "gm-plek"):
            for n in ((2, 33, 129, 600) if key in ("gm", "gm-k", "gm-ple") else (33, 129)):
                prng = np.random.default_rng(100 + n)
                ids = ",".join(map(str, [2] + list(prng.integers(266, 400, n - 1))))
                res = {}
                for name, eng in bins:
                    for tag, extra in (("chunks1", ["-t", "1"]), ("chunks3", ["-t", "3"]),
                                       ("tokens", ["-t", "2", "--no-batch-prompt"])):
                        out = os.path.join(a.out, "chunk-%s-%s-%d-%s.f32" % (key, name, n, tag))
                        rc, so, se = run(eng + ["-m", files[key], "--tokens", ids, "-n", "6",
                                                "--dump-logits", out, "--print-tokens"] + extra)
                        gen = [l for l in (so + se).decode(errors="replace").splitlines() if l.startswith("GEN_TOKENS:")]
                        res[(name, tag)] = (open(out, "rb").read() if rc == 0 else b"", gen)
                # (a fast build reads Q4_K rows in a chunk with its own arithmetic, llama.cpp's
                # q8_K: there its chunks need only agree with each other at any thread count)
                fq = lambda k: k[0].startswith("fast") and key != "gm"   # noqa: E731
                bad = [k for k, v in res.items() if not v[0] or not v[1] or
                       (v != res[(k[0], "chunks1" if fq(k) else "tokens")] and not (fq(k) and k[1] == "tokens"))]
                ex = [k for k in res if not k[0].startswith("fast")]
                bad += [k for k in ex if res[k] != res[ex[0]]]
                if bad:
                    print("FAIL chunk %s n=%d: %s differ" % (key, n, sorted(set(bad))))
                    fails += 1
                else:
                    print("ok   chunk %s n=%d: %d runs, the same logits and tokens" % (key, n, len(res)))
    if want("refuse"):
        cases = [
            ("ple", dict(ple=48), "per-layer embeddings"),
            ("moe", dict(moe=(8, 9, 96)), "experts"),
            ("moe-w", dict(moe=(8, 2, 100)), "experts"),
            ("moe-nokey", dict(moe=(8, 2, 96), drop_key=b"gemma4.expert_used_count"), "expert_used_count"),
            ("moe-split", dict(moe=(8, 2, 96), drop_tensor="blk.0.ffn_gate_up_exps.weight"), "ffn_gate_up_exps"),
            ("ple-t", dict(ple=64, drop_tensor="blk.1.inp_gate.weight"), "inp_gate"),
            ("shared", dict(shared=2), "layer shapes"),
            ("nokey", dict(drop_key=b"gemma4.attention.sliding_window"), "sliding_window"),
            ("fit", dict(kvg_override=3), "layer shapes"),
        ]
        for tag, kw, needle in cases:
            p = os.path.join(a.out, "bad-gm-%s.gguf" % tag)
            data = build(rng, vocab=vocab, merges=merges, **kw)
            open(p, "wb").write(data)
            for name, eng in bins:
                rc, so, se = run(eng + ["-m", p, "-p", "x", "-n", "1"])
                msg = se.decode(errors="replace")
                if rc != 2 or needle not in msg:
                    print("FAIL refuse %s %s: exit %d, %r" % (tag, name, rc, msg[:200]))
                    fails += 1
                else:
                    print("ok   refuse %s %s: %s" % (tag, name, msg.strip()))
        # --kv q8: Gemma 4 keeps its own KV store (32- or 16-bit): refused on both engines
        for name, eng in bins:
            rc, so, se = run(eng + ["-m", files["gm"], "-p", "x", "-n", "1", "--kv", "q8"])
            msg = se.decode(errors="replace")
            if rc != 2 or "--kv q8: not for this model" not in msg:
                print("FAIL refuse kv-q8 %s: exit %d, %r" % (name, rc, msg[:200]))
                fails += 1
            else:
                print("ok   refuse kv-q8 %s: %s" % (name, msg.strip()))
    print("FAILED" if fails else "PASS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
