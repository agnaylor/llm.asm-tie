#!/usr/bin/env python3
"""
ref_kev.py -- numpy reference of a Kev decision model (github.com/jaredpalmer/kev:
a LoRA adapter and a pointer head over a frozen Qwen3.5 base), for checking
the exporter, the engines and the server. Reads the files itself (kevfiles.py);
no torch, none of Kev's code.

Two weight sources, one forward pass (whole rows at a time):

  --base DIR --kev DIR      float32: the Hugging Face base weights with the
                            adapter merged, W + (B @ A) * alpha / r, and the
                            head from head.pt. This is the reference for Kev's
                            own published per-question logits.
  --asmbin F --head F.kev   the exported model: Q8_0 weights, and every Q8_0
                            product quantizes its input the way the engines do
                            (as scripts/qwen35/ref_asmbin.py), head from the
                            sidecar file. This is the reference for an engine.

Input, one of:
  --suite FILE.jsonl [--golden rows.json] [--pick N | --every K | --index I,J]
      records of a Kev evaluation suite (state + questions + label); with
      --golden the logits are compared with Kev's recorded ones (rows.json of
      a benchmark run: raw logits at temperature 1).
  --ids FILE.jsonl
      lines of an earlier --out file: reuse their token ids (no tokenizer
      needed), e.g. to run the quantized reference on the same rows.

Packing (kev/model.py `encode`, `rows_of`): every piece of text is tokenized on
its own, `<|name|>` rewritten to `<¦name¦>` first; a row is
  <|fim_prefix|> state  <|fim_middle|> instruction  (<|box_start|> option <|box_end|>)*  <|fim_suffix|>
at positions 0..n-1, one row per question. h = final-norm hidden state;
logit_j = (k(h at option j's <|box_end|>) . q(h at <|fim_suffix|>)) / sqrt(head_dim),
divided by the temperature only when probabilities are formed.

The tokenizer is the Hugging Face `tokenizers` package reading --tokenizer
(default: tokenizer.json of --kev, which is what transformers builds from the
base's files: it also has <think>, <tool_call> ... as single tokens).

Output (--out, one JSON line per question, appended; indexes already in the
file are skipped, so a run can be resumed): index, id, question, ids (row
token ids), n_state, opt_pos, decide_pos, logits, and with --golden
golden_logits. --hidden DIR also writes DIR/<index>-<question#>.npy: the
hidden vectors at the option ends and at <decide>, float32 [K + 1, dim].
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kevfiles  # noqa: E402

f32 = np.float32


def silu(x):
    return (x / (1.0 + np.exp(-x))).astype(f32)


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(f32)


def rms(x, w, eps):
    """x * rsqrt(mean(x^2) + eps) * w over the last axis (w holds 1 + weight)"""
    m = np.mean(x.astype(np.float64) ** 2, -1, keepdims=True)
    return (x / np.sqrt(m + eps) * w).astype(f32)


class Float32Weights:
    """Hugging Face safetensors (+ LoRA) as float32 matrices in the engine's
    fused arrangement (scripts/ASMBIN_V3.md), norms with the 1 + w baked."""

    def __init__(self, base_dir, kev_dir):
        with open(os.path.join(base_dir, "config.json")) as f:
            t = json.load(f)
        t = t.get("text_config", t)
        self.dim, self.hid, self.L = t["hidden_size"], t["intermediate_size"], t["num_hidden_layers"]
        self.H, self.KV, self.hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
        self.LH, self.LD, self.CK = t["linear_num_value_heads"], t["linear_value_head_dim"], t["linear_conv_kernel_dim"]
        self.LK = t.get("linear_num_key_heads", self.LH)       # key heads: each serves LH / LK value heads
        rp = t.get("rope_parameters") or {}
        self.theta = float(rp.get("rope_theta", t.get("rope_theta", 1e7)))
        self.rot = int(self.hd * float(rp.get("partial_rotary_factor", 1.0)))
        self.eps, self.gate = float(t["rms_norm_eps"]), bool(t.get("attn_output_gate", False))
        self.qd, self.kvd, self.vd = self.H * self.hd, self.KV * self.hd, self.LH * self.LD
        self.kd = self.LK * self.LD
        self.C = 2 * self.kd + self.vd
        self.rope_f32 = True
        files = sorted(n for n in os.listdir(base_dir) if n.endswith(".safetensors"))
        self.src = {}
        for n in files:
            path = os.path.join(base_dir, n)
            hdr, base = kevfiles.st_header(path)
            for k in hdr:
                if k != "__metadata__":
                    self.src[k] = (path, hdr, base)
        lora, _ = kevfiles.load_lora(kev_dir) if kev_dir else ({}, None)
        used = set()
        P = "model.language_model."

        def W(name):
            path, hdr, base = self.src[P + name]
            w = kevfiles.st_read(path, hdr, base, P + name)
            if P + name in lora:
                A, B, s = lora[P + name]
                if (B.shape[0], A.shape[1]) != w.shape:
                    raise SystemExit(f"{name}: adapter shape does not match")
                w = w + (B @ A) * s                     # float32, one rounding per weight
                used.add(P + name)
            return np.ascontiguousarray(w, dtype=f32)

        path, hdr, base = self.src[P + "embed_tokens.weight"]
        m = hdr[P + "embed_tokens.weight"]
        if m["dtype"] != "BF16":
            raise SystemExit("embedding dtype")
        self._emb = np.memmap(path, dtype="<u2", mode="r", offset=base + m["data_offsets"][0], shape=tuple(m["shape"]))
        self.fn = W("norm.weight") + f32(1)
        self.layers = []
        for l, lt in enumerate(t["layer_types"]):
            p = f"layers.{l}."
            d = dict(type=0 if lt == "full_attention" else 1, inn=W(p + "input_layernorm.weight") + f32(1),
                     post=W(p + "post_attention_layernorm.weight") + f32(1),
                     gu=np.concatenate([W(p + "mlp.gate_proj.weight"), W(p + "mlp.up_proj.weight")]),
                     dn=W(p + "mlp.down_proj.weight"))
            if d["type"] == 0:
                a = p + "self_attn."
                q = W(a + "q_proj.weight")
                if self.gate:
                    q = q.reshape(self.H, 2, self.hd, self.dim)
                    parts = [q[:, 0].reshape(self.qd, self.dim), W(a + "k_proj.weight"), W(a + "v_proj.weight"),
                             q[:, 1].reshape(self.qd, self.dim)]
                else:
                    parts = [q, W(a + "k_proj.weight"), W(a + "v_proj.weight")]
                d.update(proj=np.concatenate(parts), out=W(a + "o_proj.weight"),
                         qn=W(a + "q_norm.weight") + f32(1), kn=W(a + "k_norm.weight") + f32(1))
            else:
                a = p + "linear_attn."
                d.update(proj=np.concatenate([W(a + "in_proj_qkv.weight"), W(a + "in_proj_z.weight")]),
                         out=W(a + "out_proj.weight"),
                         conv=np.ascontiguousarray(W(a + "conv1d.weight")[:, 0, :].T),
                         nA=(-np.exp(W(a + "A_log").astype(np.float64))).astype(f32), dtb=W(a + "dt_bias"),
                         nw=W(a + "norm.weight"), b=W(a + "in_proj_b.weight"), a=W(a + "in_proj_a.weight"))
            self.layers.append(d)
        if set(lora) - used:
            raise SystemExit(f"adapter tensors without a base tensor: {sorted(set(lora) - used)[:3]}")
        self.n_lora = len(used)

    def embed(self, ids):
        return (self._emb[np.asarray(ids)].astype(np.uint32) << 16).view(f32)

    @staticmethod
    def matmul(W, X):
        return X @ W.T


class AsmbinWeights:
    """.asmbin v3 file: Q8_0 matrices, inputs of every Q8_0 product quantized
    per block of 32 (scale = max|x| / 127, round to nearest) as the engines do."""

    def __init__(self, path, act_quant=True):
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        h = bytes(self.mm[:256])
        u32 = lambda o: struct.unpack_from("<I", h, o)[0]
        u64 = lambda o: struct.unpack_from("<Q", h, o)[0]
        if h[:4] != b"ASML" or u32(4) != 3 or u64(88) != 0:
            raise SystemExit(f"{path}: not a Qwen3.5 .asmbin v3 file")
        self.dim, self.hid, self.L = u32(8), u32(12), u32(16)
        self.H, self.KV, self.hd = u32(20), u32(24), u32(28)
        self.vocab = u32(32)
        self.eps, self.theta = struct.unpack_from("<ff", h, 40)
        self.fp16 = bool(u32(60) & 4)
        self.LK, self.LH, self.LD, self.CK = u32(144), u32(148), u32(156), u32(160)
        self.rot = u32(164) or self.hd
        self.gate = bool(u32(168) & 1)
        self.qd, self.kvd, self.vd = self.H * self.hd, self.KV * self.hd, self.LH * self.LD
        self.kd = self.LK * self.LD
        self.C = 2 * self.kd + self.vd
        self.rope_f32 = False
        self.act_quant = act_quant
        self.layers = []
        table = u64(128)
        for l in range(self.L):
            t, _, *s = struct.unpack_from("<II16Q", self.mm, table + 136 * l)
            d = dict(type=t, inn=self.f32(s[0], self.dim), post=self.f32(s[1], self.dim),
                     gu=self.q8(s[4], 2 * self.hid, self.dim), dn=self.q8(s[5], self.dim, self.hid))
            if t == 0:
                d.update(proj=self.q8(s[2], self.qd + 2 * self.kvd + (self.qd if self.gate else 0), self.dim),
                         out=self.q8(s[3], self.dim, self.qd), qn=self.f32(s[6], self.hd), kn=self.f32(s[7], self.hd))
            else:
                d.update(proj=self.q8(s[2], self.C + self.vd, self.dim), out=self.q8(s[3], self.dim, self.vd),
                         conv=self.f32(s[6], self.CK * self.C).reshape(self.CK, self.C),
                         nA=self.f32(s[7], self.LH), dtb=self.f32(s[8], self.LH), nw=self.f32(s[9], self.LD),
                         b=self.f32(s[10], self.LH * self.dim).reshape(self.LH, self.dim),
                         a=self.f32(s[11], self.LH * self.dim).reshape(self.LH, self.dim))
            self.layers.append(d)
        self.emb = self.q8(u64(72), self.vocab, self.dim)
        self.fn = self.f32(u64(96), self.dim)

    def f32(self, off, n):
        return np.frombuffer(self.mm, dtype="<f4", count=n, offset=off).astype(f32)

    def q8(self, off, M, K):
        nb = K // 32
        ss = 2 if self.fp16 else 4
        raw = np.frombuffer(self.mm, dtype=np.uint8, count=M * (K + nb * ss), offset=off).reshape(M, K + nb * ss)
        return raw, K, nb

    def _parts(self, W, rows=None):
        raw, K, nb = W
        if rows is not None:
            raw = raw[rows]
        q = raw[:, :K].view(np.int8)
        sc = np.ascontiguousarray(raw[:, K:]).view("<f2" if self.fp16 else "<f4").astype(f32)
        return q, sc

    def embed(self, ids):
        q, sc = self._parts(self.emb, np.asarray(ids))
        return (q.reshape(len(ids), -1, 32).astype(f32) * sc[:, :, None]).reshape(len(ids), -1)

    def matmul(self, W, X):
        q, sc = self._parts(W)
        M, K = q.shape
        nb = K // 32
        T = X.shape[0]
        qf = q.astype(f32).reshape(M, nb, 32)
        if not self.act_quant:
            w = (qf * sc[:, :, None]).reshape(M, K)
            return (X.astype(np.float64) @ w.astype(np.float64).T).astype(f32)
        xb = X.astype(f32).reshape(T, nb, 32)
        amax = np.abs(xb).max(2)
        xs = (amax / f32(127.0)).astype(f32)
        inv = np.where(amax > 0, f32(127.0) / np.where(amax > 0, amax, 1), 0).astype(f32)
        xq = np.rint(xb * inv[:, :, None]).astype(f32)
        out = np.zeros((T, M), np.float64)
        for b in range(nb):
            dots = xq[:, b, :] @ qf[:, b, :].T          # integers below 2^24: exact in float32
            out += dots.astype(np.float64) * (sc[None, :, b] * xs[:, b, None]).astype(f32)
        return out.astype(f32)


class Model:
    def __init__(self, w):
        self.w = w
        if w.rope_f32:      # as transformers computes it
            self.inv_freq = (1.0 / (f32(w.theta) ** (np.arange(0, w.rot, 2, dtype=f32) / f32(w.rot)))).astype(f32)
        else:               # as the engines do
            self.inv_freq = np.exp(-np.log(np.float64(f32(w.theta))) * np.arange(0, w.rot, 2) / w.rot)

    def full_attn(self, d, n):
        w = self.w
        T = n.shape[0]
        p = w.matmul(d["proj"], n)
        q = p[:, :w.qd].reshape(T, w.H, w.hd)
        k = p[:, w.qd:w.qd + w.kvd].reshape(T, w.KV, w.hd)
        v = p[:, w.qd + w.kvd:w.qd + 2 * w.kvd].reshape(T, w.KV, w.hd)
        q, k = rms(q, d["qn"], w.eps), rms(k, d["kn"], w.eps)
        pos = np.arange(T)
        if w.rope_f32:
            ang = pos[:, None].astype(f32) * self.inv_freq[None, :]
        else:
            ang = pos[:, None].astype(np.float64) * self.inv_freq[None, :]
        c, s = np.cos(ang).astype(f32)[:, None, :], np.sin(ang).astype(f32)[:, None, :]
        half = w.rot // 2

        def rope(x):
            x = x.copy()
            x1, x2 = x[..., :half].copy(), x[..., half:w.rot].copy()
            x[..., :half] = x1 * c - x2 * s
            x[..., half:w.rot] = x2 * c + x1 * s
            return x
        q, k = rope(q), rope(k)
        g = w.H // w.KV
        o = np.empty((T, w.H, w.hd), f32)
        mask = np.triu(np.ones((T, T), bool), 1)
        scale = f32(1.0 / np.sqrt(f32(w.hd)))
        for h in range(w.H):
            sc = (q[:, h, :] @ k[:, h // g, :].T) * scale
            sc[mask] = -np.inf
            sc = sc - sc.max(1, keepdims=True)
            pr = np.exp(sc)
            pr /= pr.sum(1, keepdims=True)
            o[:, h, :] = pr @ v[:, h // g, :]
        o = o.reshape(T, w.qd)
        if w.gate:
            o = o * sigmoid(p[:, w.qd + 2 * w.kvd:])
        return w.matmul(d["out"], o.astype(f32))

    def delta_net(self, d, n):
        w = self.w
        T, LH, LD = n.shape[0], w.LH, w.LD
        p = w.matmul(d["proj"], n)
        mixed, z = p[:, :w.C], p[:, w.C:].reshape(T, LH, LD)
        b = n.astype(np.float64) @ d["b"].astype(np.float64).T
        a = n.astype(np.float64) @ d["a"].astype(np.float64).T
        pad = np.concatenate([np.zeros((w.CK - 1, w.C), f32), mixed])
        y = np.zeros((T, w.C), f32)
        for j in range(w.CK):                                   # tap j multiplies the token CK-1-j back
            y += pad[j:j + T] * d["conv"][j][None, :]
        y = silu(y)
        q = y[:, :w.kd].reshape(T, w.LK, LD)
        k = y[:, w.kd:2 * w.kd].reshape(T, w.LK, LD)
        v = y[:, 2 * w.kd:].reshape(T, LH, LD)
        l2 = lambda x: x / np.sqrt((x.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6)
        q = (l2(q) / np.sqrt(LD)).astype(f32)
        k = l2(k).astype(f32)
        if LH != w.LK:                                           # value head h reads key head h // (LH / LK)
            q, k = np.repeat(q, LH // w.LK, axis=1), np.repeat(k, LH // w.LK, axis=1)
        beta = (1.0 / (1.0 + np.exp(-b))).astype(f32)
        sp = a + d["dtb"].astype(np.float64)
        sp = np.where(sp > 20, sp, np.log1p(np.exp(np.minimum(sp, 20))))
        dec = np.exp(d["nA"].astype(np.float64) * sp).astype(f32)
        S = np.zeros((LH, LD, LD), f32)                          # [head][key][value]
        o = np.empty((T, LH, LD), f32)
        for t in range(T):
            S *= dec[t][:, None, None]
            kv = (k[t][:, None, :] @ S)[:, 0, :]
            delta = (v[t] - kv) * beta[t][:, None]
            S += k[t][:, :, None] * delta[:, None, :]
            o[t] = (q[t][:, None, :] @ S)[:, 0, :]
        on = rms(o, d["nw"], w.eps) * silu(z)
        return w.matmul(d["out"], on.reshape(T, w.vd).astype(f32))

    def hidden(self, ids):
        """final-norm hidden states [T, dim] of one causal row"""
        w = self.w
        x = w.embed(ids).astype(f32)
        for d in w.layers:
            n = rms(x, d["inn"], w.eps)
            x = x + (self.full_attn(d, n) if d["type"] == 0 else self.delta_net(d, n))
            n = rms(x, d["post"], w.eps)
            gu = w.matmul(d["gu"], n)
            x = x + w.matmul(d["dn"], silu(gu[:, :w.hid]) * gu[:, w.hid:])
        return rms(x, w.fn, w.eps)


def read_sidecar(path):
    """the head sidecar written by scripts/kev/export_head.py (scripts/kev/KEVHEAD.md)"""
    b = open(path, "rb").read()
    if b[:8] != b"KEVHEAD1":
        raise SystemExit(f"{path}: not a Kev head file")
    ver, dim, hd, nopt = struct.unpack_from("<IIII", b, 8)
    ids = struct.unpack_from("<5I", b, 24)
    temp, scale = struct.unpack_from("<dd", b, 48)
    off = 256
    n = hd * dim
    arr = lambda o, c: np.frombuffer(b, dtype="<f4", count=c, offset=o).astype(f32)
    h = {"q.weight": arr(off, n).reshape(hd, dim), "q.bias": arr(off + 4 * n, hd),
         "k.weight": arr(off + 4 * n + 4 * hd, n).reshape(hd, dim), "k.bias": arr(off + 8 * n + 4 * hd, hd),
         "temperature": temp, "scale": scale, "ids": ids}
    return h


def head_logits(h, hv):
    """hv [K + 1, dim]: option ends then <decide> -> raw logits [K] (temperature 1), float32 like Kev's head"""
    kq = hv[:-1] @ h["k.weight"].T + h["k.bias"]
    qq = hv[-1] @ h["q.weight"].T + h["q.bias"]
    return ((kq @ qq) * f32(h.get("scale", 1.0 / np.sqrt(h["q.weight"].shape[0])))).astype(f32)


def pack(tok, ids5, state, instr, options):
    """-> (row ids, n_state, option-end positions, decide position)"""
    enc = lambda s: tok.encode(kevfiles.user_text(s), add_special_tokens=False).ids
    st, q, o, c, dd = ids5
    row = [st] + enc(state)
    n_state = len(row)
    row += [q] + enc(instr)
    ends = []
    for op in options:
        row += [o] + enc(op) + [c]
        ends.append(len(row) - 1)
    row.append(dd)
    return row, n_state, ends, len(row) - 1


def main():
    ap = argparse.ArgumentParser(description="numpy reference of a Kev decision model")
    ap.add_argument("--base", help="Hugging Face base model directory (float32 reference)")
    ap.add_argument("--kev", help="Kev checkpoint directory (adapter, head.pt, tokenizer.json)")
    ap.add_argument("--no-lora", action="store_true", help="float32 reference without the adapter (to see what it changes)")
    ap.add_argument("--asmbin", help="exported model (quantized reference)")
    ap.add_argument("--head", help="head sidecar of the exported model")
    ap.add_argument("--no-act-quant", action="store_true")
    ap.add_argument("--tokenizer", help="tokenizer.json (default: the one in --kev)")
    ap.add_argument("--suite")
    ap.add_argument("--golden")
    ap.add_argument("--ids")
    ap.add_argument("--pick", type=int, help="the first N records")
    ap.add_argument("--every", type=int, help="records whose index is a multiple of K")
    ap.add_argument("--index", help="comma separated record indexes")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many new rows (resume later)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden")
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="multiply the token embeddings by 1 + this (e.g. 1e-7): how far a rounding-level change moves "
                         "the result of a model with quantized activations")
    a = ap.parse_args()

    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["index"], r["question"]))
    work = []      # (index, id, question, ids, n_state, ends, decide, golden or None, label, type)
    if a.ids:
        for line in open(a.ids):
            r = json.loads(line)
            work.append((r["index"], r["id"], r["question"], r["ids"], r["n_state"], r["opt_pos"], r["decide_pos"],
                         r.get("golden_logits"), r.get("label"), r.get("type")))
        ids5 = None
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer or os.path.join(a.kev, "tokenizer.json"))
        ids5 = [tok.token_to_id(s) for s in kevfiles.SPECIAL]
        recs = [json.loads(l) for l in open(a.suite)]
        gold = {}
        if a.golden:
            for g in json.load(open(a.golden)):
                gold[(g["id"], g["question"])] = g
        sel = range(len(recs))
        if a.index:
            sel = [int(x) for x in a.index.split(",")]
        elif a.every:
            sel = range(0, len(recs), a.every)
        elif a.pick:
            sel = range(min(a.pick, len(recs)))
        for i in sel:
            rec = recs[i]
            state, qs = kevfiles.to_record(rec)
            for qid, qtype, keys, instr, opts in qs:
                row, n_state, ends, dpos = pack(tok, ids5, state, instr, opts)
                g = gold.get((rec["_meta"]["id"], qid))
                if g is not None and g["keys"] != keys:
                    raise SystemExit(f"record {i}: option keys differ from the golden row")
                work.append((i, rec["_meta"]["id"], qid, row, n_state, ends, dpos, g["logits"] if g else None,
                             kevfiles.label_index(rec["questions"][qid]), qtype))
    work = [w for w in work if (w[0], w[2]) not in done]
    if a.limit:
        work = work[:a.limit]
    if not work:
        print("nothing to do")
        return 0

    t0 = time.time()
    if a.asmbin:
        w = AsmbinWeights(a.asmbin, act_quant=not a.no_act_quant)
        head = read_sidecar(a.head)
    else:
        w = Float32Weights(a.base, None if a.no_lora else a.kev)
        head = kevfiles.read_head(os.path.join(a.kev, "head.pt"))
        print(f"merged {w.n_lora} LoRA matrices; temperature {head['temperature']:.6f}", flush=True)
    m = Model(w)
    if a.perturb:
        embed = w.embed
        w.embed = lambda ids: (embed(ids) * f32(1.0 + a.perturb)).astype(f32)
    print(f"loaded in {time.time() - t0:.1f} s; {len(work)} rows to run", flush=True)
    if a.hidden:
        os.makedirs(a.hidden, exist_ok=True)
    qn = {}
    with open(a.out, "a") as out:
        for (i, rid, qid, row, n_state, ends, dpos, g, label, qtype) in work:
            t1 = time.time()
            hv = m.hidden(row)[ends + [dpos]]
            z = head_logits(head, hv)
            r = dict(index=i, id=rid, question=qid, type=qtype, label=label, ids=row, n_state=n_state, opt_pos=ends,
                     decide_pos=dpos, logits=[float(x) for x in z])
            msg = ""
            if g is not None:
                r["golden_logits"] = g
                diff = np.abs(z - np.asarray(g, f32))
                msg = f" max|dz| {diff.max():.2e} argmax {'same' if int(z.argmax()) == int(np.argmax(g)) else 'DIFFERS'}"
            out.write(json.dumps(r) + "\n")
            out.flush()
            if a.hidden:
                k = qn.get(i, 0)
                qn[i] = k + 1
                np.save(os.path.join(a.hidden, f"{i}-{k}.npy"), hv)
            print(f"{i} {rid} {qid}: {len(row)} tokens, {len(ends)} options, {time.time() - t1:.1f} s{msg}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
