#!/usr/bin/env python3
"""gguf_ref.py -- the engine on a GGUF file against a numpy forward pass.

  gguf_ref.py --gguf MODEL.gguf --bin build/a64/fast/asm-llm [--run "qemu-aarch64 -cpu max"]
              [-p TEXT | --tokens 1,2,3] [--threads N] [--tol 0.02] [-- ENGINE ARGS]

A file whose tensor types change from layer to layer (a Q4_K_M file), and a
Qwen3.5 file with Q4_K matrices, have no .asmbin form to compare with, so this
is their check (an untied LM head, output.weight, is read as well): the weights are taken
from the file the way the loader takes them (scripts/gguf_to_asmbin.py:
Q8_0 and Q4_K as they are, the other types by the loader's conversion to Q8_0, and
q | k | v as Q8_0 in a layer where attn_v's type differs from attn_q's),
turned into float32, and run through the reference forward pass of
eval_quant.py. The engine's logits for the same token ids (--dump-all-logits)
must agree: the largest difference of any logit, relative to the spread of
that position's logits, at most --tol, and the same most likely token at
every position where the reference's lead over its second choice is larger
than the differences found. Prints both, and the KL divergence.

The engine's Q8_0 kernels round the input vector of every matmul to 127
steps per block of 32 values; the reference computes with the float values
unless --act-quant is given, which makes it round the same way. Without it
single positions of a random-weight model can differ by a few percent of
the spread; with it what is left is the engine's own exp and an 8-bit
rounding that falls the other way here and there: the generated Q4_K_M- and
Q4_K_S-shaped files agree with the exact build to 1.3e-7 of the spread, the
Q6_K one to 4e-3; the test uses --tol 5e-3; a real Qwen3-1.7B Q4_K_M file:
1.4e-2 with it as without. The products are float64: in float32 the
reference's own sums push such roundings the other way (3e-3 on those files).

--kv f16 | f32 is passed to the engine and the reference follows it: with
f16 the reference rounds every K row (after the norm and RoPE) and V row to
float16 as the engine's KV cache stores them. Without it the reference keeps
32 bits, which is what --fast no longer does by default (a generated file:
1.2e-2 of the spread off with the 16-bit cache, 3e-7 with --kv f32).

A Qwen3.5 file (general.architecture qwen35) runs through the Qwen3.5
forward pass of scripts/qwen35/ref_asmbin.py, layer by layer over all
positions. Its recurrent layers carry one rounding that falls the other way
on to every later position, and Q4_K products round more often differently
(two float sums are subtracted), so a longer prompt on a generated file can
differ by a percent of the spread where a short one agrees to 1e-7: give
several prompts (--tokens more than once) with a loose --tol for all and
--tight / --min-tight for how many must agree closely. The reference shows
the same against itself when its products are computed in float32 instead
of float64.

With --also-file the same forward pass runs on the file's own values of the
converted tensors (not requantized) as well, and the report says how far
the conversion moves the logits.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "qwen35"))
import eval_quant  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402
import ref_asmbin  # noqa: E402

NAMES = {"input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
         "self_attn.v_proj": "attn_v", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
         "self_attn.o_proj": "attn_output", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate",
         "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}


class GgufRef(eval_quant.Bf16Ref):
    """Bf16Ref on the weights the engine computes with for a GGUF file (file_values: the file's own values of converted tensors)."""

    def __init__(self, path, file_values=False):
        self.g = ga.GGUF(path)
        kv = self.g.kv
        self.fq, self.stats, self.file_values = None, None, file_values
        self.cfg = {"hidden_size": kv["qwen3.embedding_length"], "num_attention_heads": kv["qwen3.attention.head_count"],
                    "num_key_value_heads": kv["qwen3.attention.head_count_kv"],
                    "head_dim": kv["qwen3.attention.key_length"],
                    "rms_norm_eps": kv["qwen3.attention.layer_norm_rms_epsilon"],
                    "rope_theta": kv["qwen3.rope.freq_base"], "num_hidden_layers": kv["qwen3.block_count"]}
        if kv.get("qwen3.rope.scaling.type") in (b"yarn", "yarn"):
            self.cfg["yarn"] = (kv["qwen3.rope.scaling.factor"], kv["qwen3.rope.scaling.original_context_length"])
        self.emb_rows = len(kv["tokenizer.ggml.tokens"])

    def matrix(self, name, r0=0, r1=None, to_q8=False):
        dims, t, off = self.g.tensors[name]
        K, M = dims
        r1 = M if r1 is None else r1
        out = np.empty((r1 - r0, K), dtype=np.float64)          # float64 products: see the docstring
        step = max(1, (1 << 22) // K)
        for r in range(r0, r1, step):
            e = min(r1, r + step)
            if self.file_values and (t not in (ga.T_Q8_0, ga.T_Q4_K) or to_q8):
                out[r - r0:e - r0] = ga.file_weights(self.g, name, M, K, r, e)
            else:
                rows, wt = ga.rows_for(self.g, name, M, K, r, e, q4k_to_q8=to_q8)
                out[r - r0:e - r0] = ga.dequant(rows, wt, K)
        return out

    def t(self, name):
        if name == "model.norm.weight":
            gn = "output_norm.weight"
        else:
            _, _, l, rest = name.split(".", 3)
            gn = "blk.%s.%s.weight" % (l, NAMES[rest[:-len(".weight")]])
        dims, t, off = self.g.tensors[gn]
        if len(dims) == 1:
            return np.frombuffer(ga.f32_vec(self.g, gn, dims[0]), dtype="<f4").astype(np.float64)
        return self.matrix(gn, to_q8=self.widened(gn))

    def widened(self, gn):
        """True for attn_q / attn_k / attn_v of a layer where v's type differs from q's and k's
        (one of them Q4_K): q | k | v is one matrix, so the loaders make the three Q8_0
        (gguf_to_asmbin.py --widen)."""
        if not gn.endswith(("attn_q.weight", "attn_k.weight", "attn_v.weight")):
            return False
        b = gn.rsplit(".", 2)[0] + "."
        q4 = [self.g.tensors[b + x + ".weight"][1] == ga.T_Q4_K for x in ("attn_q", "attn_v")]
        return q4[0] != q4[1]

    def emb(self, r0, r1):
        return self.matrix("token_embd.weight", r0, min(r1, self.emb_rows))

    def head(self, r0, r1):
        """Rows of the LM head: output.weight where the file has one (untied), else the embedding."""
        name = "output.weight" if "output.weight" in self.g.tensors else "token_embd.weight"
        return self.matrix(name, r0, min(r1, self.emb_rows))


class Q35Ref(ref_asmbin.Model):
    """The Qwen3.5 forward pass of scripts/qwen35/ref_asmbin.py on the weights the engine computes with for
    a Qwen3.5 GGUF file, layer by layer over all positions (one matrix in memory at a time). Engine types
    as the loader decides them: Q8_0 and Q4_K projections as they are, the other types as Q8_0; a Q4_K
    embedding, and a Q4_K ffn_gate or ffn_up whose partner is not Q4_K, as Q8_0."""

    def __init__(self, path, file_values=False):
        self.g = g = ga.GGUF(path)
        kv = g.kv
        arch = kv["general.architecture"]
        arch = arch.decode() if isinstance(arch, bytes) else arch
        # qwen3next (Qwen3-Next): the qwen35moe layers under its own prefix, the value heads in the
        # Hugging Face order (value head j reads key head j / (LH / LK)), beta and alpha in one tensor
        # (ssm_ba), and in older conversions q | k | v | z interleaved per key head in one (ssm_in)
        self.next = arch == "qwen3next"
        self.moe = arch in ("qwen35moe", "qwen3next")
        pfx = arch + "."
        K = lambda k: kv[pfx + k]
        self.dim, self.L = K("embedding_length"), K("block_count")
        self.hid = K("expert_shared_feed_forward_length") if self.moe else K("feed_forward_length")
        self.H, self.KV, self.hd = K("attention.head_count"), K("attention.head_count_kv"), K("attention.key_length")
        self.eps, self.theta = np.float32(K("attention.layer_norm_rms_epsilon")), K("rope.freq_base")
        # DeltaNet: LK key heads (ssm.group_count), LH value heads (ssm.time_step_rank). A GGUF file has the
        # value heads in llama.cpp's tiled order: value head j reads key head j % LK.
        self.interval, self.LK, self.LD, self.CK = (kv.get(pfx + "full_attention_interval", 4), K("ssm.group_count"),
                                                    K("ssm.state_size"), K("ssm.conv_kernel"))
        self.LH = K("ssm.time_step_rank")
        self.rot = K("rope.dimension_count")
        self.qd, self.kvd, self.vd = self.H * self.hd, self.KV * self.hd, self.LH * self.LD
        self.kd = self.LK * self.LD
        self.C = 2 * self.kd + self.vd
        if self.moe:
            self.E, self.topk, self.F = K("expert_count"), K("expert_used_count"), K("expert_feed_forward_length")
        self.route_log = []                     # per layer: [N, topk] expert ids in rank order (MoE)
        self.emb_rows = self.vocab = len(kv["tokenizer.ggml.tokens"])
        self.limit = ga.specials(g)[-1]
        self.inv_freq = np.exp(-np.log(np.float64(np.float32(self.theta))) * np.arange(0, self.rot, 2) / self.rot)
        self.act_quant, self.file_values = None, file_values

    def mat(self, name, M, K, to_q8=False, ranges=None):
        """float32 rows of a matrix: the engine's weights (to_q8: a Q4_K tensor the loader turns into Q8_0)."""
        t = self.g.tensors[name][1]
        out = []
        step = max(1, (1 << 22) // K)
        for a, b in (ranges or [(0, M)]):
            for r in range(a, b, step):
                e = min(b, r + step)
                if self.file_values and (t not in (ga.T_Q8_0, ga.T_Q4_K) or to_q8):
                    out.append(ga.file_weights(self.g, name, M, K, r, e))
                else:
                    rows, wt = ga.rows_for(self.g, name, M, K, r, e, q4k_to_q8=to_q8)
                    out.append(ga.dequant(rows, wt, K))
        return np.concatenate(out, axis=0)

    def vec(self, name, n):
        return np.frombuffer(ga.f32_vec(self.g, name, n), dtype="<f4").astype(np.float32)

    def mm(self, W, X):
        """[N, K] inputs through a matrix [M, K] -> [N, M]; the inputs rounded as the engine rounds them."""
        X = np.asarray(X, dtype=np.float32)
        if self.act_quant:
            X = self.act_quant(X)
        if W.size <= 1 << 24:
            return (X.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)
        return X @ W.T

    def logits(self, tokens):
        f32, N = np.float32, len(tokens)
        dim, hid, H, KV, hd, LH, LD = self.dim, self.hid, self.H, self.KV, self.hd, self.LH, self.LD
        qd, kvd, vd, C = self.qd, self.kvd, self.vd, self.C
        Q4K = ga.T_Q4_K
        ttype = lambda n: self.g.tensors[n][1]
        x = np.concatenate([self.mat("token_embd.weight", self.vocab, dim, True, [(t, t + 1)]) for t in tokens])
        for l in range(self.L):
            b = "blk.%d." % l
            n = self.rms(x, self.vec(b + "attn_norm.weight", dim))
            if (l + 1) % self.interval == 0:
                q_rows = [(h * 2 * hd, h * 2 * hd + hd) for h in range(H)]
                g_rows = [(h * 2 * hd + hd, (h + 1) * 2 * hd) for h in range(H)]
                P = self.mm(np.concatenate([
                    self.mat(b + "attn_q.weight", 2 * qd, dim, ranges=q_rows), self.mat(b + "attn_k.weight", kvd, dim),
                    self.mat(b + "attn_v.weight", kvd, dim), self.mat(b + "attn_q.weight", 2 * qd, dim, ranges=g_rows)]), n)
                qn, kn = self.vec(b + "attn_q_norm.weight", hd), self.vec(b + "attn_k_norm.weight", hd)
                half, g = self.rot // 2, H // KV
                o = np.empty((N, H, hd), f32)
                Ks, Vs = [], []
                for pos in range(N):
                    q = self.rms(P[pos, :qd].reshape(H, hd), qn)
                    k = self.rms(P[pos, qd:qd + kvd].reshape(KV, hd), kn)
                    ang = pos * self.inv_freq
                    c, s = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
                    for a in (q, k):
                        x1, x2 = a[:, :half].copy(), a[:, half:self.rot].copy()
                        a[:, :half] = x1 * c - x2 * s
                        a[:, half:self.rot] = x2 * c + x1 * s
                    Ks.append(k)
                    Vs.append(P[pos, qd + kvd:qd + 2 * kvd].reshape(KV, hd))
                    Kc, Vc = np.stack(Ks, 1), np.stack(Vs, 1)
                    for h in range(H):
                        sc = (Kc[h // g] @ q[h]) * f32(1.0 / np.sqrt(f32(hd)))
                        pr = np.exp(sc - sc.max())
                        pr /= pr.sum()
                        o[pos, h] = pr @ Vc[h // g]
                o = (o.reshape(N, qd) * self.sigmoid(P[:, qd + 2 * kvd:])).astype(f32)
                x = x + self.mm(self.mat(b + "attn_output.weight", dim, qd), o)
            else:
                r = LH // self.LK
                if b + "ssm_in.weight" in self.g.tensors:
                    # per key head g, 2 * LD + 2 * r * LD rows: q, k, v (r heads), z (r heads)
                    per, kd_ = 2 * LD + 2 * r * LD, LD
                    part = lambda o, w: [(g_ * per + o, g_ * per + o + w) for g_ in range(self.LK)]
                    W = self.mat(b + "ssm_in.weight", self.LK * per, dim,
                                 ranges=part(0, kd_) + part(kd_, kd_) + part(2 * kd_, r * LD) + part(2 * kd_ + r * LD, r * LD))
                    P = self.mm(W, n)
                else:
                    P = self.mm(np.concatenate([self.mat(b + "attn_qkv.weight", C, dim),
                                                self.mat(b + "attn_gate.weight", vd, dim)]), n)
                conv = np.frombuffer(self.g.raw(b + "ssm_conv1d.weight", 4 * C * self.CK).tobytes(),
                                     dtype="<f4").reshape(C, self.CK).T        # the file has [channel][tap]
                nA, dtb, nw = self.vec(b + "ssm_a", LH), self.vec(b + "ssm_dt.bias", LH), self.vec(b + "ssm_norm.weight", LD)
                if self.next:
                    # ssm_ba: per key head g, r beta rows then r alpha rows
                    Wba = ga.file_weights(self.g, b + "ssm_ba.weight", 2 * LH, dim).astype(np.float64)
                    gi = np.arange(LH) // r * 2 * r + np.arange(LH) % r
                    Wb, Wa = Wba[gi], Wba[gi + r]
                else:
                    Wb = ga.file_weights(self.g, b + "ssm_beta.weight", LH, dim).astype(np.float64)
                    Wa = ga.file_weights(self.g, b + "ssm_alpha.weight", LH, dim).astype(np.float64)
                kh = np.arange(LH) // r if self.next else np.arange(LH) % self.LK
                S = np.zeros((LH, LD, LD), f32)
                cs = np.zeros((self.CK - 1, C), f32)
                on = np.empty((N, vd), f32)
                l2 = lambda v: v / np.sqrt((v.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6)
                for pos in range(N):
                    mixed, z = P[pos, :C], P[pos, C:].reshape(LH, LD)
                    bb, aa = Wb @ n[pos].astype(np.float64), Wa @ n[pos].astype(np.float64)
                    win = np.concatenate([cs, mixed[None]], 0)
                    y = self.silu((win * conv).sum(0))
                    cs = win[1:]
                    kd, LK = self.kd, self.LK
                    q, k = y[:kd].reshape(LK, LD), y[kd:2 * kd].reshape(LK, LD)
                    v = y[2 * kd:].reshape(LH, LD)
                    q = (l2(q) / np.sqrt(LD)).astype(f32)[kh]
                    k = l2(k).astype(f32)[kh]
                    beta = self.sigmoid(bb)
                    sp = aa + dtb.astype(np.float64)
                    sp = np.where(sp > 20, sp, np.log1p(np.exp(np.minimum(sp, 20))))
                    dec = np.exp(nA.astype(np.float64) * sp)
                    o = np.empty((LH, LD), f32)
                    for h in range(LH):
                        Sh = S[h].astype(np.float64) * dec[h]
                        Sh = Sh + np.outer(k[h], (v[h] - Sh.T @ k[h]) * beta[h])
                        S[h] = Sh.astype(f32)
                        o[h] = (Sh.T @ q[h]).astype(f32)
                    on[pos] = (self.rms(o, nw) * self.silu(z)).reshape(-1)
                x = x + self.mm(self.mat(b + "ssm_out.weight", dim, vd), on)
            n = self.rms(x, self.vec(b + "post_attention_norm.weight", dim))
            if self.moe:
                x = x + self.moe_ffn(b, n)
                continue
            tg, tu = ttype(b + "ffn_gate.weight"), ttype(b + "ffn_up.weight")
            to8 = (tg == Q4K) != (tu == Q4K)
            gu = self.mm(np.concatenate([self.mat(b + "ffn_gate.weight", hid, dim, to8),
                                         self.mat(b + "ffn_up.weight", hid, dim, to8)]), n)
            x = x + self.mm(self.mat(b + "ffn_down.weight", dim, hid), self.silu(gu[:, :hid]) * gu[:, hid:])
        h = self.rms(x, self.vec("output_norm.weight", dim))
        out = np.empty((N, self.vocab), dtype=f32)
        head = "output.weight" if "output.weight" in self.g.tensors else "token_embd.weight"
        for r in range(0, self.vocab, 16384):
            e = min(self.vocab, r + 16384)
            out[:, r:e] = self.mm(self.mat(head, self.vocab, dim, True, [(r, e)]), h)
        return out

    def exp_rows(self, name, e, M, K):
        """float32 [M, K]: expert e of a stacked expert tensor [K, M, E], as the engine computes with it
        (Q8_0 and Q4_K as they are; the other types through the loader's conversion to Q8_0)."""
        dims, t, off = self.g.tensors[name]
        if dims[:2] != [K, M] or len(dims) != 3 or e >= dims[2]:
            raise SystemExit("%s: dims %r, want [%d, %d, E]" % (name, dims, K, M))
        rs = ga.SRC_ROW[t](K)
        o = self.g.data + off + e * M * rs
        blk = np.asarray(self.g.m[o:o + M * rs]).reshape(M, rs)
        if t in ga.ROWS:
            rows, wt = ga.ROWS[t](blk.reshape(M, -1, ga.BLOCK[t][0])), (2 if t == ga.T_Q4_K else 0)
        else:
            rows, wt = ga.f32_q8_rows(ga.float_rows(blk, t)), 0
        return ga.dequant(rows, wt, K)

    def route(self, logits):
        """[N, E] float32 router logits -> ids [N, k] in rank order (larger logit first, then lower id; -0 as
        +0) and weights [N, k]: exp(l - l_max) in float64 rounded to float32, divided by their sum taken in
        rank order in float32."""
        f32, N, k = np.float32, logits.shape[0], self.topk
        l = np.where(np.isnan(logits), -np.inf, logits).astype(f32) + f32(0)
        ids = np.stack([np.lexsort((np.arange(self.E), -l[i]))[:k] for i in range(N)])
        ls = np.take_along_axis(l, ids, 1)
        ex = np.exp((ls - ls[:, :1]).astype(f32).astype(np.float64)).astype(f32)
        s = np.zeros(N, f32)
        for j in range(k):
            s = (s + ex[:, j]).astype(f32)
        return ids, (ex / s[:, None]).astype(f32)

    def moe_ffn(self, b, n):
        """The qwen35moe FFN on [N, dim] normed inputs: router, top-k, the experts' SwiGLU, the shared
        expert times sigmoid(gate . n); the products summed per output in ascending expert id, each
        an fma (float64 product and sum, then float32), the shared one last."""
        f32, f64, N, dim, F, Fs = np.float32, np.float64, n.shape[0], self.dim, self.F, self.hid
        Wr = np.frombuffer(self.g.raw(b + "ffn_gate_inp.weight", 4 * dim * self.E).tobytes(), "<f4").reshape(self.E, dim)
        logits = (n.astype(f64) @ Wr.astype(f64).T).astype(f32)
        ids, w = self.route(logits)
        self.route_log.append(ids)
        y = np.zeros((N, self.topk, dim), f32)
        for e in np.unique(ids):
            pos, slot = np.nonzero(ids == e)
            gu = self.mm(np.concatenate([self.exp_rows(b + "ffn_gate_exps.weight", e, F, dim),
                                         self.exp_rows(b + "ffn_up_exps.weight", e, F, dim)]), n[pos])
            y[pos, slot] = self.mm(self.exp_rows(b + "ffn_down_exps.weight", e, dim, F),
                                   self.silu(gu[:, :F]) * gu[:, F:])
        gu = self.mm(np.concatenate([self.mat(b + "ffn_gate_shexp.weight", Fs, dim),
                                     self.mat(b + "ffn_up_shexp.weight", Fs, dim)]), n)
        ys = self.mm(self.mat(b + "ffn_down_shexp.weight", dim, Fs), self.silu(gu[:, :Fs]) * gu[:, Fs:])
        gn = b + "ffn_gate_inp_shexp.weight"
        if self.g.tensors[gn][1] == ga.T_F32:
            gv = self.vec(gn, dim)
        else:                                   # F16 / BF16 (Qwen3-Next files): the file's values, exactly
            gv = ga.float_rows(np.asarray(self.g.raw(gn, dim * 2)).reshape(1, -1), self.g.tensors[gn][1])[0]
        gd = (n.astype(f64) @ gv.astype(f64)).astype(f32)
        g = (1.0 / (1.0 + np.exp(-gd.astype(f64)))).astype(f32)
        acc = np.zeros((N, dim), f32)
        order = np.argsort(ids, axis=1, kind="stable")
        for j in range(self.topk):
            s = order[:, j]
            we = w[np.arange(N), s][:, None].astype(f64)
            acc = (we * y[np.arange(N), s].astype(f64) + acc.astype(f64)).astype(f32)
        return (g[:, None].astype(f64) * ys.astype(f64) + acc.astype(f64)).astype(f32)


def reference(path, file_values=False):
    arch = ga.GGUF(path).kv["general.architecture"]
    return (Q35Ref if arch in (b"qwen35", "qwen35", b"qwen35moe", "qwen35moe", b"qwen3next", "qwen3next")
            else GgufRef)(path, file_values)


def compare(ref, got):
    """-> (largest |difference| / spread of that position, top-1 agreement, positions, mean KL(ref || got))."""
    spread = ref.max(axis=1) - ref.min(axis=1)
    rel = float((np.abs(ref - got).max(axis=1) / spread).max())
    lr, lg = eval_quant.log_softmax(ref), eval_quant.log_softmax(got)
    kl = float((np.exp(lr) * (lr - lg)).sum() / len(ref))
    return rel, int((ref.argmax(1) == got.argmax(1)).sum()), len(ref), kl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("-p", default="The capital of France is Paris. The capital of Italy is")
    ap.add_argument("--tokens", action="append",
                    help="token ids of a prompt; may be given several times (each is compared by itself)")
    ap.add_argument("--tight", type=float, default=0.0,
                    help="with --min-tight N: at least N of the prompts must agree to this fraction of the spread")
    ap.add_argument("--min-tight", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--also-file", action="store_true")
    ap.add_argument("--act-quant", action="store_true",
                    help="the reference rounds every matmul input to int8 steps as the engine does")
    ap.add_argument("--kv", choices=("f16", "f32"),
                    help="the engine's KV cache precision (passed on); f16: the reference rounds K and V rows to it")
    ap.add_argument("engine", nargs="*", help="further engine arguments (after --)")
    a = ap.parse_args()
    eval_quant.RUN_PREFIX = a.run.split()
    np.seterr(over="ignore")
    ref = reference(a.gguf)
    if a.act_quant:
        ref.act_quant = eval_quant.act_q8
    if a.kv:
        a.engine = ["--kv", a.kv] + a.engine
        if a.kv == "f16":
            ref.kv_round = lambda x: x.astype(np.float16).astype(np.float32)
    prompts = ([[int(x) for x in t.split(",")] for t in a.tokens] if a.tokens
               else [eval_quant.tokenize(a.bin, a.gguf, a.p)])
    ok, tight = True, 0
    for toks in prompts:
        want = ref.logits(toks)
        got = eval_quant.asm_logits(a.bin, a.gguf, toks, a.threads, ref.emb_rows, a.engine)
        rel, same, n, kl = compare(want, got)
        # a position counts for top-1 only where the reference's lead is larger than twice the differences found
        srt = np.sort(want, axis=1)
        clear = (srt[:, -1] - srt[:, -2]) > 2 * np.abs(want - got).max(axis=1)
        same_clear = int((want.argmax(1) == got.argmax(1))[clear].sum())
        print("%s: %d tokens; engine against the reference: largest difference %.2g of the logit spread, "
              "top-1 equal at %d of %d positions (%d of %d with a clear lead), KL %.2g"
              % (os.path.basename(a.gguf), n, rel, same, n, same_clear, int(clear.sum()), kl))
        ok = ok and rel <= a.tol and same_clear == int(clear.sum())
        tight += rel <= a.tight
        if a.also_file:
            fref = reference(a.gguf, file_values=True)
            fref.act_quant = getattr(ref, "act_quant", None)       # the same rounding of matmul inputs
            fref.kv_round = getattr(ref, "kv_round", None)
            rel2, same2, _, kl2 = compare(fref.logits(toks), want)
            print("  conversion to Q8_0 (reference against the file's own values): largest difference %.5f of the "
                  "logit spread, top-1 equal at %d of %d, KL %.6f" % (rel2, same2, n, kl2))
    if a.min_tight:
        print("%d of %d prompts within %g of the spread (%d needed)" % (tight, len(prompts), a.tight, a.min_tight))
        ok = ok and tight >= a.min_tight
    print("gguf_ref: %s" % ("ok" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
