#!/usr/bin/env python3
"""q4kb_ref.py -- the last-position logits of a Qwen3 GGUF file the way the fast build computes them
when a prompt is read in chunks with q4kb.

  q4kb_ref.py --gguf MODEL.gguf --tokens 1,2,3 --out LOGITS.f32 [--one]

The weights are those the loader makes (scripts/gguf_ref.py), the LM head output.weight where the
file has one. Every matmul input is rounded as the
engine rounds it: per 32 values (eval_quant.act_q8) for Q8_0 matrices and for the last prompt token,
which is read on its own; per 256 values (one scale, codes round(x * 127 / max|x|), as
aarch64/q4kb.inc and llama.cpp's q8_K) for Q4_K matrices in the rows read in chunks, which are all
but the last. --one rounds every input per 32, as reading one token at a time does.

On a small random-weight file the two roundings can differ by more than a real model shows (the
test file synth-g6-q4ks.gguf: 0.18 of the largest logit, where a real Qwen3-1.7B Q4_K_S file
differs by about 0.02 and KL 2e-3), so the engine's q4kb result is checked against this, not against
one token at a time.
"""
import argparse, os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import eval_quant  # noqa: E402
import gguf_ref  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402

F32 = np.float32
INV127 = np.frombuffer(struct.pack("<I", 0x3C010204), F32)[0]


def act_q256(x):
    n, K = x.shape
    b = x.reshape(n, K // 256, 256).astype(F32)
    m = np.abs(b).max(axis=2, keepdims=True)
    idv = np.where(m > 0, F32(127) / np.where(m > 0, m, 1), 0).astype(F32)
    c = np.clip(np.rint((b * idv).astype(F32)), -127, 127)
    return (c * (m * INV127).astype(F32)).reshape(n, K).astype(F32)


def logits(path, toks, one=False):
    R = gguf_ref.GgufRef(path)
    N, q32 = len(toks), eval_quant.act_q8
    c = R.cfg
    D, H, KV, hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    eps, theta = c["rms_norm_eps"], c["rope_theta"]

    def act(gname, x):
        y = q32(x)
        if not one and R.g.tensors[gname][1] == ga.T_Q4_K and not R.widened(gname) and N > 1:
            y[:N - 1] = act_q256(x[:N - 1])
        return y

    def rms(x, w):
        return (x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps)).astype(F32) * w

    inv = 1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    ang = np.arange(N, dtype=np.float64)[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(F32)[:, None, :], np.sin(ang).astype(F32)[:, None, :]

    def rope(x):
        x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    mask = np.triu(np.full((N, N), -np.inf, dtype=F32), 1)
    h = np.concatenate([R.emb(t, t + 1) for t in toks])
    for l in range(c["num_hidden_layers"]):
        gn = lambda s: "blk.%d.%s.weight" % (l, s)  # noqa: E731
        vec = lambda s: np.frombuffer(ga.f32_vec(R.g, gn(s), R.g.tensors[gn(s)][0][0]), dtype="<f4")  # noqa: E731
        mm = lambda s, x: (act(gn(s), x).astype(np.float64)  # noqa: E731
                           @ R.matrix(gn(s), to_q8=R.widened(gn(s))).astype(np.float64).T).astype(F32)
        xn = rms(h, vec("attn_norm"))
        q = mm("attn_q", xn).reshape(N, H, hd)
        k = mm("attn_k", xn).reshape(N, KV, hd)
        v = mm("attn_v", xn).reshape(N, KV, hd)
        q, k = rope(rms(q, vec("attn_q_norm"))), rope(rms(k, vec("attn_k_norm")))
        att, g = np.empty((N, H, hd), F32), H // KV
        for hh in range(H):
            s = (q[:, hh, :] @ k[:, hh // g, :].T) / F32(np.sqrt(hd)) + mask
            s = np.exp(s - s.max(axis=1, keepdims=True))
            s /= s.sum(axis=1, keepdims=True)
            att[:, hh, :] = s @ v[:, hh // g, :]
        h = h + mm("attn_output", att.reshape(N, H * hd))
        xn = rms(h, vec("ffn_norm"))
        gt, up = mm("ffn_gate", xn), mm("ffn_up", xn)
        h = h + mm("ffn_down", (gt / (1.0 + np.exp(-gt))) * up)
    hn = rms(h, np.frombuffer(ga.f32_vec(R.g, "output_norm.weight", D), dtype="<f4"))
    return (q32(hn[-1:]).astype(np.float64) @ R.head(0, R.emb_rows).astype(np.float64).T).astype(F32)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--one", action="store_true")
    a = ap.parse_args()
    logits(a.gguf, [int(t) for t in a.tokens.split(",")], a.one).tofile(a.out)


if __name__ == "__main__":
    main()
