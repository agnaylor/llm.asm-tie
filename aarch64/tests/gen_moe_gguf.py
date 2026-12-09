#!/usr/bin/env python3
"""gen_moe_gguf.py -- small Qwen3.6-35B-A3B-shaped (qwen35moe) GGUF files.

  gen_moe_gguf.py --out DIR [--seed N]

The layout of Unsloth's Qwen3.6-35B-A3B files at a fraction of the width:
Gated DeltaNet layers with fewer key heads than value heads (llama.cpp's
tiled value-head order: value head j reads key head j % Hk), full attention
with an output gate every `interval` layers, a mixture-of-experts FFN per
layer (an F32 router ffn_gate_inp [dim, E]; 3D ffn_gate_exps / ffn_up_exps
[dim, F, E] and ffn_down_exps [F, dim, E]; a shared expert ffn_*_shexp of
width Fs with its F32 sigmoid gate ffn_gate_inp_shexp [dim]), no
feed_forward_length key, an untied output.weight and the Qwen3.6 chat
template (qwen36_chat_template.jinja).

Some router rows are copies of each other, so their logits are equal to the
bit and top-k has to break ties (lower expert id first): in layer 0 five
experts share one row scaled up (they are the top five or the bottom five
for most tokens, and only top_k of them can be taken), in layer 1 two.

Files (DIR/moe.json lists them):
  synth-m1.gguf       every matrix Q8_0, ssm_alpha / ssm_beta Q8_0 (as the Q8_0 file)
  synth-m2-q4km.gguf  as the UD-Q4_K_M file: experts' gate / up Q4_K, down Q5_K
                      (Q6_K in the last layer), ssm_alpha / ssm_beta F32, output Q6_K
  synth-m3-even.gguf  synth-m1 with as many key heads as value heads and top_k 1
and refusals, each with the line the engine prints (moe.json "bad").
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_gguf as G  # noqa: E402

T_F32, T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K = G.T_F32, G.T_Q8_0, G.T_Q4_K, G.T_Q5_K, G.T_Q6_K
U32, F32, STR, ARR, I32, BOOL = G.U32, G.F32, G.STR, G.ARR, G.I32, G.BOOL
MAKE = dict(G.MAKE)
MAKE[T_Q6_K] = G.q6k_tensor
P = "qwen35moe."


def router_rows(rng, E, dim, layer):
    w = (rng.standard_normal((E, dim)) / np.sqrt(dim)).astype(np.float32)
    if layer == 0 and E >= 12:
        w[[3, 5, 9, 10, 11]] = w[3] * np.float32(3.0)
    elif layer == 1 and E >= 8:
        w[7] = w[2]
    return w


def build(rng, template, dim=256, layers=4, heads=4, kv_heads=2, head_dim=64, rot=32, hk=2, hv=4,
          E=16, used=4, F=256, Fs=256, interval=4, mtypes=None, ab=T_Q8_0, head=T_Q8_0, drop_key=None,
          extra_key=None, drop_tensor=None, reshape=None, vocab=None, nxt=False, legacy=False, shg=T_F32):
    """mtypes: tensor-name suffix (or whole name) -> type, as gen_gguf.build35.
    nxt: a qwen3next file (Qwen3-Next): keys under qwen3next., the Qwen3 vocabulary, ssm_ba (per key
    head: the beta rows of its value heads, then their alpha rows) in place of ssm_beta / ssm_alpha;
    legacy: ssm_in (per key head q, k, v, z) in place of attn_qkv / attn_gate; shg: the type of
    ffn_gate_inp_shexp."""
    P = "qwen3next." if nxt else "qwen35moe."
    tokens, types, merges = vocab or G.vocabulary(rng, q35=not nxt)
    nvocab = G.VOCAB if nxt else G.VOCAB35
    val, kd = hv * 128, hk * 128
    conv = 2 * kd + val
    sp = {"eos": 151645, "pad": 151643, "bos": 151643} if nxt else {"eos": 248046, "pad": 248055, "bos": 248044}
    keys = [("general.architecture", STR, P[:-1].encode()), ("general.type", STR, b"model"),
            ("general.name", STR, b"synthetic moe"), (P + "block_count", U32, layers),
            (P + "context_length", U32, 512), (P + "embedding_length", U32, dim),
            (P + "attention.head_count", U32, heads), (P + "attention.head_count_kv", U32, kv_heads),
            (P + "rope.freq_base", F32, 10000000.0), (P + "attention.layer_norm_rms_epsilon", F32, 1e-6),
            (P + "expert_count", U32, E), (P + "expert_used_count", U32, used),
            (P + "attention.key_length", U32, head_dim), (P + "attention.value_length", U32, head_dim),
            (P + "expert_feed_forward_length", U32, F), (P + "expert_shared_feed_forward_length", U32, Fs),
            (P + "ssm.conv_kernel", U32, 4), (P + "ssm.state_size", U32, 128), (P + "ssm.group_count", U32, hk),
            (P + "ssm.time_step_rank", U32, hv), (P + "ssm.inner_size", U32, val),
            (P + "full_attention_interval", U32, interval), (P + "rope.dimension_count", U32, rot),
            ("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, b"qwen2" if nxt else b"qwen35"),
            ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, types)),
            ("tokenizer.ggml.merges", ARR, (STR, merges)), ("tokenizer.ggml.eos_token_id", U32, sp["eos"]),
            ("tokenizer.ggml.padding_token_id", U32, sp["pad"]), ("tokenizer.ggml.bos_token_id", U32, sp["bos"]),
            ("tokenizer.ggml.add_bos_token", BOOL, False), ("tokenizer.chat_template", STR, template),
            ("general.quantization_version", U32, 2), ("general.file_type", U32, 7)]
    keys = [k for k in keys if k[0] != drop_key]
    if extra_key:
        keys.append(extra_key)
    q, kvd = heads * head_dim, kv_heads * head_dim
    tens = [("output_norm.weight", T_F32, [dim]), ("token_embd.weight", T_Q8_0, [dim, nvocab]),
            ("output.weight", head, [dim, nvocab])]
    for l in range(layers):
        b = "blk.%d." % l
        full = (l + 1) % max(interval, 1) == 0
        if full:
            tens += [(b + "attn_k.weight", T_Q8_0, [dim, kvd]), (b + "attn_k_norm.weight", T_F32, [head_dim]),
                     (b + "attn_norm.weight", T_F32, [dim]), (b + "attn_output.weight", T_Q8_0, [q, dim]),
                     (b + "attn_q.weight", T_Q8_0, [dim, 2 * q]),
                     (b + "attn_q_norm.weight", T_F32, [head_dim]), (b + "attn_v.weight", T_Q8_0, [dim, kvd])]
        elif legacy:
            tens += [(b + "attn_norm.weight", T_F32, [dim]), (b + "ssm_in.weight", T_Q8_0, [dim, conv + val])]
        else:
            tens += [(b + "attn_gate.weight", T_Q8_0, [dim, val]), (b + "attn_norm.weight", T_F32, [dim]),
                     (b + "attn_qkv.weight", T_Q8_0, [dim, conv])]
        tens += [(b + "ffn_down_exps.weight", T_Q8_0, [F, dim, E]), (b + "ffn_down_shexp.weight", T_Q8_0, [Fs, dim]),
                 (b + "ffn_gate_exps.weight", T_Q8_0, [dim, F, E]), (b + "ffn_gate_inp.weight", T_F32, [dim, E]),
                 (b + "ffn_gate_inp_shexp.weight", shg, [dim]), (b + "ffn_gate_shexp.weight", T_Q8_0, [dim, Fs]),
                 (b + "ffn_up_exps.weight", T_Q8_0, [dim, F, E]), (b + "ffn_up_shexp.weight", T_Q8_0, [dim, Fs]),
                 (b + "post_attention_norm.weight", T_F32, [dim])]
        if not full:
            if nxt:
                tens += [(b + "ssm_ba.weight", ab, [dim, 2 * hv])]
            else:
                tens += [(b + "ssm_alpha.weight", ab, [dim, hv]), (b + "ssm_beta.weight", ab, [dim, hv])]
            tens += [(b + "ssm_a", T_F32, [hv]), (b + "ssm_conv1d.weight", T_F32, [4, conv]),
                     (b + "ssm_dt.bias", T_F32, [hv]), (b + "ssm_norm.weight", T_F32, [128]),
                     (b + "ssm_out.weight", T_Q8_0, [val, dim])]
    tens = [t for t in tens if t[0] != drop_tensor]
    data = bytearray()
    infos = b""
    for name, t, dims in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        n = int(np.prod(dims))
        for key, ty in (mtypes or {}).items():
            if len(dims) > 1 and (name == key or (not key.startswith("blk.") and name.endswith("." + key))):
                t = ty
        if name.endswith("ssm_a"):
            data += (-rng.uniform(0.01, 0.8, n)).astype(np.float32).tobytes()
        elif name.endswith("ssm_dt.bias"):
            data += rng.uniform(-4, 4, n).astype(np.float32).tobytes()
        elif name.endswith("ssm_conv1d.weight"):
            data += rng.uniform(-0.6, 0.6, n).astype(np.float32).tobytes()
        elif name.endswith("ffn_gate_inp.weight"):
            data += router_rows(rng, E, dim, int(name.split(".")[1])).tobytes()
        elif name.endswith("ffn_gate_inp_shexp.weight"):
            w = (rng.standard_normal(dim) * 2 / np.sqrt(dim)).astype(np.float32)
            data += (w.astype("<f2").tobytes() if t == G.T_F16 else
                     (w.view(np.uint32) >> 16).astype("<u2").tobytes() if t == G.T_BF16 else w.tobytes())
        elif len(dims) == 1:
            data += rng.uniform(0.5, 1.5, n).astype(np.float32).tobytes()
        elif len(dims) == 3:                        # experts stacked: expert-major
            for e in range(dims[2]):
                data += MAKE[t](rng, dims[1], dims[0])
        else:
            data += MAKE[t](rng, dims[1], dims[0])
        if name == reshape:
            dims = dims[:-1] + [dims[-1] + 1]
        infos += G.s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(G.kv(*k) for k in keys) + infos
    return hdr + b"\0" * (-len(hdr) % 32) + bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tpl = open(os.path.join(HERE, "qwen36_chat_template.jinja"), "rb").read()
    vocab = G.vocabulary(np.random.default_rng(a.seed), q35=True)
    files = {"good": [], "bad": {}}

    def put(name, **kw):
        kw.setdefault("vocab", vocab)
        blob = build(np.random.default_rng(a.seed + len(files["good"])), kw.pop("template", tpl), **kw)
        open(os.path.join(a.out, name), "wb").write(blob)
        return name

    files["good"].append(put("synth-m1.gguf"))
    exps = ("ffn_gate_exps.weight", "ffn_up_exps.weight")
    files["good"].append(put("synth-m2-q4km.gguf", ab=T_F32, head=T_Q6_K,
                             mtypes=dict({e: T_Q4_K for e in exps}, **{"ffn_down_exps.weight": T_Q5_K,
                                                                      "blk.3.ffn_down_exps.weight": T_Q6_K})))
    files["good"].append(put("synth-m3-even.gguf", hk=4, hv=4, used=1))
    # qwen3next (Qwen3-Next): the Qwen3 vocabulary and its ChatML template, the value heads in the
    # Hugging Face order, ssm_ba, a 16-bit shared-expert gate; n2 has the older ssm_in layout, n3 more
    # experts than Qwen3.6 has (Qwen3-Next-80B-A3B: 512, 10 per token)
    ntpl = open(os.path.join(HERE, "qwen3next_chat_template.jinja"), "rb").read()
    nvocab = G.vocabulary(np.random.default_rng(a.seed), q35=False)
    nx = dict(nxt=True, template=ntpl, vocab=nvocab)
    # n1 without full_attention_interval, as Unsloth's Instruct files (the loaders take 4, as llama.cpp)
    files["good"].append(put("synth-n1.gguf", shg=G.T_F16, drop_key="qwen3next.full_attention_interval", **nx))
    files["good"].append(put("synth-n2-legacy.gguf", legacy=True, ab=T_F32, shg=G.T_BF16, head=T_Q6_K,
                             mtypes=dict({e: T_Q4_K for e in exps}, **{"ffn_down_exps.weight": T_Q6_K,
                                                                      "ssm_in.weight": T_Q4_K}), **nx))
    files["good"].append(put("synth-n3-wide.gguf", E=320, used=10, ab=T_Q4_K, shg=G.T_F16, **nx))
    K, T = "error: GGUF metadata key ", "error: GGUF tensor "
    NP = "qwen3next."
    bad = {
        "bad-m-nokey": (dict(drop_key=P + "expert_used_count"), K + P + "expert_used_count is missing or has an unexpected type"),
        "bad-m-used": (dict(used=17, E=32), "error: unsupported mixture of experts (needs 1 to 512 experts, 1 to 16 of them "
                       "per token, expert widths a multiple of 256 up to 2048)"),
        "bad-n-nokey": (dict(drop_key=NP + "ssm.group_count", **nx), K + NP + "ssm.group_count is missing or has an unexpected type"),
        "bad-n-experts": (dict(E=513, used=10, layers=1, interval=1, **nx),
                          "error: unsupported mixture of experts (needs 1 to 512 experts, 1 to 16 of them "
                          "per token, expert widths a multiple of 256 up to 2048)"),
        "bad-n-noba": (dict(drop_tensor="blk.1.ssm_ba.weight", **nx), T + "blk.1.ssm_ba.weight is missing"),
        "bad-n-think": (dict(nx, template=ntpl.replace(b"'<|im_start|>assistant\\n'", b"'<|im_start|>assistant\\n<think>\\n'")),
                        "error: the chat template in the GGUF file is not a known Qwen template"),
        "bad-m-missing": (dict(drop_tensor="blk.2.ffn_up_exps.weight"), T + "blk.2.ffn_up_exps.weight is missing"),
        "bad-m-shape": (dict(reshape="blk.1.ffn_down_exps.weight"),
                        T + "blk.1.ffn_down_exps.weight does not have the shape the model's dimensions give"),
        "bad-m-router": (dict(mtypes={"ffn_gate_inp.weight": T_Q8_0}),
                         T + "blk.0.ffn_gate_inp.weight has type Q8_0, which is not supported"),
    }
    for name, (kw, line) in bad.items():
        put(name + ".gguf", **kw)
        files["bad"][name + ".gguf"] = line
    json.dump(files, open(os.path.join(a.out, "moe.json"), "w"), indent=1)
    print("wrote %d files to %s" % (len(files["good"]) + len(files["bad"]), a.out))


if __name__ == "__main__":
    main()
