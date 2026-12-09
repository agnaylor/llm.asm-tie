#!/usr/bin/env python3
"""nemotron_test.py -- Nemotron 3 Nano (GGUF nemotron_h: Mamba-2, attention and ReLU^2 FFN blocks,
each layer one of them; nemotron_h_moe: experts in place of the FFN) on small generated files, on
either engine.

  nemotron_test.py --out DIR --bin NAME=PATH [--bin ...] [--native NAME=PATH ...]
                   [--run "qemu-aarch64 -cpu max"] [--only CHECK,...]

Writes into DIR the files below (python3 + numpy; the GGUF writer of gen_gguf.py) and checks each
engine binary against scripts/arch_ref.py (float64 forward pass, its tokenizer and the file's chat
template rendered with jinja2). --bin binaries run under --run, --native ones without it. A NAME
starting with "fast" runs in fast mode: checked against the reference, not byte for byte.

  synth-nm.gguf     dim 96, nine layers M F M A F M M F A (M Mamba-2: 6 heads of 32, state 16, two
                    groups; A attention: 4 heads of 32, 2 KV heads, no RoPE; F: up, ReLU^2, down,
                    width 256): matrices whose rows are dim long Q5_0 (as the 4B's), the others
                    Q8_0; untied output; pre-tokenizer pixtral, BOS
  synth-nm-k.gguf   dim 256, the same layers: ssm_in, attn_q / k / v, ffn_up Q4_K, ssm_out and
                    attn_output Q4_K, ffn_down Q6_K; tied embedding; pre-tokenizer tekken
  synth-nme.gguf    (--files nme) nemotron_h_moe, dim 96: the F blocks are 8 experts of width 32
                    (4 per token, sigmoid router with a choice bias, weights normalized and times
                    2.5) beside a shared expert of width 64; the reference runs it, the engines
                    refuse it for now

  logits  the last position's logits after prompts of 5, 17 and 40 tokens against the reference
          with matmul inputs rounded to Q8_0 blocks (as granite_test.py)
  same    every exact binary: all-position logits and 8 generated tokens at 1 and 3 threads, one
          token at a time and in chunks, the same bytes; fast binaries: their own bytes at 1 and 3
  tok     --raw texts on the pixtral / tekken files: the reference tokenizer's ids (BOS first)
  chat    -p TEXT: the ids of the file's template rendered with jinja2 (thinking off), BOS first
  refuse  an FFN block after an FFN block, FFN widths that differ, conv kernel 3, a gated FFN,
          a nemotron_h_moe file (experts: not yet): exit 2 and the line of each
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
from gen_gguf import (ARR, BOOL, F32, I32, STR, T_F32, T_Q4_K, T_Q6_K, T_Q8_0, U32,  # noqa: E402
                      arch_vocabulary, kv, q4k_tensor, q6k_tensor, q8_tensor, s)
import arch_ref  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402

T_Q5_0 = 6
# Nemotron 3 Nano's template, its path for one user message: ChatML, an empty system turn, the reply
# opened by <think></think> with thinking off
TPL = (b"{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}"
       b"{{- '<|im_start|>system\\n<|im_end|>\\n' }}{%- for message in messages %}"
       b"{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
       b"{%- endfor %}{%- if add_generation_prompt %}{%- if enable_thinking %}"
       b"{{- '<|im_start|>assistant\\n<think>\\n' }}{%- else %}{{- '<|im_start|>assistant\\n<think></think>' }}"
       b"{%- endif %}{%- endif %}")
# Texts where tekken (no contractions, one digit at a time, upper / lower case runs) cuts otherwise
# than the other pre-tokenizers; every substring of each is a token
PIECES = ["a 1234567", "x  12 y", "it's 99", "'Re 3.14", "HelloWorld ok", " !!8x", "q 1 2  3", "they'LL 42"]
PATTERN = "MFMAFMMFA"


def q5_0_tensor(rng, M, K):
    """Random Q5_0 blocks: w = d * (q - 16), q five bits (16 low nibbles, then the 32 high bits)."""
    n = K // 32
    d = (rng.uniform(0.5, 1.5, (M, n, 1)) / (16 * np.sqrt(K))).astype(np.float16)
    body = rng.integers(0, 256, (M, n, 20), dtype=np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(M, n, 2), body], axis=2).tobytes()


MAKE = {T_Q8_0: q8_tensor, T_Q4_K: q4k_tensor, T_Q6_K: q6k_tensor, T_Q5_0: q5_0_tensor}


def arr(key, et, items):
    out = s(key.encode()) + struct.pack("<IIQ", ARR, et, len(items))
    return out + np.asarray(items, dtype="<u4").tobytes()


def vocabulary(rng):
    """arch_vocabulary's BPE tokens, the specials where Nemotron 3 has them: <unk> 0, <s> 1, </s> 2,
    <|im_start|> 10, <|im_end|> 11 (CONTROL), <think> 12, </think> 13 (USER_DEFINED)."""
    tokens, types, merges = arch_vocabulary(rng, "llama", 4096, pieces=PIECES)
    tokens, types = list(tokens), list(types)
    sp = {0: (b"<unk>", 3), 1: (b"<s>", 3), 2: (b"</s>", 3), 10: (b"<|im_start|>", 3), 11: (b"<|im_end|>", 3),
          12: (b"<think>", 4), 13: (b"</think>", 4)}
    moved = []
    for i, (t, ty) in sp.items():                   # the token that was there goes to the end
        if types[i] != 3:
            moved.append((tokens[i], types[i]))
        tokens[i], types[i] = t, ty
    # arch_vocabulary's own specials (ids 0..2) were replaced above; keep every BPE token
    for t, ty in moved:
        tokens.append(t)
        types.append(ty)
    return tokens, types, merges


def build(rng, vocab, moe=False, dim=96, hidden=256, pattern=PATTERN, heads=4, kvh=2, hd=32, H=6, N=16, G=2,
          conv=4, template=TPL, pre=b"pixtral", types=None, untied=True, hidden_of=None, extra=(), gated=False,
          E=8, K=4, F=32, Fsh=64, P=32):
    """A nemotron_h (or nemotron_h_moe) GGUF file in bytes."""
    types = types or {}
    tokens, ttypes, merges = vocab
    arch = b"nemotron_h_moe" if moe else b"nemotron_h"
    a = arch.decode()
    L = len(pattern)
    inner = H * P
    C = inner + 2 * G * N
    ffl = [(hidden_of(l) if hidden_of else hidden) if c == "F" else 0 for l, c in enumerate(pattern)]
    keys = [("general.architecture", STR, arch), ("general.type", STR, b"model"),
            (a + ".block_count", U32, L), (a + ".context_length", U32, 4096),
            (a + ".embedding_length", U32, dim), (a + ".attention.head_count", U32, heads),
            (a + ".attention.layer_norm_rms_epsilon", F32, 1e-5), (a + ".attention.layer_norm_epsilon", F32, 1e-5),
            (a + ".vocab_size", U32, len(tokens)), (a + ".rope.dimension_count", U32, hd),
            (a + ".ssm.conv_kernel", U32, conv), (a + ".ssm.state_size", U32, N), (a + ".ssm.group_count", U32, G),
            (a + ".ssm.inner_size", U32, inner), (a + ".ssm.time_step_rank", U32, H),
            (a + ".rope.scaling.finetuned", BOOL, False), (a + ".attention.key_length", U32, hd),
            (a + ".attention.value_length", U32, hd)]
    if moe:
        keys += [(a + ".expert_count", U32, E), (a + ".expert_used_count", U32, K),
                 (a + ".expert_feed_forward_length", U32, F), (a + ".expert_shared_feed_forward_length", U32, Fsh),
                 (a + ".expert_shared_count", U32, 1), (a + ".expert_weights_norm", BOOL, True),
                 (a + ".expert_weights_scale", F32, 2.5), (a + ".expert_gating_func", U32, 2)]
    keys += [("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, pre),
             ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, ttypes)),
             ("tokenizer.ggml.merges", ARR, (STR, merges)),
             ("tokenizer.ggml.bos_token_id", U32, 1), ("tokenizer.ggml.eos_token_id", U32, 11),
             ("tokenizer.ggml.add_bos_token", BOOL, True), ("tokenizer.ggml.add_eos_token", BOOL, False),
             ("tokenizer.chat_template", STR, template), ("general.quantization_version", U32, 2)]
    for k in extra:
        keys = [x for x in keys if x[0] != k[0]] + [k]
    blobs = [kv(*k) for k in keys]
    blobs.append(arr(a + ".feed_forward_length", U32, [F * K if moe and f else f for f in ffl]))
    blobs.append(arr(a + ".attention.head_count_kv", U32, [kvh if c == "A" else 0 for c in pattern]))

    tens = []

    def mat(name, M, Kd, kind):
        t = types.get(kind, T_Q5_0 if Kd == dim and Kd % 256 else T_Q8_0)
        tens.append((name, (Kd, M), t, MAKE[t](rng, M, Kd)))

    def mat3(name, M, Kd, n, kind):
        t = types.get(kind, T_Q5_0 if Kd == dim and Kd % 256 else T_Q8_0)
        tens.append((name, (Kd, M, n), t, b"".join(MAKE[t](rng, M, Kd) for _ in range(n))))

    def f32(name, dims, lo, hi):
        n = int(np.prod(dims))
        tens.append((name, dims, T_F32, rng.uniform(lo, hi, n).astype("<f4").tobytes()))
    V = len(tokens)
    mat("token_embd.weight", V, dim, "emb")
    if untied:
        mat("output.weight", V, dim, "out")
    f32("output_norm.weight", (dim,), 0.6, 1.4)
    for l, c in enumerate(pattern):
        b = "blk.%d." % l
        f32(b + "attn_norm.weight", (dim,), 0.6, 1.4)
        if c == "A":
            mat(b + "attn_q.weight", heads * hd, dim, "q")
            mat(b + "attn_k.weight", kvh * hd, dim, "k")
            mat(b + "attn_v.weight", kvh * hd, dim, "v")
            mat(b + "attn_output.weight", dim, heads * hd, "o")
        elif c == "M":
            mat(b + "ssm_in.weight", inner + C + H, dim, "in")
            f32(b + "ssm_conv1d.weight", (conv, C), -0.6, 0.6)
            f32(b + "ssm_conv1d.bias", (C,), -0.2, 0.2)
            f32(b + "ssm_dt.bias", (H,), -2.0, 1.0)
            tens.append((b + "ssm_a", (1, H), T_F32, (-np.exp(rng.uniform(-1.0, 1.5, H))).astype("<f4").tobytes()))
            f32(b + "ssm_d", (1, H), 0.5, 1.5)
            f32(b + "ssm_norm.weight", (inner // G, G), 0.6, 1.4)
            mat(b + "ssm_out.weight", dim, inner, "out_proj")
        elif moe:
            f32(b + "ffn_gate_inp.weight", (dim, E), -0.3, 0.3)
            f32(b + "exp_probs_b.bias", (E,), -0.1, 0.1)
            mat3(b + "ffn_up_exps.weight", F, dim, E, "up_exps")
            mat3(b + "ffn_down_exps.weight", dim, F, E, "down_exps")
            mat(b + "ffn_up_shexp.weight", Fsh, dim, "up_sh")
            mat(b + "ffn_down_shexp.weight", dim, Fsh, "down_sh")
        else:
            h = ffl[l]
            if gated:
                mat(b + "ffn_gate.weight", h, dim, "gate")
            mat(b + "ffn_up.weight", h, dim, "up")
            mat(b + "ffn_down.weight", dim, h, "down")
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(blobs)) + b"".join(blobs)
    off = 0
    info = b""
    for name, dims, t, data in tens:
        info += s(name.encode()) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        info += struct.pack("<IQ", t, off)
        off += (len(data) + 31) // 32 * 32
    out = head + info
    out += b"\0" * (-len(out) % 32)
    for _, _, _, data in tens:
        out += data + b"\0" * (-len(data) % 32)
    return out


def run(cmd, timeout=1800):
    r = subprocess.run(cmd, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout, r.stderr


def ids_of(eng, model, text, raw=True):
    rc, so, se = run(eng + ["-m", model, "-p", text, "-n", "0", "--print-tokens"] + (["--raw"] if raw else []))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", action="append", default=[], help="NAME=PATH [FLAGS]")
    ap.add_argument("--run", default="")
    ap.add_argument("--native", action="append", default=[], help="NAME=PATH, run without --run")
    ap.add_argument("--only", default="")
    ap.add_argument("--files", default="nm,nm-k", help="nme: the nemotron_h_moe file (not supported yet)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    want = lambda c: only is None or c in only   # noqa: E731
    bins = [(b.split("=", 1)[0], shlex.split(a.run) + shlex.split(b.split("=", 1)[1])) for b in a.bin]
    bins += [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in a.native]
    exact = [(n, e) for n, e in bins if not n.startswith("fast")]
    rng = np.random.default_rng(13)
    vocab = vocabulary(rng)
    files = {}
    tags = a.files.split(",")

    def put(tag, data):
        p = os.path.join(a.out, "synth-%s.gguf" % tag)
        open(p, "wb").write(data)
        files[tag] = p
    put("nm", build(rng, vocab))
    put("nm-k", build(rng, vocab, dim=256, hidden=512, heads=8, H=16, pre=b"tekken", untied=False,
                      types={"in": T_Q4_K, "q": T_Q4_K, "k": T_Q4_K, "v": T_Q4_K, "up": T_Q4_K, "emb": T_Q8_0,
                             "out_proj": T_Q4_K, "o": T_Q4_K, "down": T_Q6_K}))
    if "nme" in tags:
        put("nme", build(rng, vocab, moe=True))
    fails = 0
    ga_files = {k: ga.GGUF(p) for k, p in files.items()}

    prompt = ("the cat and the dog are 12 34 567 exact bytes, fast and same; it's ok they'LL "
              "x  12 y q 1 2  3 HelloWorld the model of the engine")
    logit_tags = [t for t in tags if t in files]
    if want("logits"):
        for tag in logit_tags:
            g = ga_files[tag]
            tok = arch_ref.tokenizer(g)
            ids = tok.raw(prompt)[:40]
            V = g.tensors["token_embd.weight"][0][1]
            for n in (5, 17, len(ids)):
                ref = arch_ref.forward(g, ids[:n], aq=True, verbose=False)
                refnq = arch_ref.forward(g, ids[:n], aq=False, verbose=False)
                for name, eng in bins:
                    out = os.path.join(a.out, "l-%s-%s-%d.bin" % (tag, name, n))
                    rc, so, se = run(eng + ["-m", files[tag], "--tokens", ",".join(map(str, ids[:n])), "-n", "0",
                                            "-t", "2", "--dump-logits", out])
                    if rc != 0 or not os.path.exists(out):
                        print("FAIL logits %s %s n=%d: exit %d %s" % (tag, name, n, rc, se.decode(errors="replace")[:300]))
                        fails += 1
                        continue
                    e = np.fromfile(out, "<f4").astype(np.float64)[:V]
                    d = kl(ref, e)
                    top = np.sort(ref)[-2:]
                    sep = top[1] - top[0] > max(0.05, 4 * np.abs(ref - refnq).max())
                    ok = d <= max(1e-4, 5 * kl(ref, refnq)) and (not sep or np.argmax(e) == np.argmax(ref))
                    print("%s logits %s %s n=%d: KL %.2e (reference rounded or not %.2e), argmax %s%s"
                          % ("ok  " if ok else "FAIL", tag, name, n, d, kl(ref, refnq),
                             "same" if np.argmax(e) == np.argmax(ref) else "differs",
                             "" if sep else " (near tie)"))
                    fails += not ok
    if want("same"):
        for tag in logit_tags:
            g = ga_files[tag]
            ids = arch_ref.tokenizer(g).raw(prompt)[:40]
            groups = {"exact": exact}
            groups.update({n: [(n, e)] for n, e in bins if n.startswith("fast")})
            for kind, bl in groups.items():
                seen = {}
                for name, eng in bl:
                    variants = [("t1", ["-t", "1"]), ("t3", ["-t", "3"])]
                    if kind == "exact":
                        variants.append(("tok", ["-t", "2", "--no-batch-prompt"]))
                    for vname, fl in variants:
                        out = os.path.join(a.out, "s-%s-%s-%s.bin" % (tag, name, vname))
                        rc, so, se = run(eng + ["-m", files[tag], "--tokens", ",".join(map(str, ids)), "-n", "8",
                                                "--dump-logits", out] + fl)
                        last = open(out, "rb").read() if rc == 0 and os.path.exists(out) else b"rc%d" % rc
                        outa = out + ".all"
                        rc2, _, _ = run(eng + ["-m", files[tag], "--tokens", ",".join(map(str, ids)), "-n", "0",
                                               "--dump-all-logits", outa] + fl)
                        alll = open(outa, "rb").read() if rc2 == 0 and os.path.exists(outa) else b"rc%d" % rc2
                        seen["%s %s" % (name, vname)] = (last, so, alll if kind == "exact" else b"")
                vals = set(seen.values())
                ok = len(vals) == 1 and len(seen) > 0
                print("%s same %s %s: %s" % ("ok  " if ok else "FAIL", tag, kind, ", ".join(sorted(seen))
                                             if ok else "; ".join("%s %s" % (k, hash(v)) for k, v in seen.items())))
                fails += not ok and len(seen) > 0
    if want("tok"):
        texts = PIECES + ["the 2024 model, 3 cats", "  123 4567 89", "a\n\n12\tb", "it's 1,234.5!",
                          "HelloWorld ABCdef xyZ"]
        for tag in ("nm", "nm-k"):
            tok = arch_ref.tokenizer(ga_files[tag])
            for name, eng in bins:
                bad = 0
                for t in texts:
                    got, exp = ids_of(eng, files[tag], t), tok.raw(t)
                    if got != exp:
                        print("FAIL tok %s %s %r: %s, reference %s" % (tag, name, t, got, exp))
                        bad += 1
                print("%s tok %s %s: %d texts" % ("ok  " if not bad else "FAIL", tag, name, len(texts)))
                fails += bad
    if want("chat"):
        for tag in ("nm",):
            g = ga_files[tag]
            tok = arch_ref.tokenizer(g)
            for t in ("hello world", "12 cats"):
                exp = tok.encode(arch_ref.chat_prompt(g, t))
                for name, eng in bins:
                    got = ids_of(eng, files[tag], t, raw=False)
                    ok = got == exp
                    print("%s chat %s %s %r%s" % ("ok  " if ok else "FAIL", tag, name, t,
                                                 "" if ok else ": %s, reference %s" % (got, exp)))
                    fails += not ok
    if want("refuse"):
        cases = [("ffnffn", dict(pattern="MFFMA"), "unsupported nemotron_h file"),
                 ("widths", dict(hidden_of=lambda l: 256 if l < 4 else 512), "unsupported nemotron_h file"),
                 ("gated", dict(gated=True), "unsupported nemotron_h file"),
                 ("conv3", dict(conv=3), "unsupported Mamba-2 shape"),
                 ("moe", dict(moe=True), "unsupported nemotron_h_moe file")]
        for tag, kw, needle in cases:
            p = os.path.join(a.out, "bad-nm-%s.gguf" % tag)
            open(p, "wb").write(build(rng, vocab, **kw))
            for name, eng in bins:
                rc, so, se = run(eng + ["-m", p, "-p", "x", "-n", "1"])
                msg = se.decode(errors="replace")
                ok = rc == 2 and needle in msg
                print("%s refuse %s %s: exit %d, %s" % ("ok  " if ok else "FAIL", tag, name, rc, msg.strip()[:160]))
                fails += not ok
    print("FAILED" if fails else "PASS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
