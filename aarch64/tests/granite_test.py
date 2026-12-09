#!/usr/bin/env python3
"""granite_test.py -- Granite 4.0-H (GGUF granitehybrid: Mamba-2 and attention layers), Granite 4.1
and 4.2 (granite: the dbrx and granite-docling pre-tokenizers, templates 14 to 16) on small
generated files, on either engine.

  granite_test.py --out DIR --bin NAME=PATH [--bin ...] [--native NAME=PATH ...]
                  [--run "qemu-aarch64 -cpu max"] [--only CHECK,...]

Writes into DIR the files below (python3 + numpy; the GGUF writer and vocabulary of gen_gguf.py)
and checks each engine binary against scripts/arch_ref.py (float64 forward pass, its tokenizer and
the file's chat template rendered with jinja2). --bin binaries run under --run, --native ones
without it (the x86 engine beside the ARM64 builds under qemu). A NAME starting with "fast" runs
in fast mode: checked against the reference, not byte for byte.

  synth-gh.gguf      dim 128, six layers: Mamba-2 (8 heads of 32, state 16, one group) and
                     attention at layers 2 and 5 (4 heads of 32, 2 KV heads, no RoPE); a dense
                     SwiGLU FFN of 256 in every layer; Granite's four scales; pre-tokenizer dbrx;
                     a Granite 4.0 template; all matrices Q8_0
  synth-gh-k.gguf    dim 256, Mamba-2 16 heads of 32, state 16, two groups (ssm_norm [256, 2]);
                     ssm_in, attn_q / k / v, ffn_gate / up Q4_K, ssm_out and ffn_down Q6_K,
                     attn_output Q5_K
  synth-g41.gguf     granite (4.1): pre-tokenizer dbrx, the 4.1 template (no default system message)
  synth-g42.gguf     granite (4.2): pre-tokenizer granite-docling, ChatML with <think></think>

  logits  the last position's logits after prompts of 5, 17 and 40 tokens (--dump-logits)
          against the reference with matmul inputs rounded to Q8_0 blocks: KL at most 1e-4 or five
          times the reference's own distance from its unrounded pass (two positions of these
          files are about 1e-2 apart), the same argmax where the reference's top two are apart
  same    every exact binary: the logits of every prompt position (--dump-all-logits) and the
          8 tokens after a 40-token prompt, at 1 and 3 threads, one token at a time
          (--no-batch-prompt) and in chunks, the same bytes; each fast binary: its own bytes at
          1 and 3 threads
  tok     --raw texts (digits in runs, spaces before digits, contractions, punctuation) on the
          dbrx and granite-docling files: the reference tokenizer's ids
  chat    -p TEXT on synth-gh, synth-g41, synth-g42: the ids of the file's template rendered
          with jinja2 (one user message, generation prompt), tokenized by the reference
  refuse  experts (h-tiny / h-small), rope.scaling.finetuned true, head_count_kv one number,
          conv kernel 3, state size 6: exit 2 and the line of each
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
from gen_gguf import (ARR, BOOL, F32, I32, STR, T_F32, T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0, U32,  # noqa: E402
                      GRANITE_SCALES, arch_vocabulary, kv, q4k_tensor, q5k_tensor, q6k_tensor, q8_tensor, s)
import arch_ref  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402

# Granite 4.0's template, its path without tools or documents
TPL40 = (b"{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content'] %}"
         b"{%- set loop_messages = messages[1:] %}{%- else %}{%- set system_message = \"You are a helpful "
         b"assistant. Please ensure responses are professional, accurate, and safe.\" %}"
         b"{%- set loop_messages = messages %}{%- endif %}"
         b"{{- '<|start_of_role|>system<|end_of_role|>' + system_message + '<|end_of_text|>\\n' }}"
         b"{%- for message in loop_messages %}{{- '<|start_of_role|>' + message['role'] + '<|end_of_role|>'"
         b" + message['content'] + '<|end_of_text|>\\n' }}{%- endfor %}"
         b"{%- if add_generation_prompt %}{{- '<|start_of_role|>assistant<|end_of_role|>' }}{%- endif %}")
# Granite 4.1's: the same turns, no default system message (and the tool text the engine knows it by)
TPL41 = (b"{%- set tools_system_message_prefix = 'You are a helpful assistant with access to tools.' %}"
         b"{%- for message in messages %}{{- '<|start_of_role|>' + message['role'] + '<|end_of_role|>'"
         b" + message['content'] + '<|end_of_text|>\\n' }}{%- endfor %}"
         b"{%- if add_generation_prompt %}{{- '<|start_of_role|>assistant<|end_of_role|>' }}{%- endif %}")
# Granite 4.2's: ChatML, an empty system turn, <think></think> with thinking off
TPL42 = (b"{{- '<|im_start|>system\\n<|im_end|>\\n' }}{%- for message in messages %}"
         b"{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
         b"{%- endfor %}{%- if add_generation_prompt %}{%- if enable_thinking is defined and enable_thinking %}"
         b"{{- '<|im_start|>assistant\\n<think>' }}{%- else %}{{- '<|im_start|>assistant\\n<think></think>' }}"
         b"{%- endif %}{%- endif %}")
# Texts where dbrx (\p{N}{1,3}, no whole-token rule) and granite-docling (GPT-2's expression,
# numbers in runs) cut otherwise than the other pre-tokenizers; every substring of each is a token
PIECES = ["a 1234567", "x  12 y", "it's 99", "'Re 3.14", "b\t\t7c", " !!8x", "q 1 2  3", "they'LL 42"]


def arr(key, et, items):
    out = s(key.encode()) + struct.pack("<IIQ", ARR, et, len(items))
    return out + np.asarray(items, dtype="<u4").tobytes()


def build(rng, arch=b"granitehybrid", dim=128, hidden=256, layers=6, attn=(2, 5), heads=4, kvh=2,
          H=8, N=16, G=1, conv=4, vocab=None, template=TPL40, pre=b"dbrx", types=None, drop_key=None,
          extra=(), kv_scalar=False, untied=False):
    """A granitehybrid (or, arch granite, a Granite 4.1 / 4.2-shaped) GGUF file in bytes."""
    types = types or {}
    tokens, ttypes, merges = vocab
    a = arch.decode()
    hd = dim // heads
    inner = 2 * dim
    C = inner + 2 * G * N
    keys = [("general.architecture", STR, arch), ("general.type", STR, b"model"),
            (a + ".block_count", U32, layers), (a + ".context_length", U32, 4096),
            (a + ".embedding_length", U32, dim), (a + ".feed_forward_length", U32, hidden),
            (a + ".attention.head_count", U32, heads),
            (a + ".rope.freq_base", F32, 10000.0), (a + ".attention.layer_norm_rms_epsilon", F32, 1e-5),
            (a + ".vocab_size", U32, len(tokens))]
    keys += [(a + "." + k, F32, v) for k, v in GRANITE_SCALES.items()]
    if arch == b"granitehybrid":
        keys += [(a + ".expert_count", U32, 0), (a + ".ssm.conv_kernel", U32, conv),
                 (a + ".ssm.state_size", U32, N), (a + ".ssm.group_count", U32, G),
                 (a + ".ssm.inner_size", U32, inner), (a + ".ssm.time_step_rank", U32, H),
                 (a + ".rope.scaling.finetuned", BOOL, False)]
        if kv_scalar:
            keys.append((a + ".attention.head_count_kv", U32, kvh))
    else:
        keys.append((a + ".attention.head_count_kv", U32, kvh))
    specials = {t: i for i, t in enumerate(tokens) if ttypes[i] == 3}
    eos = specials.get(b"<|im_end|>", specials.get(b"<|end_of_text|>", 0))
    keys += [("tokenizer.ggml.model", STR, b"gpt2"), ("tokenizer.ggml.pre", STR, pre),
             ("tokenizer.ggml.tokens", ARR, (STR, tokens)), ("tokenizer.ggml.token_type", ARR, (I32, ttypes)),
             ("tokenizer.ggml.merges", ARR, (STR, merges)),
             ("tokenizer.ggml.bos_token_id", U32, eos), ("tokenizer.ggml.eos_token_id", U32, eos),
             ("tokenizer.ggml.add_bos_token", BOOL, False), ("tokenizer.chat_template", STR, template),
             ("general.quantization_version", U32, 2)]
    for k in extra:
        keys = [x for x in keys if x[0] != k[0]] + [k]
    blobs = [kv(*k) for k in keys if k[0] != drop_key]
    if arch == b"granitehybrid" and not kv_scalar:
        blobs.append(arr(a + ".attention.head_count_kv", U32, [kvh if l in attn else 0 for l in range(layers)]))

    tens = []                                       # (name, dims, type, bytes)

    def mat(name, M, K, kind):
        t = types.get(kind, T_Q8_0)
        mk = {T_Q8_0: q8_tensor, T_Q4_K: q4k_tensor, T_Q6_K: q6k_tensor, T_Q5_K: q5k_tensor}[t]
        tens.append((name, (K, M), t, mk(rng, M, K)))

    def f32(name, dims, lo, hi):
        n = int(np.prod(dims))
        tens.append((name, dims, T_F32, rng.uniform(lo, hi, n).astype("<f4").tobytes()))
    V = len(tokens)
    mat("token_embd.weight", V, dim, "emb")
    if untied:
        mat("output.weight", V, dim, "out")
    f32("output_norm.weight", (dim,), 0.6, 1.4)
    for l in range(layers):
        b = "blk.%d." % l
        f32(b + "attn_norm.weight", (dim,), 0.6, 1.4)
        f32(b + "ffn_norm.weight", (dim,), 0.6, 1.4)
        if arch != b"granitehybrid" or l in attn:
            mat(b + "attn_q.weight", heads * hd, dim, "q")
            mat(b + "attn_k.weight", kvh * hd, dim, "k")
            mat(b + "attn_v.weight", kvh * hd, dim, "v")
            mat(b + "attn_output.weight", dim, heads * hd, "o")
        else:
            mat(b + "ssm_in.weight", inner + C + H, dim, "in")
            f32(b + "ssm_conv1d.weight", (conv, C), -0.6, 0.6)
            f32(b + "ssm_conv1d.bias", (C,), -0.2, 0.2)
            f32(b + "ssm_dt.bias", (H,), -2.0, 1.0)
            tens.append((b + "ssm_a", (1, H), T_F32, (-np.exp(rng.uniform(-1.0, 1.5, H))).astype("<f4").tobytes()))
            f32(b + "ssm_d", (1, H), 0.5, 1.5)
            f32(b + "ssm_norm.weight", (inner,) if G == 1 else (inner // G, G), 0.6, 1.4)
            mat(b + "ssm_out.weight", dim, inner, "out_proj")
        mat(b + "ffn_gate.weight", hidden, dim, "gate")
        mat(b + "ffn_up.weight", hidden, dim, "up")
        mat(b + "ffn_down.weight", dim, hidden, "down")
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
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    want = lambda c: only is None or c in only   # noqa: E731
    bins = [(b.split("=", 1)[0], shlex.split(a.run) + shlex.split(b.split("=", 1)[1])) for b in a.bin]
    bins += [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in a.native]
    exact = [(n, e) for n, e in bins if not n.startswith("fast")]
    rng = np.random.default_rng(11)
    vocab = arch_vocabulary(rng, "granite", 4099, pieces=PIECES)
    # ChatML's tokens for the 4.2 file, after the rest of the vocabulary
    t42 = (list(vocab[0]) + [b"<|im_start|>", b"<|im_end|>", b"<think>", b"</think>"],
           list(vocab[1]) + [3, 3, 4, 4], vocab[2])
    files = {}

    def put(tag, data):
        p = os.path.join(a.out, "synth-%s.gguf" % tag)
        open(p, "wb").write(data)
        files[tag] = p
    put("gh", build(rng, vocab=vocab))
    put("gh-k", build(rng, vocab=vocab, dim=256, hidden=512, heads=8, H=16, G=2,
                      types={"in": T_Q4_K, "q": T_Q4_K, "k": T_Q4_K, "v": T_Q4_K, "gate": T_Q4_K,
                             "up": T_Q4_K, "out_proj": T_Q6_K, "down": T_Q6_K, "o": T_Q5_K}))
    put("g41", build(rng, arch=b"granite", vocab=vocab, layers=2, template=TPL41))
    put("g42", build(rng, arch=b"granite", vocab=t42, layers=2, template=TPL42, pre=b"granite-docling",
                     untied=True))
    fails = 0
    ga_files = {k: ga.GGUF(p) for k, p in files.items()}

    prompt = ("the cat and the dog are 12 34 567 exact bytes, fast and same; it's ok they'LL "
              "x  12 y q 1 2  3 the model of the engine")
    if want("logits"):
        for tag in ("gh", "gh-k"):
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
        for tag in ("gh", "gh-k"):
            g = ga_files[tag]
            ids = arch_ref.tokenizer(g).raw(prompt)[:40]
            groups = {"exact": exact}                       # fast binaries: each on its own
            groups.update({n: [(n, e)] for n, e in bins if n.startswith("fast")})
            for kind, bl in groups.items():
                seen = {}
                for name, eng in bl:
                    variants = [("t1", ["-t", "1"]), ("t3", ["-t", "3"])]
                    if kind == "exact":                     # (and a chunked prompt)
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
        texts = PIECES + ["the 2024 model, 3 cats", "  123 4567 89", "a\n\n12\tb", "it's 1,234.5!"]
        for tag in ("gh", "g42"):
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
        for tag in ("gh", "g41", "g42"):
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
        cases = [("moe", dict(extra=[("granitehybrid.expert_count", U32, 4)]), "unsupported granitehybrid file"),
                 ("rope", dict(extra=[("granitehybrid.rope.scaling.finetuned", BOOL, True)]),
                  "unsupported granitehybrid file"),
                 ("kv1", dict(kv_scalar=True), "unsupported granitehybrid file"),
                 ("conv3", dict(conv=3), "unsupported Mamba-2 shape"),
                 ("state6", dict(N=6), "unsupported Mamba-2 shape")]
        for tag, kw, needle in cases:
            p = os.path.join(a.out, "bad-gh-%s.gguf" % tag)
            open(p, "wb").write(build(rng, vocab=vocab, **kw))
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
