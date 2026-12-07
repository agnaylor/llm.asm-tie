#!/usr/bin/env python3
"""
test_export.py -- scripts/export_weights.py on fabricated checkpoints
(scripts/make_synth_hf.py), no real weights needed:

  1. single model.safetensors, v2 and v1; with --old (a copy of the exporter
     before sharded-checkpoint support) the output must be byte-identical to
     that version's
  2. the same tensors in 3 shards with model.safetensors.index.json, in 2
     shards without the index, with a tied lm_head.weight in the last shard,
     and with list-style tokenizer merges: identical to (1)
  3. untied lm_head (tie_word_embeddings false, as in Qwen3-8B+): v2 and v1,
     single == 2 shards; header (tied flag clear, off_lm_head at 112 64-byte
     aligned after the final norm, file size); the head's rows decode to
     lm_head.weight within half a Q8_0 step; refused: --embed-quant q4_0,
     --q4-version 3 with Q4 layers; with --engine, the engine's logits at
     the first position equal a numpy forward pass that reads lm_head.weight
  4. a second shape (dim 160, hidden 608: K not a multiple of 128) single vs
     sharded
  5. a failed export (checkpoint without model.norm.weight, found only after
     every layer is written) leaves an existing output file's bytes as they
     were and no temporary file; a successful one replaces it
  6. refused with exit 2: num_attention_heads 0; an index that names a shard
     outside the checkpoint directory (../, a subdirectory, an absolute
     path); a tensor whose data offsets are reversed, negative or past the
     end of its shard; a shard cut short
  7. Q4 (.asmbin v4: the v2 header with the projection mask at offset 120;
     --q4-version 3 for the earlier header): --quant q4_0 / q4_k, --embed-quant
     q4_0, --q8-keep, --q4-search none and --imatrix on a shape whose rows
     are multiples of 256: single == sharded, header flags and mask, file
     size, the reference decoders reproduce the weights within the
     quantization step, and (with --q4-ref, the exporter of upstream pull
     request #64) byte-identical files; refusals: Q4_K or Q4_0 on rows that are
     not multiples of 256 / 64, fp32 scales, an imatrix of another model, an
     unknown --q8-keep group
  8. optionally (--engine build/asm-llm): the engine loads the exported files
     and prints the same bytes at 1 and 3 threads; (--engines X86 A64
     [--run PREFIX]): both engines load the exported files and print the same
     bytes
  9. Qwen3.5 (.asmbin v3 with a layer table): a fabricated hybrid checkpoint,
     fp16 and fp32 scales: byte-identical to the upstream exporter that
     defined the format (--old35, optional), single file == shards == with a
     tied lm_head.weight; header fields; an untied lm_head written right after
     the embedding (offset 112); a DeltaNet head dim other than 128 and any Q4
     option refused; optionally (--engines35
     X86_QWEN35 A64) both engines print the same bytes on the exported files

Usage: test_export.py --work DIR [--old OLD_EXPORTER.py] [--engine build/asm-llm]
                      [--q4-ref Q4_EXPORTER.py] [--engines BIN_X86 BIN_A64 --run "qemu-aarch64"]
                      [--old35 UPSTREAM_V3_EXPORTER.py] [--engines35 BIN_X86_QWEN35 BIN_A64]
"""

import argparse
import filecmp
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPORT = os.path.join(HERE, "export_weights.py")
MAKE = os.path.join(HERE, "make_synth_hf.py")

fails = []


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)


def make(d, *args):
    if os.path.exists(d):
        shutil.rmtree(d)
    r = run([sys.executable, MAKE, "--out", d, *args])
    if r.returncode:
        sys.exit(f"make_synth_hf failed: {r.stderr.decode()}")


def export(exporter, d, out, scale="fp16", *extra):
    r = run([sys.executable, exporter, "--model-dir", d, "--out", out, "--scale-dtype", scale, *extra])
    return r


def header(path):
    with open(path, "rb") as f:
        h = f.read(128)
    return dict(version=struct.unpack_from("<I", h, 4)[0], flags=struct.unpack_from("<I", h, 60)[0],
                q4_mask=struct.unpack_from("<I", h, 112 if struct.unpack_from("<I", h, 4)[0] == 3 else 120)[0],
                lm_head=struct.unpack_from("<Q", h, 112)[0] if struct.unpack_from("<I", h, 4)[0] != 3 else 0,
                file_size=struct.unpack_from("<Q", h, 104)[0])


def untied_tests(a, w):
    """Section 3 of the module docstring. Returns the untied files for the engine runs."""
    import export_weights as ew
    d1, d2 = os.path.join(w, "tiny-untied"), os.path.join(w, "tiny-untied-sh")
    make(d1, "--shape", "tiny", "--untied")
    make(d2, "--shape", "tiny", "--untied", "--shards", "2")
    files = {}
    for scale in ("fp16", "fp32"):
        o1, o2 = os.path.join(w, f"untied-{scale}.asmbin"), os.path.join(w, f"untied-{scale}-sh.asmbin")
        r1, r2 = export(EXPORT, d1, o1, scale), export(EXPORT, d2, o2, scale)
        ok = r1.returncode == 0 and r2.returncode == 0
        check(f"untied lm_head {scale}: exports succeed, single == sharded", ok and same(o1, o2),
              (r1.stderr + r2.stderr).decode()[-400:])
        if not ok:
            continue
        files[scale] = o1
        with open(o1, "rb") as f:
            blob = f.read()
        ver, dim = struct.unpack_from("<II", blob, 4)
        vocab, = struct.unpack_from("<I", blob, 32)
        flags, = struct.unpack_from("<I", blob, 60)
        off_norm, size, off_lm = struct.unpack_from("<QQQ", blob, 96)
        k = dim + dim // (16 if scale == "fp16" else 8)
        check(f"untied lm_head {scale}: header (v{ver}, tied flag clear, head after the final norm, file size)",
              ver == (2 if scale == "fp16" else 1) and flags & 1 == 0 and off_lm % 64 == 0
              and off_lm == ew.align64(off_norm + 4 * dim) and size == ew.align64(off_lm + vocab * k) == len(blob),
              f"v{ver} flags {flags:#x} off_norm {off_norm} off_lm {off_lm} size {size} len {len(blob)}")
        rows = np.frombuffer(blob, np.uint8, vocab * k, off_lm).reshape(vocab, k)
        q = rows[:, :dim].copy().view(np.int8).astype(np.float32).reshape(vocab, dim // 32, 32)
        sc = (rows[:, dim:].copy().view("<f2") if scale == "fp16" else rows[:, dim:].copy().view("<f4")).astype(np.float32)
        got = q * sc[:, :, None]
        want = ew.Checkpoint(d1).read_rows_f32("lm_head.weight", 0, vocab).reshape(vocab, dim // 32, 32)
        err = np.abs(got - want).max(axis=2) / np.maximum(sc, 1e-30)
        check(f"untied lm_head {scale}: rows decode to lm_head.weight within half a step", float(err.max()) <= 0.5 + 1e-3,
              f"largest error {float(err.max()):.4f} steps")
    o = os.path.join(w, "untied-bad.asmbin")
    for label, extra, text in (("--embed-quant q4_0", ["--embed-quant", "q4_0"], "needs tied embeddings"),
                               ("--q4-version 3", ["--quant", "q4_0", "--q4-version", "3"], "--q4-version 4")):
        if os.path.exists(o):
            os.remove(o)
        r = export(EXPORT, d1, o, "fp16", *extra)
        msg = r.stderr.decode()
        check(f"untied lm_head with {label} refused (exit 2, message, no output)",
              r.returncode == 2 and text in msg and not os.path.exists(o), msg[-300:])
    if a.engine and "fp16" in files:
        import eval_quant
        ref = eval_quant.Bf16Ref(d1, fake_quant="q8_0")
        ref.act_quant = eval_quant.act_q8
        toks = [17, 42, 7, 900, 33, 5, 1000, 2000]
        want = ref.logits(toks)
        got = eval_quant.asm_logits(a.engine, files["fp16"], toks, 2, ref.emb_rows)
        spread = want.max(axis=1) - want.min(axis=1)
        rel = np.abs(want - got).max(axis=1) / spread
        ref.head = ref.emb                       # the same pass with the embedding as the head
        tied = np.abs(ref.logits(toks[:1])[0] - want[0]).max() / spread[0]
        # Position 0 (attention over itself only) agrees to the float summation order; later
        # positions of this random tiny model carry roundings that fall the other way, about 1% of
        # the spread with a tied head as with this one, so they are reported, not held to it.
        check("untied lm_head: engine logits at position 0 equal the numpy forward pass on lm_head.weight "
              "(%.2g of the spread; with the embedding as the head %.2g; later positions at most %.2g)"
              % (rel[0], tied, float(rel.max())), rel[0] <= 1e-4 and tied > 0.1 and got.argmax(1)[0] == want.argmax(1)[0])
    return files


def q4_tests(a, w):
    """Section 5 of the module docstring. Returns the Q4 files for the engine runs."""
    import export_weights as ew
    k1, k3 = os.path.join(w, "k256-single"), os.path.join(w, "k256-sharded")
    make(k1, "--shape", "k256")
    make(k3, "--shape", "k256", "--shards", "3")
    rng = np.random.default_rng(5)
    dims = dict(qkv=256, o=256, gate_up=256, down=512)
    im = {f"{l}.{g}": (rng.random(k, dtype=np.float32) ** 4 + np.float32(1e-3)) for l in range(2) for g, k in dims.items()}
    imx = os.path.join(w, "k256-imatrix.npz")
    np.savez_compressed(imx, ntokens=np.int64(1000), **im)
    bad = os.path.join(w, "k256-imatrix-3layers.npz")
    np.savez_compressed(bad, ntokens=np.int64(1000), **im, **{f"2.{g}": im[f"0.{g}"] for g in dims})

    # label -> (extra args, version, flags beyond tied|qknorm|fp16 (= 7), mask)
    cases = [
        ("q4_0", ["--quant", "q4_0"], 4, 8, 0x7F),
        ("q4_k", ["--quant", "q4_k"], 4, 8 | 32, 0x7F),
        ("q4_0-embed", ["--quant", "q4_0", "--embed-quant", "q4_0"], 4, 8 | 16, 0x7F),
        ("q4_k-embed", ["--quant", "q4_k", "--embed-quant", "q4_0"], 4, 8 | 16 | 32, 0x7F),
        ("q8-embed-q4", ["--embed-quant", "q4_0"], 4, 16, 0),
        ("q4_0-keep-qkv-down", ["--quant", "q4_0", "--q8-keep", "qkv,down"], 4, 8, 0x38),
        ("q4_k-keep-o-gate_up", ["--quant", "q4_k", "--q8-keep", "o,gate_up"], 4, 8 | 32, 0x47),
        ("q4_0-keep-all", ["--quant", "q4_0", "--q8-keep", "qkv,o,gate_up,down"], 2, 0, 0),
        ("q4_0-search-none", ["--quant", "q4_0", "--q4-search", "none"], 4, 8, 0x7F),
        ("q4_0-imatrix", ["--quant", "q4_0", "--imatrix", imx], 4, 8, 0x7F),
        ("q4_k-imatrix", ["--quant", "q4_k", "--imatrix", imx], 4, 8 | 32, 0x7F),
        ("q4_k-v3", ["--quant", "q4_k", "--q4-version", "3"], 3, 8 | 32, 0x7F),
    ]
    files = {}
    q8 = os.path.join(w, "k256-q8.asmbin")
    r = export(EXPORT, k1, q8)
    check("k256 Q8_0 export", r.returncode == 0, r.stderr.decode()[-300:])
    for label, extra, ver, fl, mask in cases:
        o1, o3 = os.path.join(w, f"k256-{label}.asmbin"), os.path.join(w, f"k256-{label}-sh.asmbin")
        r1, r3 = export(EXPORT, k1, o1, "fp16", *extra), export(EXPORT, k3, o3, "fp16", *extra)
        ok = r1.returncode == 0 and r3.returncode == 0
        check(f"{label}: exports succeed, single == sharded", ok and same(o1, o3), (r1.stderr + r3.stderr).decode()[-400:])
        if not ok:
            continue
        h = header(o1)
        check(f"{label}: header version {ver}, flags, mask 0x{mask:02x}, file size",
              h["version"] == ver and h["flags"] == (7 | fl) and h["q4_mask"] == mask and h["lm_head"] == 0
              and h["file_size"] == os.path.getsize(o1), str(h))
        if label == "q4_0-keep-all":
            check(f"{label}: identical to the Q8_0 file", same(o1, q8))
        if a.q4_ref and ver != 3:
            o2 = os.path.join(w, f"k256-{label}-ref.asmbin")
            r2 = export(a.q4_ref, k1, o2, "fp16", *extra)
            check(f"{label}: byte-identical to the exporter of upstream pull request #64", r2.returncode == 0 and same(o1, o2),
                  r2.stderr.decode()[-300:])
        files[label] = o1
    if not a.q4_ref:
        print("SKIP comparison with the exporter of upstream pull request #64 (no --q4-ref)")

    # the reference decoders reproduce random weights within the quantization step
    x = (rng.standard_normal((9, 512)) * 0.05).astype(np.float32)
    x[3] = 0.0
    x[4, :256] = 0.0
    d0 = ew.dequantize_q4_0_rows(ew.quantize_matrix_q4_0_row_split(x), 9, 512)
    dk = ew.dequantize_q4k_rows(ew.quantize_matrix_q4k_row_split(x), 9, 512)
    bmax = np.abs(x).reshape(9, 16, 32).max(axis=2).repeat(32, axis=1)
    check("Q4_0 round trip: error within a quarter of each block's range", bool(np.all(np.abs(d0 - x) <= 0.25 * bmax + 1e-7)),
          f"max {np.max(np.abs(d0 - x))}")
    check("Q4_K round trip: error within a quarter of each block's range", bool(np.all(np.abs(dk - x) <= 0.25 * bmax + 1e-7)),
          f"max {np.max(np.abs(dk - x))}")
    check("Q4 round trip: zero rows and zero blocks decode to zero",
          not d0[3].any() and not dk[3].any() and not d0[4, :256].any() and not dk[4, :256].any())
    b0 = ew.quantize_matrix_q4_0_row_split(x)
    check("Q4 quantizers: rows are independent (a row alone gives the same bytes)",
          all(ew.quantize_matrix_q4_0_row_split(x[i:i + 1]) == b0[i * 288:(i + 1) * 288] for i in range(9))
          and all(ew.quantize_matrix_q4k_row_split(x[i:i + 1]) == ew.quantize_matrix_q4k_row_split(x)[i * 288:(i + 1) * 288]
                  for i in range(9)))

    # refusals: exit 2, one error line, no output file
    tiny = os.path.join(w, "tiny-single")
    s4 = os.path.join(w, "s4-single")
    refusals = [
        ("Q4_K on rows of 64 / 96 (tiny)", tiny, "fp16", ["--quant", "q4_k"], "multiples of 256"),
        ("Q4_0 on rows of 96 (tiny down_proj)", tiny, "fp16", ["--quant", "q4_0"], "multiples of 64"),
        ("Q4_0 embedding on dim 160 (s4)", s4, "fp16", ["--embed-quant", "q4_0"], "multiple of 64"),
        ("Q4 with fp32 scales", k1, "fp32", ["--quant", "q4_0"], "fp16"),
        ("imatrix of a model with another layer count", k1, "fp16", ["--quant", "q4_k", "--imatrix", bad], "does not match"),
        ("unknown --q8-keep group", k1, "fp16", ["--quant", "q4_0", "--q8-keep", "mlp"], "unknown group"),
    ]
    for label, d, scale, extra, text in refusals:
        o = os.path.join(w, "refused.asmbin")
        if os.path.exists(o):
            os.remove(o)
        r = export(EXPORT, d, o, scale, *extra)
        msg = r.stderr.decode()
        check(f"refused: {label} (exit 2, message, no output)",
              r.returncode == 2 and text in msg and msg.startswith("error: ") and not os.path.exists(o), msg[-300:])
    o = os.path.join(w, "tiny-q4_0-keep-down.asmbin")
    r = export(EXPORT, tiny, o, "fp16", "--quant", "q4_0", "--q8-keep", "down")
    check("tiny Q4_0 with down_proj kept Q8_0 (rows 64 and 128)", r.returncode == 0 and header(o)["q4_mask"] == 0x3F,
          r.stderr.decode()[-300:])
    files["tiny-q4_0-keep-down"] = o
    return files


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{(': ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


def same(a, b):
    return os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False)


def edit_json(path, fn):
    with open(path) as f:
        j = json.load(f)
    fn(j)
    with open(path, "w") as f:
        json.dump(j, f)


def edit_st_header(path, fn):
    """Rewrite a safetensors header (data offsets are relative to its end)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr, data = json.loads(f.read(n)), f.read()
    fn(hdr)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + data)


def refused(name, d, out, expect):
    """Export of d must fail with exit 2 and `expect` in the message, and
    leave neither an output file nor a temporary file."""
    out_dir = os.path.dirname(out)
    before = sorted(os.listdir(out_dir))
    r = export(EXPORT, d, out)
    msg = r.stderr.decode()
    check(f"{name}: refused (exit 2, message, no output)",
          r.returncode == 2 and expect in msg and "Traceback" not in msg
          and sorted(os.listdir(out_dir)) == before, f"rc={r.returncode} {msg[-300:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--old", help="exporter before sharded support (git show <rev>:scripts/export_weights.py)")
    ap.add_argument("--engine", help="asm-llm binary to load the exported files with")
    ap.add_argument("--q4-ref", help="exporter of upstream pull request #64 (git show COMPAT_REF:scripts/export_weights.py)")
    ap.add_argument("--engines", nargs=2, metavar=("X86", "A64"))
    ap.add_argument("--run", default="", help="prefix for the A64 binary (e.g. qemu-aarch64)")
    ap.add_argument("--old35", help="upstream exporter that introduced .asmbin v3 (git show <rev>:scripts/export_weights.py)")
    ap.add_argument("--engines35", nargs=2, metavar=("X86_QWEN35", "A64"))
    ap.add_argument("--up35q4", help="upstream exporter with Qwen3.5 Q4_0 slots, upstream #116 "
                    "(git show <rev>:scripts/export_weights.py)")
    a = ap.parse_args()
    w = a.work
    os.makedirs(w, exist_ok=True)

    single = os.path.join(w, "tiny-single")
    make(single, "--shape", "tiny")
    outs = {}
    for scale in ("fp16", "fp32"):
        old = os.path.join(w, f"old-{scale}.asmbin")
        new = os.path.join(w, f"new-{scale}.asmbin")
        r2 = export(EXPORT, single, new, scale)
        check(f"single-file {scale}: export succeeds", r2.returncode == 0, r2.stderr.decode()[-400:])
        if a.old:
            r1 = export(a.old, single, old, scale)
            check(f"single-file {scale}: byte-identical to the previous exporter", r1.returncode == 0 and same(old, new),
                  r1.stderr.decode()[-400:])
        outs[scale] = new

    variants = [
        ("3 shards + index", ["--shards", "3"]),
        ("2 shards, no index", ["--shards", "2", "--no-index"]),
        ("4 shards + tied lm_head.weight", ["--shards", "4", "--lm-head"]),
        ("1 file + tied lm_head.weight", ["--lm-head"]),
        ("list-style merges, 3 shards", ["--shards", "3", "--merges", "list"]),
    ]
    for label, args in variants:
        d = os.path.join(w, "tiny-v")
        make(d, "--shape", "tiny", *args)
        for scale in ("fp16", "fp32"):
            o = os.path.join(w, f"v-{scale}.asmbin")
            r = export(EXPORT, d, o, scale)
            check(f"{label} {scale}: identical to single-file", r.returncode == 0 and same(o, outs[scale]),
                  r.stderr.decode()[-400:])
            if a.old and "lm_head" in label and scale == "fp16" and "1 file" in label:
                o2 = os.path.join(w, "v-old.asmbin")
                r = export(a.old, d, o2, scale)
                check(f"{label}: previous exporter gives the same bytes", r.returncode == 0 and same(o2, o))

    untied = untied_tests(a, w)

    # A late failure must not touch an existing output file.
    d = os.path.join(w, "tiny-bad")
    out_dir = os.path.join(w, "atomic")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    o = os.path.join(out_dir, "model.asmbin")
    kept = b"existing output file\n" * 1000
    with open(o, "wb") as f:
        f.write(kept)
    make(d, "--shape", "tiny")
    edit_st_header(os.path.join(d, "model.safetensors"), lambda h: h.pop("model.norm.weight"))
    r = export(EXPORT, d, o)
    msg = r.stderr.decode()
    with open(o, "rb") as f:
        untouched = f.read() == kept
    check("missing model.norm.weight: exit 2, existing output untouched, no temporary file",
          r.returncode == 2 and "model.norm.weight not found" in msg and untouched
          and os.listdir(out_dir) == ["model.asmbin"], f"rc={r.returncode} {msg[-300:]} {os.listdir(out_dir)}")
    r = export(EXPORT, single, o)
    check("successful export replaces an existing output, no temporary file",
          r.returncode == 0 and same(o, outs["fp16"]) and os.listdir(out_dir) == ["model.asmbin"]
          and os.stat(o).st_mode == os.stat(outs["fp16"]).st_mode, r.stderr.decode()[-300:])
    o = os.path.join(out_dir, "refused.asmbin")

    for label, head_dim in (("num_attention_heads 0", 32), ("num_attention_heads 0, no head_dim", None)):
        make(d, "--shape", "tiny")

        def no_heads(c):
            c["num_attention_heads"] = 0
            c["head_dim"] = head_dim
            if head_dim is None:
                del c["head_dim"]
        edit_json(os.path.join(d, "config.json"), no_heads)
        refused(label, d, o, "num_attention_heads is 0")

    # Index entries must be file names inside the checkpoint directory. Every
    # path below exists, so only the name check can refuse it.
    outside = os.path.join(w, "tiny-outside")
    for label, where in (("../", lambda n: os.path.join("..", "tiny-outside", n)),
                         ("subdirectory", lambda n: os.path.join("sub", n)),
                         ("absolute path", lambda n: os.path.join(os.path.abspath(outside), n))):
        make(d, "--shape", "tiny", "--shards", "2")
        if os.path.exists(outside):
            shutil.rmtree(outside)
        os.makedirs(outside)
        os.makedirs(os.path.join(d, "sub"))
        shard = "model-00002-of-00002.safetensors"
        shutil.copy(os.path.join(d, shard), outside)
        shutil.copy(os.path.join(d, shard), os.path.join(d, "sub"))

        def move(j):
            for k, v in j["weight_map"].items():
                if v == shard:
                    j["weight_map"][k] = where(shard)
        edit_json(os.path.join(d, "model.safetensors.index.json"), move)
        refused(f"index names a shard by {label}", d, o, "not a plain file name")
    shutil.rmtree(outside)

    # Tensor extents: both ends must lie inside the shard's data section.
    norm = "model.norm.weight"
    for label, fn, expect in (
            ("tensor start after its end", lambda h: h[norm].update(data_offsets=h[norm]["data_offsets"][::-1]),
             "after its end"),
            ("tensor start negative", lambda h: h[norm].update(data_offsets=[-2 * 96, 0]), "non-negative"),
            ("tensor end past the shard", lambda h: h[norm].update(
                data_offsets=[h[norm]["data_offsets"][0] + 2, h[norm]["data_offsets"][1] + 2]), "past the end"),
            ("tensor start and end past the shard", lambda h: h[norm].update(
                data_offsets=[1 << 62, (1 << 62) + 2 * 96]), "past the end"),
            ("tensor offsets not integers", lambda h: h[norm].update(data_offsets=[0.0, "192"]), "non-negative")):
        make(d, "--shape", "tiny")
        edit_st_header(os.path.join(d, "model.safetensors"), fn)
        refused(label, d, o, expect)
    make(d, "--shape", "tiny", "--shards", "2")
    shard = os.path.join(d, "model-00002-of-00002.safetensors")
    os.truncate(shard, os.path.getsize(shard) - 1)
    refused("shard cut short by one byte", d, o, "past the end")
    os.truncate(shard, 4)
    refused("shard cut inside its header", d, o, "header runs past the end")

    s4a, s4b = os.path.join(w, "s4-single"), os.path.join(w, "s4-sharded")
    make(s4a, "--shape", "s4")
    make(s4b, "--shape", "s4", "--shards", "3")
    oa, ob = os.path.join(w, "s4a.asmbin"), os.path.join(w, "s4b.asmbin")
    ra, rb = export(EXPORT, s4a, oa), export(EXPORT, s4b, ob)
    check("shape s4 (K = 160, 608): single == sharded", ra.returncode == 0 and rb.returncode == 0 and same(oa, ob),
          (ra.stderr + rb.stderr).decode()[-400:])
    if a.old:
        ro = export(a.old, s4a, os.path.join(w, "s4-old.asmbin"))
        check("shape s4: single == previous exporter", ro.returncode == 0 and same(oa, os.path.join(w, "s4-old.asmbin")))

    q4_files = q4_tests(a, w)

    if a.engine:
        for model in [outs["fp16"], outs["fp32"], oa] + [untied[k] for k in sorted(untied)]:
            args = ["-m", model, "-p", "Hello there", "-n", "12", "--print-tokens"]
            r1, r3 = run([a.engine] + args + ["-t", "1"]), run([a.engine] + args + ["-t", "3"])
            ok = r1.returncode == 0 and r3.returncode == 0 and r1.stdout and r1.stdout == r3.stdout
            check(f"engine on {os.path.basename(model)}: loads, same stdout at 1 and 3 threads", ok,
                  f"rc={r1.returncode}/{r3.returncode} {r1.stderr.decode()[-200:]}")

    if a.engines:
        x86, a64 = a.engines
        run_a64 = shlex.split(a.run) + [a64]
        for model in [outs["fp16"], outs["fp32"], oa] + [untied[k] for k in sorted(untied)] + \
                [q4_files[k] for k in sorted(q4_files)]:
            for t in ("1", "3"):
                args = ["-m", model, "-p", "Hello there", "-n", "12", "-t", t, "--print-tokens"]
                rx = run([x86] + args)
                ra_ = run(run_a64 + args)
                ok = rx.returncode == 0 and rx.stdout == ra_.stdout and ra_.returncode == 0
                check(f"engines on {os.path.basename(model)} -t {t}: same stdout", ok,
                      f"x86 rc={rx.returncode} a64 rc={ra_.returncode}")

    qwen35(a, w)

    print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
    return 1 if fails else 0


def qwen35(a, w):
    """Part 6: .asmbin v3."""
    single = os.path.join(w, "q35a-single")
    make(single, "--shape", "q35a")
    outs = {}
    for scale in ("fp16", "fp32"):
        new = os.path.join(w, f"q35a-{scale}.asmbin")
        r = export(EXPORT, single, new, scale)
        check(f"qwen35 single-file {scale}: exported", r.returncode == 0, r.stderr.decode()[-400:])
        outs[scale] = new
        if a.old35:
            old = os.path.join(w, f"q35a-up-{scale}.asmbin")
            r = export(a.old35, single, old, scale)
            check(f"qwen35 single-file {scale}: byte-identical to the upstream v3 exporter",
                  r.returncode == 0 and same(old, new), r.stderr.decode()[-400:])
    if not a.old35:
        print("SKIP qwen35: comparison with the upstream v3 exporter (no --old35)")
    if os.path.exists(outs["fp16"]):
        with open(outs["fp16"], "rb") as f:
            h = f.read(256)
        u = lambda o: struct.unpack_from("<I", h, o)[0]
        got = dict(version=u(4), dim=u(8), layers=u(16), rot=u(164), flags2=u(168), mask=struct.unpack_from("<Q", h, 136)[0],
                   lin=(u(144), u(148), u(152), u(156), u(160)), eos=(u(48), u(52)), ids=struct.unpack_from("<10I", h, 176))
        want = dict(version=3, dim=64, layers=4, rot=16, flags2=3, mask=0b0111, lin=(2, 2, 128, 128, 4), eos=(8002, 8000),
                    ids=(8000, 8001, 8002, 8024, 8025, 846, 5455, 198, 271, 8033))
        check("qwen35 header fields (dims, rotary dims, layer mask, DeltaNet shape, token ids, sampling limit)",
              got == want, f"{got} != {want}")
    for label, args in (("3 shards + index", ["--shards", "3"]), ("2 shards, no index", ["--shards", "2", "--no-index"]),
                        ("4 shards + tied lm_head.weight", ["--shards", "4", "--lm-head"]),
                        ("list-style merges", ["--merges", "list"])):
        d = os.path.join(w, "q35a-v")
        make(d, "--shape", "q35a", *args)
        for scale in ("fp16", "fp32"):
            o = os.path.join(w, f"q35v-{scale}.asmbin")
            r = export(EXPORT, d, o, scale)
            check(f"qwen35 {label} {scale}: identical to single-file", r.returncode == 0 and same(o, outs[scale]),
                  r.stderr.decode()[-400:])
    # untied lm_head (upstream #121): Q8_0 [vocab, dim] right after the embedding, its offset at 112
    d = os.path.join(w, "q35a-untied")
    make(d, "--shape", "q35a", "--untied")
    o = os.path.join(w, "q35-untied.asmbin")
    r = export(EXPORT, d, o)
    ok = r.returncode == 0
    if ok:
        h = open(o, "rb").read(256)
        flags, vocab, dim = struct.unpack_from("<I", h, 60)[0], struct.unpack_from("<I", h, 32)[0], struct.unpack_from("<I", h, 8)[0]
        off_embed, off_lm = struct.unpack_from("<Q", h, 72)[0], struct.unpack_from("<Q", h, 112)[0]
        rowb = dim + dim // 32 * (2 if flags & 4 else 4)
        end_embed = off_embed + vocab * rowb
        ok = not flags & 1 and off_lm == end_embed + (-end_embed % 64) and off_lm % 64 == 0
    check("qwen35 untied lm_head: exported, tied flag clear, head at 112 right after the embedding", ok,
          r.stderr.decode()[-300:])
    for label, args, text in (("DeltaNet head dim 64", ["--lin-dim", "64"], "Gated DeltaNet"),):
        d = os.path.join(w, "q35a-bad")
        make(d, "--shape", "q35a", *args)
        o = os.path.join(w, "q35-bad.asmbin")
        if os.path.exists(o):
            os.remove(o)
        r = export(EXPORT, d, o)
        msg = r.stderr.decode()
        check(f"qwen35 {label} refused (exit 2, message)", r.returncode == 2 and text in msg, msg[-300:])
    # Qwen3.5 takes Q4_0 slots (flags2 EXT_QUANT) and nothing else of the Q4 options
    for extra, text in ((["--quant", "q4_k"], "supports --quant q8_0 or q4_0"),
                        (["--embed-quant", "q4_0"], "supports --quant q8_0 or q4_0"),
                        (["--quant", "q4_0"], "multiples of 64")):
        o = os.path.join(w, "q35-q4.asmbin")
        if os.path.exists(o):
            os.remove(o)
        r = export(EXPORT, single, o, "fp16", *extra)
        msg = r.stderr.decode()
        check(f"qwen35 q35a {' '.join(extra)} refused (exit 2, message, no output)",
              r.returncode == 2 and text in msg and not os.path.exists(o), msg[-300:])
    c = os.path.join(w, "q35c-single")
    make(c, "--shape", "q35c")
    q40 = {}
    for label, extra, qtypes in (("q4_0", ["--quant", "q4_0"], 0x550),
                                 ("q4_0 --q8-keep qkv,down", ["--quant", "q4_0", "--q8-keep", "qkv,down"], 0x140)):
        o = os.path.join(w, f"q35c-{len(q40)}.asmbin")
        r = export(EXPORT, c, o, "fp16", *extra)
        ok = r.returncode == 0
        if ok:
            with open(o, "rb") as f:
                b = f.read()
            table = struct.unpack_from("<Q", b, 128)[0]
            ok = struct.unpack_from("<I", b, 168)[0] & 4 and all(
                struct.unpack_from("<I", b, table + 136 * l + 4)[0] == qtypes for l in range(4))
        check(f"qwen35 {label}: exported, flags2 EXT_QUANT, weight types 0x{qtypes:x}", ok, r.stderr.decode()[-400:])
        q40[label] = o
        if a.up35q4:
            u = os.path.join(w, "q35c-up.asmbin")
            r = export(a.up35q4, c, u, "fp16", *extra)
            check(f"qwen35 {label}: byte-identical to upstream's exporter", r.returncode == 0 and same(u, o),
                  r.stderr.decode()[-400:])
    if not a.up35q4:
        print("SKIP qwen35 Q4_0 slots: comparison with upstream's exporter (no --up35q4)")
    ba, bb = os.path.join(w, "q35b-single"), os.path.join(w, "q35b-sharded")
    make(ba, "--shape", "q35b")
    make(bb, "--shape", "q35b", "--shards", "3")
    oa, ob = os.path.join(w, "q35b-a.asmbin"), os.path.join(w, "q35b-b.asmbin")
    ra, rb = export(EXPORT, ba, oa), export(EXPORT, bb, ob)
    check("qwen35 shape q35b (8 layers, 3 DeltaNet heads): single == sharded",
          ra.returncode == 0 and rb.returncode == 0 and same(oa, ob), (ra.stderr + rb.stderr).decode()[-400:])
    if a.old35:
        oc = os.path.join(w, "q35b-up.asmbin")
        r = export(a.old35, ba, oc)
        check("qwen35 shape q35b: identical to the upstream v3 exporter", r.returncode == 0 and same(oa, oc))
    if a.engines35:
        x86, a64 = a.engines35
        run_a64 = shlex.split(a.run) + [a64]
        for model in (outs["fp16"], outs["fp32"], oa, *q40.values()):
            for t in ("1", "3"):
                args = ["-m", model, "-p", "Hello there", "-n", "12", "-t", t, "--print-tokens"]
                rx = run([x86] + args)
                ra_ = run(run_a64 + args)
                ok = rx.returncode == 0 and rx.stdout == ra_.stdout and ra_.returncode == 0
                check(f"qwen35 engines on {os.path.basename(model)} -t {t}: same stdout", ok,
                      f"x86 rc={rx.returncode} a64 rc={ra_.returncode} {rx.stderr[-200:]} {ra_.stderr[-200:]}")


if __name__ == "__main__":
    sys.exit(main())
