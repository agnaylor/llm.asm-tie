#!/usr/bin/env python3
"""
q35_ref.py -- Qwen3.5 engines against the numpy reference of the model
(scripts/qwen35/ref_asmbin.py), on the .asmbin v3 fixtures of
gen_synth_model.py --arch qwen35. Independent of the x86 <-> A64 byte
comparison: it checks the layer math itself (Gated DeltaNet, gated attention,
partial RoPE, layer order, sampling limit). python3 + numpy.

For every engine and model, a few short token prompts and one text prompt:
the engine's --dump-logits after the prompt against the reference's logits.

  * every prompt: cosine of the two logit vectors >= --min-cos (0.999; 0.99
    for the 24-layer q4 models) and the engine's first token (the argmax
    below the sampling limit) inside the vocabulary the header allows;
  * per model (not q4): at least one prompt agrees to --tight (1e-5 of the
    logit range).

Why two levels: the engines quantize every matmul input to int8 with
round-to-nearest. A difference of 1e-7 between two correct implementations
(float summation order) now and then moves one value across a rounding
boundary; that one-step change spreads to about 1e-3 of the logit range, and
further in deep models. Without such a flip the agreement is about 1e-7.
The reference shows the same behaviour against itself when its matmul inputs
are perturbed by 1e-7. So a tight match proves the math on that prompt, and
the loose bound holds on all.

Usage: q35_ref.py --models DIR --engine NAME=CMD [--engine ...]
       (CMD = binary, optionally behind a runner: "qemu-aarch64 -cpu max build/a64/exact/asm-llm")
"""
import argparse
import os
import shlex
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "qwen35"))
import ref_asmbin  # noqa: E402

MODELS = ["synth-q1-v3.asmbin", "synth-q1-v3-fp32.asmbin", "synth-q2-v3.asmbin", "synth-q2-v3-fp32.asmbin",
          "synth-q3-v3.asmbin", "synth-q3-v3-fp32.asmbin", "synth-q4-v3.asmbin",
          "synth-q5-v3.asmbin", "synth-q5-v3-fp32.asmbin", "synth-q6-v3.asmbin", "synth-q6-v3-fp32.asmbin",
          "synth-q6-v3-q40.asmbin", "synth-q4-v3-q40.asmbin"]
TOKEN_PROMPTS = ["17", "42,7", "900,33,5", "17,42,7,900,33"]
TEXT_PROMPT = "The capital of France is"


def engine_run(cmd, model_path, extra, n=1):
    with tempfile.TemporaryDirectory() as td:
        dump = os.path.join(td, "l.bin")
        argv = shlex.split(cmd) + ["-m", model_path, "-n", str(n), "-t", "2", "--print-tokens",
                                   "--dump-logits", dump] + extra
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=900)
        err = r.stderr.decode("utf-8", "replace")
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(argv)}: exit {r.returncode}: {err[-300:]}")
        logits = np.fromfile(dump, dtype="<f4")
    line = lambda key: next(l for l in err.splitlines() if l.startswith(key))[len(key):]
    prompt = [int(x) for x in line("PROMPT_TOKENS:").split(",")]
    g = line("GEN_TOKENS:")
    return prompt, logits, [int(x) for x in g.split(",")] if g else []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--models", required=True, help="directory with the synth-q*-v3 fixtures")
    ap.add_argument("--engine", action="append", required=True, metavar="NAME=CMD")
    ap.add_argument("--tight", type=float, default=1e-5)
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--min-cos-deep", type=float, default=0.99)
    ap.add_argument("--only", default="", help="comma list of model files (any v3 files in --models)")
    a = ap.parse_args()
    models = a.only.split(",") if a.only else MODELS
    fails = 0
    for m in models:
        path = os.path.join(a.models, m)
        ref = ref_asmbin.Model(path)
        deep = ref.L > 12
        cache = {}
        for eng in a.engine:
            name, cmd = eng.split("=", 1)
            rels, bad = [], []
            for extra in [["--tokens", t] for t in TOKEN_PROMPTS] + [["-p", TEXT_PROMPT]]:
                try:
                    prompt, logits, gen = engine_run(cmd, path, extra)
                except (RuntimeError, StopIteration, subprocess.TimeoutExpired) as e:
                    bad.append(f"{extra[1]!r}: {e}")
                    continue
                key = tuple(prompt)
                if key not in cache:
                    cache[key] = ref.run(prompt, 0)[0]
                want = cache[key]
                if logits.shape != want.shape:
                    bad.append(f"{extra[1]!r}: {logits.size} logits, vocabulary {want.size}")
                    continue
                rel = float(np.abs(logits - want).max() / (want.max() - want.min()))
                cos = float(np.dot(logits.astype(np.float64), want.astype(np.float64))
                            / (np.linalg.norm(logits.astype(np.float64)) * np.linalg.norm(want.astype(np.float64))))
                rels.append(rel)
                if not cos >= (a.min_cos_deep if deep else a.min_cos):
                    bad.append(f"{extra[1]!r}: cosine {cos:.6f}")
                eos = gen == [] and int(np.argmax(logits[:ref.limit])) in ref.eos
                if not eos and (len(gen) != 1 or gen[0] != int(np.argmax(logits[:ref.limit]))):
                    bad.append(f"{extra[1]!r}: first token {gen} is not the argmax below the sampling limit "
                               f"({int(np.argmax(logits[:ref.limit]))})")
            if not deep and (not rels or min(rels) > a.tight):
                bad.append(f"no prompt within {a.tight:g} of the reference (best {min(rels) if rels else 'none'})")
            tight = sum(r <= a.tight for r in rels)
            print(f"{'FAIL' if bad else 'PASS'} {name:10s} {m:26s} {len(rels)} prompts, {tight} within {a.tight:g}, "
                  f"worst {max(rels) if rels else float('nan'):.1e} of the logit range")
            for b in bad:
                print("     " + b)
            fails += bool(bad)
    print("q35_ref: " + ("ALL PASS" if not fails else f"{fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
