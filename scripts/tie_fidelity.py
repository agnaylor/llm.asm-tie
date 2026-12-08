#!/usr/bin/env python3
"""tie_fidelity.py -- how close the TIE build of a model is to the Hugging Face
model it was made from: next-token distributions on a set of texts.

  scripts/tie_fidelity.py --hf DIR --gguf FILE [--texts FILE ...] [--tokens N]
                          [--quant q4_k_m] [--json OUT] [--engine PATH] [--platform linux/arm64]

DIR is the merged Hugging Face checkpoint (config.json, tokenizer files,
safetensors), FILE the GGUF made from it (or the file from scripts/tie
build). Each text is tokenized by the Hugging Face tokenizer, cut to N tokens
(default 256), and the same token ids go to both models: the engine in exact
mode with --tokens and --dump-all-logits (run in a container, as scripts/tie
does), the Hugging Face model in float32 on the CPU. Per text and overall:

  top-1   how often the two models' most likely next token is the same
  KL      mean KL divergence of TIE's distribution from Hugging Face's (nats)
  ppl     perplexity of the text under each

and whether the engine's own tokenizer gives the Hugging Face ids for the
text (it should, apart from special tokens written as text: docs/MODELS.md,
Tokenizer). The build passes when top-1 and KL are within the bound of its
quant (THRESHOLDS below, docs/build-your-own.md); exit status 1 otherwise.
Default texts: scripts/eval_texts/*.txt and one chat turn rendered with the
model's own template.

Needs torch, transformers, numpy, and docker for the engine.
"""
import argparse
import glob
import importlib.machinery
import importlib.util
import json
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_loader("tie", importlib.machinery.SourceFileLoader("tie", os.path.join(HERE, "tie")))
tie = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tie)

# Bounds per quant, against the float32 Hugging Face model. Starting points:
# Qwen3-1.7B measured KL 0.0099 / top-1 96.7% as Q8_0 and KL 0.233 / 85.8%
# as Q4_K (docs/MODELS.md, Quality), with room for other models and texts.
# Larger models lose less to quantization; a build far inside the bound is
# normal.
THRESHOLDS = {
    "q8_0": (0.03, 0.93), "f16": (0.03, 0.93), "bf16": (0.03, 0.93), "f32": (0.03, 0.93),
    "q6_k": (0.06, 0.91), "q5_k_m": (0.08, 0.90), "q5_k_s": (0.08, 0.90),
    "q4_k_m": (0.30, 0.80), "q4_k_s": (0.35, 0.78), "q4_k": (0.30, 0.80),
    "q3_k_m": (0.60, 0.70), "q3_k_s": (0.70, 0.68), "q3_k_l": (0.55, 0.72), "q2_k": (1.20, 0.60),
}


def log_softmax(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def compare(hf, te):
    v = min(hf.shape[-1], te.shape[-1])
    lp, lq = log_softmax(hf[:, :v].astype(np.float64)), log_softmax(te[:, :v].astype(np.float64))
    kl = (np.exp(lp) * (lp - lq)).sum(-1)
    top = (hf[:, :v].argmax(-1) == te[:, :v].argmax(-1))
    return kl, top, lp, lq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--texts", nargs="*")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--quant")
    ap.add_argument("--json")
    ap.add_argument("--engine", help="engine binary (default: built from the Dockerfile for --platform)")
    ap.add_argument("--platform", help="linux/arm64 or linux/amd64 (default: the docker host's)")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hf)
    texts = []
    for f in a.texts or sorted(glob.glob(os.path.join(HERE, "eval_texts", "*.txt"))):
        texts.append((os.path.basename(f), open(f).read()))
    if not a.texts and getattr(tok, "chat_template", None):
        chat = tok.apply_chat_template([{"role": "user", "content": "Explain in two sentences why the sky is blue."}],
                                       tokenize=False, add_generation_prompt=True)
        texts.append(("chat-turn", chat + "The sky looks blue because"))

    report, _ = tie.check(a.gguf)
    quant = a.quant or report["quant"]
    kl_max, top_min = THRESHOLDS.get(quant, THRESHOLDS["q8_0"])
    arch = (a.platform or "linux/" + tie.native_arch()).split("/")[1]
    work = tempfile.mkdtemp(prefix="tie-fidelity.")
    os.chmod(work, 0o777)
    engine = a.engine or tie.engine_binary(arch, tie.ARCH_BUILD[report["architecture"]], work)

    print("loading %s (float32)" % a.hf, flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.hf, torch_dtype=torch.float32)
    model.eval()
    results, all_kl, all_top = [], [], []
    for name, text in texts:
        ids = tok(text, add_special_tokens=False)["input_ids"][: a.tokens]
        with torch.no_grad():
            hf = model(torch.tensor([ids])).logits[0].float().numpy()
        rc, so, se = tie.run_engine(arch, engine, a.gguf, ["--raw", "--tokens", ",".join(map(str, ids)), "-n", "1",
                                                           "-c", str(max(256, len(ids) + 8)), "--exact",
                                                           "--dump-all-logits", "/o/all.logits"], work)
        if rc:
            sys.exit("engine failed on %s: %s" % (name, se[-600:]))
        te = np.fromfile(os.path.join(work, "all.logits"), dtype=np.float32)
        te = te.reshape(-1, te.size // len(ids))[: len(ids)]
        kl, top, lp, lq = compare(hf, te)
        nxt = np.array(ids[1:])
        ppl_hf = float(np.exp(-lp[np.arange(len(nxt)), nxt].mean())) if len(nxt) else float("nan")
        ppl_te = float(np.exp(-lq[np.arange(len(nxt)), nxt].mean())) if len(nxt) else float("nan")
        # does the engine's own tokenizer give the same ids?
        rc, _, se2 = tie.run_engine(arch, engine, a.gguf, ["--raw", "-p", tok.decode(ids), "-n", "1", "--exact",
                                                            "--print-tokens"], work)
        m = re.search(r"PROMPT_TOKENS:([0-9,]*)", se2)        # --print-tokens writes to stderr
        eng_ids = [int(x) for x in m.group(1).split(",") if x] if m else None
        r = {"text": name, "tokens": len(ids), "top1": float(top.mean()), "kl_mean": float(kl.mean()),
             "kl_max": float(kl.max()), "ppl_hf": ppl_hf, "ppl_tie": ppl_te, "same_token_ids": eng_ids == ids}
        results.append(r)
        all_kl.append(kl)
        all_top.append(top)
        print("%-14s %4d tokens  top-1 %.4f  KL %.5f (max %.4f)  ppl HF %.3f TIE %.3f  tokenizer %s"
              % (name, len(ids), r["top1"], r["kl_mean"], r["kl_max"], ppl_hf, ppl_te,
                 "same ids" if r["same_token_ids"] else
                 "other ids" + (" (special tokens written as text are not split)" if name == "chat-turn" else "")),
              flush=True)
    kl = float(np.concatenate(all_kl).mean())
    top = float(np.concatenate(all_top).mean())
    passed = kl <= kl_max and top >= top_min
    print("overall: top-1 %.4f (bound >= %.2f), KL %.5f (bound <= %.2f), quant %s: %s"
          % (top, top_min, kl, kl_max, quant, "PASS" if passed else "FAIL"))
    if a.json:
        json.dump({"gguf": os.path.basename(a.gguf), "gguf_sha256": tie.sha256_of(a.gguf), "hf": a.hf,
                   "quant": quant, "platform": "linux/" + arch, "engine_sha256": tie.sha256_of(engine),
                   "bound": {"kl_mean_max": kl_max, "top1_min": top_min}, "top1": top, "kl_mean": kl,
                   "pass": passed, "texts": results}, open(a.json, "w"), indent=1)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
