#!/usr/bin/env python3
"""arch_ref.py -- numpy reference for the llama and qwen2 GGUF families.

  arch_ref.py --gguf MODEL.gguf -p TEXT [--raw] [--tokens 1,2,3] [--act-quant]
              [--engine-logits FILE --engine-tokens 1,2,3] [--out logits.f32]

Written apart from the engine, from the Hugging Face definitions of the two
architectures, so that it checks the engine's reading of the GGUF file too:

- Tokenizer: the file's vocabulary and merges, special tokens split off
  first (CONTROL and USER_DEFINED token texts), then the pre-tokenizer
  expression of tokenizer.ggml.pre (llama-bpe: Llama 3's, with numbers in
  runs of up to three; qwen2 and deepseek-r1-qwen: Qwen2's), matched by hand
  with Python's Unicode classes, then BPE by merge rank. llama-bpe has
  ignore_merges (a piece that is a token is that token), as the reference
  tokenizer and llama.cpp have it.
- Chat prompt: the file's own tokenizer.chat_template rendered with jinja2
  (one user message, add_generation_prompt), then tokenized as above.
- Forward pass in float64 from the dequantized Q8_0 / F32 tensors, per
  layer over all positions. Llama: llama.cpp writes attn_q / attn_k rows in
  the order of its pairwise RoPE; this script puts them back in the Hugging
  Face order and applies rotate_half RoPE with the llama3 frequency rule
  computed from its parameters (factor 32, 1, 4, 8192 for Llama 3.1 / 3.2),
  not from rope_freqs.weight, and checks that the two agree. Qwen2: q / k /
  v biases, NeoX RoPE. Untied output.weight when the file has one.
  --act-quant rounds every matmul input to Q8_0 blocks of 32 (what the
  engine's int8 kernels do) before the product.

Prints the prompt ids, the top tokens of the last position and, given the
engine's --dump-logits file, the largest logit difference (absolute and
relative to the spread of the logits), the KL divergence and whether the
top tokens agree. Exit status 1 when the top token differs or the KL
divergence is above --max-kl.
"""
import argparse
import math
import os
import sys
import unicodedata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_to_asmbin as ga  # noqa: E402  (the GGUF reader only)


# ---------------------------------------------------------------- tokenizer
def byte_alphabet():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def cls(ch):
    if ch.isalpha():
        return "L"
    if unicodedata.category(ch)[0] == "N":
        return "N"
    return "O"


def pretok(text, num3):
    """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3 or 1}|
    ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "'" and i + 1 < n:
            for suf in ("s", "t", "re", "ve", "m", "ll", "d"):
                if text[i + 1:i + 1 + len(suf)].lower() == suf:
                    out.append(text[i:i + 1 + len(suf)])
                    i += 1 + len(suf)
                    break
            else:
                suf = None
            if suf is not None:
                continue
        j = i
        if cls(c) != "L" and cls(c) != "N" and c not in "\r\n" and i + 1 < n and cls(text[i + 1]) == "L":
            j = i + 1
        if cls(text[j]) == "L":
            k = j
            while k < n and cls(text[k]) == "L":
                k += 1
            out.append(text[i:k])
            i = k
            continue
        if cls(c) == "N":
            k = i + 1
            if num3:
                while k < n and k < i + 3 and cls(text[k]) == "N":
                    k += 1
            out.append(text[i:k])
            i = k
            continue
        k = i + 1 if c == " " else i
        m = k
        while m < n and not text[m].isspace() and cls(text[m]) == "O":
            m += 1
        if m > k:
            while m < n and text[m] in "\r\n":
                m += 1
            out.append(text[i:m])
            i = m
            continue
        # whitespace
        k = i
        while k < n and text[k].isspace():
            k += 1
        run = text[i:k]
        last_nl = max(run.rfind("\r"), run.rfind("\n"))
        if last_nl >= 0:
            out.append(text[i:i + last_nl + 1])
            i += last_nl + 1
        elif k == n:
            out.append(run)
            i = k
        elif len(run) >= 2:
            out.append(text[i:k - 1])
            i = k - 1
        else:
            out.append(run)
            i = k
    return out


class Tokenizer:
    def __init__(self, g):
        kv = g.kv
        self.tokens = [t.decode("utf-8", "replace") for t in kv["tokenizer.ggml.tokens"]]
        self.types = kv["tokenizer.ggml.token_type"]
        self.id = {}
        for i, t in enumerate(self.tokens):
            self.id.setdefault(t, i)
        self.rank = {}
        for r, m in enumerate(kv["tokenizer.ggml.merges"]):
            a, b = m.decode().split(" ")
            self.rank.setdefault((a, b), r)
        pre = kv.get("tokenizer.ggml.pre", b"").decode()
        if pre not in ("llama-bpe", "qwen2", "deepseek-r1-qwen"):
            raise SystemExit("arch_ref.py: pre-tokenizer %r not implemented" % pre)
        self.num3 = pre == "llama-bpe"
        self.ignore_merges = pre == "llama-bpe"
        self.special = sorted((t for t, ty in zip(self.tokens, self.types) if ty in (3, 4) and t),
                              key=len, reverse=True)
        self.alpha = byte_alphabet()
        self.rev = {v: k for k, v in self.alpha.items()}

    def bpe(self, piece):
        w = "".join(self.alpha[b] for b in piece.encode("utf-8"))
        if self.ignore_merges and w in self.id:
            return [self.id[w]]
        parts = list(w)
        while len(parts) > 1:
            best = None
            for k in range(len(parts) - 1):
                r = self.rank.get((parts[k], parts[k + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, k)
            if best is None:
                break
            k = best[1]
            parts[k:k + 2] = [parts[k] + parts[k + 1]]
        return [self.id[p] for p in parts]

    def encode_text(self, text):
        ids = []
        for p in pretok(text, self.num3):
            ids += self.bpe(p)
        return ids

    def encode(self, text, specials=True):
        ids, i, start = [], 0, 0
        while specials and i < len(text):
            for s in self.special:
                if text.startswith(s, i):
                    ids += self.encode_text(text[start:i]) + [self.id[s]]
                    i += len(s)
                    start = i
                    break
            else:
                i += 1
        return ids + self.encode_text(text[start:])

    def decode(self, ids):
        out = bytearray()
        for t in ids:
            s = self.tokens[t]
            if self.types[t] == 1:
                out += bytes(self.rev[c] for c in s)
            else:
                out += s.encode()
        return out.decode("utf-8", "replace")


def chat_prompt(g, prompt):
    import jinja2
    kv = g.kv
    toks = kv["tokenizer.ggml.tokens"]
    bos = toks[kv["tokenizer.ggml.bos_token_id"]].decode() if "tokenizer.ggml.bos_token_id" in kv else ""
    eos = toks[kv["tokenizer.ggml.eos_token_id"]].decode() if "tokenizer.ggml.eos_token_id" in kv else ""

    def raise_exception(msg):
        raise RuntimeError(msg)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    t = env.from_string(kv["tokenizer.chat_template"].decode())
    return t.render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True,
                    bos_token=bos, eos_token=eos)


# ---------------------------------------------------------------- weights
class Weights:
    def __init__(self, g):
        self.g = g

    def get(self, name):
        dims, t, off = self.g.tensors[name]
        n = int(np.prod(dims))
        if t == 0:
            return np.frombuffer(self.g.raw(name, n * 4).tobytes(), np.float32).reshape(dims[::-1]).astype(np.float64)
        if t == 8:
            blk = self.g.raw(name, n // 32 * 34).reshape(-1, 34)
            d = blk[:, :2].copy().view("<f2").astype(np.float64)
            q = blk[:, 2:].view(np.int8).astype(np.float64)
            return (q * d).reshape(dims[::-1])
        raise SystemExit("arch_ref.py: tensor %s has type %d (Q8_0 and F32 only)" % (name, t))

    def rows(self, name, ids):
        dims, t, off = self.g.tensors[name]
        K = dims[0]
        assert t == 8
        nb = K // 32
        out = np.empty((len(ids), K))
        for j, r in enumerate(ids):
            o = self.g.data + off + r * nb * 34
            blk = np.asarray(self.g.m[o:o + nb * 34]).reshape(nb, 34)
            out[j] = (blk[:, 2:].view(np.int8).astype(np.float64) * blk[:, :2].copy().view("<f2").astype(np.float64)).ravel()
        return out


def act_quant(x):
    """Rows of x rounded to Q8_0 blocks: scale = max|x| / 127 (as fp16), q = round(x / scale)."""
    s = x.shape
    b = x.reshape(-1, 32)
    m = np.abs(b).max(axis=1, keepdims=True)
    d = (m / 127.0).astype(np.float16).astype(np.float64)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0)
    q = np.clip(np.rint(b * inv), -127, 127)
    return (q * d).reshape(s)


def llama3_inv_freq(base, d, factor=32.0, low=1.0, high=4.0, old=8192.0):
    inv = base ** (-np.arange(0, d, 2, dtype=np.float64) / d)
    lw, hw = old / low, old / high
    out = []
    for f in inv:
        wl = 2 * math.pi / f
        if wl < hw:
            out.append(f)
        elif wl > lw:
            out.append(f / factor)
        else:
            sm = (old / wl - low) / (high - low)
            out.append((1 - sm) * f / factor + sm * f)
    return np.array(out)


def unpermute(w, n_head):
    """llama.cpp's q / k row order (pairs) back to the Hugging Face one (halves)."""
    r, k = w.shape
    hd = r // n_head
    return w.reshape(n_head, hd // 2, 2, k).swapaxes(1, 2).reshape(r, k)


def forward(g, ids, aq=False, verbose=True):
    kv = g.kv
    arch = kv["general.architecture"].decode()
    p = arch + "."
    dim = kv[p + "embedding_length"]
    nh = kv[p + "attention.head_count"]
    nkv = kv[p + "attention.head_count_kv"]
    hd = kv.get(p + "attention.key_length", dim // nh)
    L = kv[p + "block_count"]
    eps = kv[p + "attention.layer_norm_rms_epsilon"]
    base = kv[p + "rope.freq_base"]
    W = Weights(g)
    T = len(ids)
    if arch == "llama":
        if "rope_freqs.weight" in g.tensors:
            inv = llama3_inv_freq(base, hd)
            ff = W.get("rope_freqs.weight")
            inv_file = base ** (-np.arange(0, hd, 2, dtype=np.float64) / hd) / ff
            rel = np.abs(inv - inv_file).max() / inv.max()
            if verbose:
                print("rope: llama3 rule against rope_freqs.weight: max relative difference %.2e" % rel)
            assert rel < 1e-5, "rope_freqs.weight is not the llama3 rule with factor 32, 1, 4, 8192"
        else:
            inv = base ** (-np.arange(0, hd, 2, dtype=np.float64) / hd)
    else:
        inv = base ** (-np.arange(0, hd, 2, dtype=np.float64) / hd)
    ang = np.arange(T)[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, axis=1)
    sin = np.concatenate([np.sin(ang)] * 2, axis=1)

    def rope(x):                                     # [T, heads, hd], rotate_half
        h = hd // 2
        rot = np.concatenate([-x[..., h:], x[..., :h]], axis=-1)
        return x * cos[:, None, :] + rot * sin[:, None, :]

    def mm(w, x):
        return (act_quant(x) if aq else x) @ w.T

    def norm(x, w):
        return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w

    x = W.rows("token_embd.weight", ids)
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(L):
        b = "blk.%d." % l
        h = norm(x, W.get(b + "attn_norm.weight"))
        wq, wk = W.get(b + "attn_q.weight"), W.get(b + "attn_k.weight")
        if arch == "llama":
            wq, wk = unpermute(wq, nh), unpermute(wk, nkv)
        q, k, v = mm(wq, h), mm(wk, h), mm(W.get(b + "attn_v.weight"), h)
        if b + "attn_q.bias" in g.tensors:
            bq, bk = W.get(b + "attn_q.bias"), W.get(b + "attn_k.bias")
            q, k, v = q + bq, k + bk, v + W.get(b + "attn_v.bias")
        q = rope(q.reshape(T, nh, hd))
        k = rope(k.reshape(T, nkv, hd))
        v = v.reshape(T, nkv, hd)
        rep = nh // nkv
        k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
        att = np.einsum("thd,shd->hts", q, k) / math.sqrt(hd) + mask
        att = np.exp(att - att.max(axis=-1, keepdims=True))
        att /= att.sum(axis=-1, keepdims=True)
        o = np.einsum("hts,shd->thd", att, v).reshape(T, nh * hd)
        x = x + mm(W.get(b + "attn_output.weight"), o)
        h = norm(x, W.get(b + "ffn_norm.weight"))
        gt, up = mm(W.get(b + "ffn_gate.weight"), h), mm(W.get(b + "ffn_up.weight"), h)
        x = x + mm(W.get(b + "ffn_down.weight"), gt / (1 + np.exp(-gt)) * up)
    x = norm(x[-1:], W.get("output_norm.weight"))
    head = "output.weight" if "output.weight" in g.tensors else "token_embd.weight"
    dims = g.tensors[head][0]
    logits = np.empty(dims[1])
    xa = act_quant(x) if aq else x
    step = 16384
    for r in range(0, dims[1], step):
        logits[r:r + step] = (W.rows(head, range(r, min(r + step, dims[1]))) @ xa[0])
    return logits


def logsm(z):
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("-p", dest="prompt")
    ap.add_argument("--raw", action="store_true", help="no chat template")
    ap.add_argument("--tokens", help="token ids instead of a prompt")
    ap.add_argument("--act-quant", action="store_true")
    ap.add_argument("--engine-logits")
    ap.add_argument("--engine-tokens", help="the engine's PROMPT_TOKENS, to compare")
    ap.add_argument("--max-kl", type=float, default=1e-3)
    ap.add_argument("--no-forward", action="store_true", help="tokenize only")
    ap.add_argument("--out")
    a = ap.parse_args()
    g = ga.GGUF(a.gguf)
    tok = Tokenizer(g)
    status = 0
    if a.tokens:
        ids = [int(t) for t in a.tokens.split(",")]
    else:
        text = a.prompt if a.raw else chat_prompt(g, a.prompt)
        ids = tok.encode(text, specials=not a.raw)
        print("prompt text: %r" % text)
    print("prompt ids (%d): %s" % (len(ids), ",".join(map(str, ids))))
    if a.engine_tokens:
        eng = [int(t) for t in a.engine_tokens.split(",")]
        same = eng == ids
        print("engine prompt ids: %s" % ("same" if same else "DIFFERENT: " + ",".join(map(str, eng))))
        if not same:
            status = 1
            ids = eng
    if a.no_forward:
        return status
    logits = forward(g, ids, a.act_quant)
    if a.out:
        logits.astype(np.float32).tofile(a.out)
    top = np.argsort(-logits)[:5]
    print("reference top 5: " + ", ".join("%d %r %.3f" % (t, tok.decode([t]), logits[t]) for t in top))
    if a.engine_logits:
        e = np.fromfile(a.engine_logits, np.float32).astype(np.float64)[:len(logits)]
        d = np.abs(e - logits)
        spread = logits.max() - logits.min()
        lp, le = logsm(logits), logsm(e)
        kl = float((np.exp(lp) * (lp - le)).sum())
        etop = np.argsort(-e)[:5]
        print("engine    top 5: " + ", ".join("%d %r %.3f" % (t, tok.decode([t]), e[t]) for t in etop))
        print("max |diff| %.4g (%.2e of the spread %.3g), mean |diff| %.3g, KL(ref || engine) %.3g"
              % (d.max(), d.max() / spread, spread, d.mean(), kl))
        agree = etop[0] == top[0]
        print("top token: %s; top-5 sets %s" % ("same" if agree else "DIFFERENT",
                                                 "same" if set(etop) == set(top) else "differ"))
        if not agree or kl > a.max_kl:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
