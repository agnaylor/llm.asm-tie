#!/usr/bin/env python3
"""arch_ref.py -- numpy reference for the llama, qwen2, qwen3, granite and phi3
GGUF families (Llama 3.x, Mistral v0.3, SmolLM2, Qwen2 / Qwen2.5, Qwen3,
Granite 3.x, Phi-4-mini).

  arch_ref.py --gguf MODEL.gguf -p TEXT [--raw] [--tokens 1,2,3] [--act-quant]
              [--think] [--today] [--engine-logits FILE --engine-tokens 1,2,3] [--out logits.f32]

Written apart from the engine, from the Hugging Face definitions of the
architectures (LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM,
GraniteForCausalLM, Phi3ForCausalLM), so that it checks the engine's reading of
the GGUF file too:

- Tokenizer: the file's vocabulary and merges, special tokens split off
  first (CONTROL and USER_DEFINED token texts), then the pre-tokenizer
  expression of tokenizer.ggml.pre (llama-bpe: Llama 3's, with numbers in
  runs of up to three; qwen2 and deepseek-r1-qwen: Qwen2's; smollm and
  refact, SmolLM2's and Granite's StarCoder tokenizer: every digit alone,
  then GPT-2's expression on the text between digits; gpt-4o: o200k's,
  with words cut where lower case turns upper), matched by hand
  with Python's Unicode classes, then BPE by merge rank. llama-bpe has
  ignore_merges (a piece that is a token is that token), as the reference
  tokenizer and llama.cpp have it. A SentencePiece vocabulary
  (tokenizer.ggml.model llama: Mistral v0.3) is tokenized as llama.cpp's
  SPM tokenizer does (SPMTokenizer), with BOS in front of a raw prompt.
- Chat prompt: the file's own tokenizer.chat_template rendered with jinja2
  (one user message, add_generation_prompt), then tokenized as above. The
  environment is the one Hugging Face renders chat templates in: sandboxed,
  trim_blocks and lstrip_blocks, loop controls, the tojson filter and the
  raise_exception global; the items filter where the installed jinja2 lacks
  it (before 3.1, e.g. Amazon Linux 2023's). strftime_now (today's date)
  only with --today: the engine writes the template's own default date, what
  a renderer without strftime_now gets. A Qwen3 file renders with
  enable_thinking false, the engine's chat without --think (--think: true).
- Forward pass in float64 from the dequantized Q8_0 / F32 tensors, per
  layer over all positions. Llama: llama.cpp writes attn_q / attn_k rows in
  the order of its pairwise RoPE; this script puts them back in the Hugging
  Face order and applies rotate_half RoPE with the llama3 frequency rule
  computed from its parameters (factor 32, 1, 4, 8192 for Llama 3.1 / 3.2),
  not from rope_freqs.weight, and checks that the two agree. Qwen2: q / k /
  v biases, NeoX RoPE. Qwen3: per-head RMSNorm of q and k (attn_q_norm,
  attn_k_norm) before NeoX RoPE, no biases. Granite: llama with the input embedding times
  embedding_scale, each attention and MLP output times residual_scale before
  it is added, attention scores times attention.scale (not 1 / sqrt(head
  dim)), logits divided by logit_scale. Untied output.weight when the file
  has one, else the embedding. Phi3 (Phi-4-mini): attn_qkv split into q, k,
  v and ffn_up into gate, up; rotate_half RoPE on the first
  rope.dimension_count dims of a head with LongRoPE's short factors (the
  engine's context is at most original_context_length) and cos / sin times
  the attention factor computed from the context lengths, checked against
  the file's rope.scaling.attn_factor.
  --act-quant rounds every matmul input to Q8_0 blocks of 32 (what the
  engine's int8 kernels do) before the product.

Prints the prompt ids, the top tokens of the last position and, given the
engine's --dump-logits file, the largest logit difference (absolute and
relative to the spread of the logits), the KL divergence and whether the
top tokens agree. Exit status 1 when the top token differs or the KL
divergence is above --max-kl.
"""
import argparse
import heapq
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


GPT2_CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")


def pretok_gpt2(text, digits=True):
    """\\p{N} | the rest, then on each rest
    's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+
    (Digits(individual_digits=True), then ByteLevel's expression: the end of a
    rest is the end of the text for its lookahead)"""
    out, rest = [], []

    def gpt2(seg):
        i, n = 0, len(seg)
        while i < n:
            c = seg[i]
            if c == "'":
                suf = next((x for x in GPT2_CONTRACTIONS if seg.startswith(x, i + 1)), None)
                if suf:
                    out.append(seg[i:i + 1 + len(suf)])
                    i += 1 + len(suf)
                    continue
            j = i + 1 if c == " " and i + 1 < n else i
            if seg[j].isalpha() or (not seg[j].isspace() and cls(seg[j]) in ("O", "N")):
                kind = cls(seg[j])
                k = j
                while k < n and cls(seg[k]) == kind and not seg[k].isspace():
                    k += 1
                out.append(seg[i:k])
                i = k
                continue
            k = i
            while k < n and seg[k].isspace():
                k += 1
            if k - i > 1 and k < n:
                k -= 1
            out.append(seg[i:k])
            i = k
    if not digits:                                   # granite-docling: GPT-2's expression alone
        gpt2(text)
        return out
    for c in text:
        if cls(c) == "N":
            gpt2("".join(rest))
            rest = []
            out.append(c)
        else:
            rest.append(c)
    gpt2("".join(rest))
    return out


# \s of the reference tokenizer (Unicode White_Space)
WS = set("\t\n\v\f\r \x85\xa0\u1680\u2028\u2029\u202f\u205f\u3000") | {chr(c) for c in range(0x2000, 0x200B)}


def pretok_gpt4o(text, contractions=True, nmax=3):
    """o200k's expression, as a backtracking matcher takes it (contractions False, nmax 1: tekken /
    pixtral, Mistral's and Nemotron 3's: no C, \\p{N} one digit at a time):
    [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+C?
    |[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*C?
    |\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    with C = (?i:'s|'t|'re|'ve|'m|'ll|'d), case-insensitive by case folding."""
    n = len(text)
    cat = [unicodedata.category(c) for c in text]

    def letter(k):
        return cat[k][0] == "L"

    def num(k):
        return cat[k][0] == "N"

    def up(k):                                       # [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
        return cat[k] in ("Lu", "Lt", "Lm", "Lo") or cat[k][0] == "M"

    def low(k):                                      # [\p{Ll}\p{Lm}\p{Lo}\p{M}]
        return cat[k] in ("Ll", "Lm", "Lo") or cat[k][0] == "M"

    def contraction(k):
        if contractions and k < n and text[k] == "'":
            for suf in ("s", "t", "re", "ve", "m", "ll", "d"):
                w = text[k + 1:k + 1 + len(suf)]
                if len(w) == len(suf) and all(a.casefold() == b for a, b in zip(w, suf)):
                    return k + 1 + len(suf)
        return k

    def word(i, first):
        starts = [i]
        if text[i] not in "\r\n" and not letter(i) and not num(i):
            starts = [i + 1, i]                      # the optional character, taken first
        for j in starts:
            k = j
            while k < n and up(k):
                k += 1
            for u in range(k, j - 1 if first else j, -1):   # give back the upper part
                m = u
                while m < n and low(m):
                    m += 1
                if first and m == u:
                    continue
                return contraction(m)
        return None

    out, i = [], 0
    while i < n:
        e = word(i, True) or word(i, False)
        if e is None and num(i):
            e = i + 1
            while e < n and e < i + nmax and num(e):
                e += 1
        if e is None:
            j = i + 1 if text[i] == " " else i
            for s in ([j, i] if j != i else [i]):
                m = s
                while m < n and text[m] not in WS and not letter(m) and not num(m):
                    m += 1
                if m > s:
                    while m < n and text[m] in "\r\n/":
                        m += 1
                    e = m
                    break
        if e is None:
            k = i
            while k < n and text[k] in WS:
                k += 1
            for u in range(k, i - 1, -1):            # \s*[\r\n]+
                m = u
                while m < n and text[m] in "\r\n":
                    m += 1
                if m > u:
                    e = m
                    break
            if e is None:
                for u in range(k, i, -1):            # \s+(?!\S)
                    if u == n or text[u] in WS:
                        e = u
                        break
            if e is None:
                e = i + 1                            # \s+
        out.append(text[i:e])
        i = e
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
        if pre not in ("llama-bpe", "qwen2", "deepseek-r1-qwen", "smollm", "refact", "gpt-4o", "dbrx",
                       "granite-docling", "tekken", "pixtral"):
            raise SystemExit("arch_ref.py: pre-tokenizer %r not implemented" % pre)
        self.gpt2 = pre in ("smollm", "refact", "granite-docling")
        self.gpt2_digits = pre != "granite-docling"
        self.gpt4o = pre in ("gpt-4o", "tekken", "pixtral")
        self.tekken = pre in ("tekken", "pixtral")    # gpt-4o's without contractions, single digits
        self.num3 = pre in ("llama-bpe", "dbrx")      # dbrx: Llama 3's expression, no ignore_merges
        self.ignore_merges = pre in ("llama-bpe", "tekken", "pixtral")
        # llama.cpp: tekken / pixtral add a BOS unless the file says not to
        self.bos = [kv.get("tokenizer.ggml.bos_token_id", 1)] if self.tekken and \
            kv.get("tokenizer.ggml.add_bos_token", True) else []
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
        return [self.id[p] for p in parts if p in self.id]  # a byte with no token is dropped

    def encode_text(self, text):
        ids = []
        for p in (pretok_gpt2(text, self.gpt2_digits) if self.gpt2 else
                  pretok_gpt4o(text, not self.tekken, 1 if self.tekken else 3) if self.gpt4o else
                  pretok(text, self.num3)):
            ids += self.bpe(p)
        return ids

    def encode(self, text, specials=True):
        ids, i, start = list(self.bos), 0, 0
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

    def raw(self, text):
        """The ids of text with no chat template (the engine's --raw)."""
        return self.encode(text, specials=False)


class SPMTokenizer:
    """SentencePiece vocabulary (tokenizer.ggml.model llama), as llama.cpp's
    llm_tokenizer_spm: special tokens split off first, each piece of text
    with a space in front (add_space_prefix) and its spaces written as U+2581,
    cut into characters; then the adjacent pair whose joined text is a token
    with the highest score is joined, again and again (equal scores: the
    leftmost pair); a piece that is no token goes out as its bytes' <0xNN>
    tokens. The token texts are those of the file, every type (llama.cpp's
    text_to_token; a text that two ids have is the later one's)."""

    def __init__(self, g):
        kv = g.kv
        self.btokens = list(kv["tokenizer.ggml.tokens"])
        self.tokens = [t.decode("utf-8", "replace") for t in self.btokens]
        self.types = kv["tokenizer.ggml.token_type"]
        self.scores = kv["tokenizer.ggml.scores"]
        self.id = {t: i for i, t in enumerate(self.tokens)}
        self.bos = kv.get("tokenizer.ggml.bos_token_id", 1)
        self.add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", True))
        self.space_prefix = bool(kv.get("tokenizer.ggml.add_space_prefix", True))
        # CONTROL, USER_DEFINED and UNKNOWN texts, longest first (llama.cpp's
        # cache_special_tokens); with parse_special off only USER_DEFINED
        self.special = sorted((t for t, ty in zip(self.tokens, self.types) if ty in (2, 3, 4) and t),
                              key=len, reverse=True)
        self.user_def = [t for t in self.special if self.types[self.id[t]] == 4]

    def byte_token(self, b):
        t = self.id.get("<0x%02X>" % b)
        return t if t is not None else self.id[chr(b)]

    def spm(self, text):
        """One piece of text (its space prefix already in front)."""
        chars = list(text.replace(" ", "▁"))
        if not chars:
            return []
        n = len(chars)
        sym = [[c, i - 1, i + 1 if i + 1 < n else -1] for i, c in enumerate(chars)]   # text, prev, next
        heap = []

        def bigram(left, right):
            if left < 0 or right < 0:
                return
            t = self.id.get(sym[left][0] + sym[right][0])
            if t is None:
                return
            heapq.heappush(heap, (-self.scores[t], left, right, len(sym[left][0]) + len(sym[right][0])))
        for i in range(1, n):
            bigram(i - 1, i)
        while heap:
            _, left, right, size = heapq.heappop(heap)
            a, b = sym[left], sym[right]
            if not a[0] or not b[0] or len(a[0]) + len(b[0]) != size:
                continue
            a[0] += b[0]
            b[0] = ""
            a[2] = b[2]
            if b[2] >= 0:
                sym[b[2]][1] = left
            bigram(a[1], left)
            bigram(left, a[2])
        out, i = [], 0
        while i != -1:
            t = self.id.get(sym[i][0])
            if t is not None:
                out.append(t)
            else:
                out += [self.byte_token(b) for b in sym[i][0].encode("utf-8")]
            i = sym[i][2]
        return out

    def fragments(self, text, specials):
        """text cut at the special tokens' texts: [(True, id) or (False, text)]."""
        sp = self.special if specials else self.user_def
        out, i, start = [], 0, 0
        while i < len(text):
            for s in sp:
                if text.startswith(s, i):
                    if i > start:
                        out.append((False, text[start:i]))
                    out.append((True, self.id[s]))
                    i += len(s)
                    start = i
                    break
            else:
                i += 1
        if start < len(text):
            out.append((False, text[start:]))
        return out

    def encode(self, text, specials=True, bos=False):
        ids = [self.bos] if bos and self.add_bos else []
        for is_tok, f in self.fragments(text, specials):
            if is_tok:
                ids.append(f)
            else:
                ids += self.spm((" " if self.space_prefix else "") + f)
        return ids

    def raw(self, text):
        """--raw: BOS (add_bos_token), then the text as one piece."""
        return self.encode(text, specials=False, bos=True)

    def piece(self, t):
        """The bytes the engine writes for token t: a NORMAL token's text with
        U+2581 as a space, a BYTE token's byte, any other its text (llama.cpp's
        token_to_piece with special = true)."""
        if self.types[t] == 6:
            return bytes([int(self.tokens[t][3:5], 16)])
        if self.types[t] == 1:
            return self.btokens[t].replace("▁".encode(), b" ")
        return self.btokens[t]

    def decode(self, ids, strip=False):
        out = b"".join(self.piece(t) for t in ids)
        if strip and out.startswith(b" "):
            out = out[1:]
        return out.decode("utf-8", "replace")


def tokenizer(g):
    """The tokenizer of tokenizer.ggml.model: gpt2 (byte-level BPE) or llama (SentencePiece)."""
    model = g.kv.get("tokenizer.ggml.model", b"").decode()
    if model == "llama":
        return SPMTokenizer(g)
    if model == "gpt2":
        return Tokenizer(g)
    raise SystemExit("arch_ref.py: tokenizer model %r not implemented" % model)


def template_env(today=False, drop_items=False):
    """The jinja2 environment Hugging Face renders chat templates in (transformers'
    chat_template_utils), on any jinja2 from 2.10 on. drop_items: remove a built-in items filter
    first (a test of the stand-in that an older jinja2 gets)."""
    import datetime
    import json
    import jinja2
    import jinja2.ext
    import jinja2.sandbox

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def items(value):                                # jinja2 3.1's filter
        if isinstance(value, jinja2.Undefined):
            return iter(())
        if not hasattr(value, "items"):
            raise TypeError("can only get item pairs from a mapping")
        return iter(value.items())

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                       extensions=[jinja2.ext.loopcontrols])
    if drop_items:
        env.filters.pop("items", None)
    env.filters["tojson"] = tojson
    env.filters.setdefault("items", items)
    env.globals["raise_exception"] = raise_exception
    if today:
        env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    return env


def chat_prompt(g, prompt, think=None, today=False, drop_items=False):
    """The file's chat template for one user message and the generation prompt. think: None for the
    engine's default (a Qwen3 file: enable_thinking false; other files get no enable_thinking)."""
    kv = g.kv
    toks = kv["tokenizer.ggml.tokens"]
    bos = toks[kv["tokenizer.ggml.bos_token_id"]].decode() if "tokenizer.ggml.bos_token_id" in kv else ""
    eos = toks[kv["tokenizer.ggml.eos_token_id"]].decode() if "tokenizer.ggml.eos_token_id" in kv else ""
    t = template_env(today, drop_items).from_string(kv["tokenizer.chat_template"].decode())
    extra = {}
    if think is None and kv["general.architecture"] in (b"qwen3", b"nemotron_h", b"nemotron_h_moe"):
        think = False
    if think is not None:
        extra["enable_thinking"] = think
    return t.render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True,
                    bos_token=bos, eos_token=eos, **extra)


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
        if len(dims) == 2 and t in ga.SRC_ROW:          # K-quants, F16, BF16: the file's values
            return ga.file_weights(self.g, name, dims[1], dims[0]).astype(np.float64)
        raise SystemExit("arch_ref.py: tensor %s has type %d" % (name, t))

    def get3(self, name):
        """A stack [E, M, K] of matrices (experts), each as get gives it."""
        dims, t, off = self.g.tensors[name]
        K, M, E = dims
        if t == 0:
            return self.get(name)
        return np.stack([ga.file_weights(self.g, name, M * E, K, e * M, (e + 1) * M).astype(np.float64)
                         for e in range(E)])

    def rows(self, name, ids):
        dims, t, off = self.g.tensors[name]
        K = dims[0]
        if t != 8:
            return np.concatenate([ga.file_weights(self.g, name, dims[1], K, r, r + 1) for r in ids]).astype(np.float64)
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


def phi3_rope(g, hd, W, verbose):
    """-> (inverse frequencies, rotary dims, cos / sin factor) of a phi3 file, from the
    Hugging Face longrope rule: inv_freq = 1 / (short_factor * base^(2i / rot)), the
    attention factor sqrt(1 + ln(ctx / orig) / ln(orig)) (1 when ctx <= orig)."""
    kv = g.kv
    rot = kv.get("phi3.rope.dimension_count", hd)
    base = kv["phi3.rope.freq_base"]
    inv = 1.0 / base ** (np.arange(0, rot, 2, dtype=np.float64) / rot)
    if "rope_factors_short.weight" in g.tensors:
        inv = inv / W.get("rope_factors_short.weight")
    ctx = kv["phi3.context_length"]
    orig = kv.get("phi3.rope.scaling.original_context_length", ctx)
    af = math.sqrt(1 + math.log(ctx / orig) / math.log(orig)) if ctx > orig else 1.0
    if "phi3.rope.scaling.attn_factor" in kv:
        f = kv["phi3.rope.scaling.attn_factor"]
        if verbose:
            print("rope: attention factor %.6f, the file's %.6f" % (af, f))
        assert abs(af - f) < 1e-6, "rope.scaling.attn_factor is not the longrope rule's"
    return inv, rot, af


def unpermute(w, n_head):
    """llama.cpp's q / k row order (pairs) back to the Hugging Face one (halves)."""
    r, k = w.shape
    hd = r // n_head
    return w.reshape(n_head, hd // 2, 2, k).swapaxes(1, 2).reshape(r, k)


def forward(g, ids, aq=False, verbose=True, kv16=False):
    kv = g.kv
    arch = kv["general.architecture"].decode()
    p = arch + "."
    dim = kv[p + "embedding_length"]
    nh = kv[p + "attention.head_count"]
    nkv = kv[p + "attention.head_count_kv"]
    kv_layer = None
    if isinstance(nkv, (list, tuple, np.ndarray)):    # granitehybrid: per layer, 0 = Mamba-2
        kv_layer = [int(n) for n in nkv]
        nkv = max(kv_layer)
    hd = kv.get(p + "attention.key_length", dim // nh)
    L = kv[p + "block_count"]
    eps = kv[p + "attention.layer_norm_rms_epsilon"]
    base = kv.get(p + "rope.freq_base", 10000.0)
    nemo = arch in ("nemotron_h", "nemotron_h_moe")
    if arch in ("granite", "granitehybrid"):
        es, rs = kv[p + "embedding_scale"], kv[p + "residual_scale"]
        a_scale, ls = kv[p + "attention.scale"], kv[p + "logit_scale"]
    else:
        es, rs, a_scale, ls = 1.0, 1.0, 1.0 / math.sqrt(hd), 1.0
    W = Weights(g)
    T = len(ids)
    rot, af = hd, 1.0
    if arch == "phi3":
        inv, rot, af = phi3_rope(g, hd, W, verbose)
    elif arch == "llama":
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
    cos = np.concatenate([np.cos(ang)] * 2, axis=1) * af
    sin = np.concatenate([np.sin(ang)] * 2, axis=1) * af

    def rope(x):                                     # [T, heads, hd], rotate_half on the first rot dims
        h = rot // 2
        xr, xp = x[..., :rot], x[..., rot:]
        r = np.concatenate([-xr[..., h:], xr[..., :h]], axis=-1)
        return np.concatenate([xr * cos[:, None, :] + r * sin[:, None, :], xp], axis=-1)

    def mm(w, x):
        return (act_quant(x) if aq else x) @ w.T

    def norm(x, w):
        return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w

    def mamba2(b, h):                                # GraniteMoeHybridMambaLayer, one sequence
        inner, N = kv[p + "ssm.inner_size"], kv[p + "ssm.state_size"]
        H, G = kv[p + "ssm.time_step_rank"], kv[p + "ssm.group_count"]
        P, C = inner // H, inner + 2 * G * N
        zxbcdt = mm(W.get(b + "ssm_in.weight"), h)
        z, xbc, dt = zxbcdt[:, :inner], zxbcdt[:, inner:inner + C], zxbcdt[:, inner + C:]
        cw = W.get(b + "ssm_conv1d.weight")          # [C, kernel]
        kk = cw.shape[1]
        xp = np.concatenate([np.zeros((kk - 1, C)), xbc])
        y = sum(xp[j:j + T] * cw[:, j] for j in range(kk)) + W.get(b + "ssm_conv1d.bias")
        y = y / (1 + np.exp(-y))
        xs = y[:, :inner].reshape(T, H, P)
        Bm = y[:, inner:inner + G * N].reshape(T, G, N)
        Cm = y[:, inner + G * N:].reshape(T, G, N)
        A, Dv = W.get(b + "ssm_a").ravel(), W.get(b + "ssm_d").ravel()
        v = dt + W.get(b + "ssm_dt.bias")
        sp = np.where(v > 20, v, np.log1p(np.exp(np.minimum(v, 20))))
        grp = np.arange(H) // (H // G)
        S = np.zeros((H, P, N))
        out = np.empty((T, H, P))
        for t in range(T):
            S = S * np.exp(sp[t] * A)[:, None, None] + (xs[t] * sp[t][:, None])[:, :, None] * Bm[t][grp][:, None, :]
            out[t] = (S * Cm[t][grp][:, None, :]).sum(-1) + xs[t] * Dv[:, None]
        yy = (out.reshape(T, inner) * (z / (1 + np.exp(-z)))).reshape(T, G, inner // G)
        yy = yy / np.sqrt((yy * yy).mean(axis=-1, keepdims=True) + eps)
        yy = yy.reshape(T, inner) * W.get(b + "ssm_norm.weight").ravel()
        return mm(W.get(b + "ssm_out.weight"), yy)

    x = W.rows("token_embd.weight", ids) * es
    mask = np.triu(np.full((T, T), -np.inf), 1)
    def relu2(z):
        return np.maximum(z, 0.0) ** 2

    def nemo_moe(b, h, l):                           # NemotronHMoE: sigmoid router with a bias for the choice
        E = kv[p + "expert_count"]
        k = kv[p + "expert_used_count"]
        scale = kv.get(p + "expert_weights_scale", 1.0)
        norm_w = kv.get(p + "expert_weights_norm", False)
        logits = h @ W.get(b + "ffn_gate_inp.weight").T          # router in float (as llama.cpp: F32)
        prob = 1 / (1 + np.exp(-logits))
        sel = prob + W.get(b + "exp_probs_b.bias")
        up_all, dn_all = W.get3(b + "ffn_up_exps.weight"), W.get3(b + "ffn_down_exps.weight")
        out = np.zeros_like(h)
        for t in range(h.shape[0]):
            top = np.argsort(-sel[t], kind="stable")[:k]
            w = prob[t, top]
            if norm_w:
                w = w / w.sum()
            w = w * scale
            for j, e in enumerate(top):
                out[t] += w[j] * mm(dn_all[e], relu2(mm(up_all[e], h[t:t + 1])))[0]
        sh = mm(W.get(b + "ffn_down_shexp.weight"), relu2(mm(W.get(b + "ffn_up_shexp.weight"), h)))
        return out + sh

    ff_layer = kv.get(p + "feed_forward_length")
    for l in range(L):
        b = "blk.%d." % l
        h = norm(x, W.get(b + "attn_norm.weight"))
        if nemo:                                     # NemotronH: each block one of Mamba-2, attention, FFN
            if kv_layer[l] > 0:
                q = mm(W.get(b + "attn_q.weight"), h).reshape(T, nh, hd)
                k = mm(W.get(b + "attn_k.weight"), h).reshape(T, nkv, hd)
                v = mm(W.get(b + "attn_v.weight"), h).reshape(T, nkv, hd)
                rep_ = nh // nkv
                k, v = np.repeat(k, rep_, axis=1), np.repeat(v, rep_, axis=1)
                att = np.einsum("thd,shd->hts", q, k) * a_scale + mask
                att = np.exp(att - att.max(axis=-1, keepdims=True))
                att /= att.sum(axis=-1, keepdims=True)
                o = np.einsum("hts,shd->thd", att, v).reshape(T, nh * hd)
                x = x + mm(W.get(b + "attn_output.weight"), o)
            elif ff_layer[l] > 0:
                if b + "ffn_gate_inp.weight" in g.tensors:
                    x = x + nemo_moe(b, h, l)
                else:
                    x = x + mm(W.get(b + "ffn_down.weight"), relu2(mm(W.get(b + "ffn_up.weight"), h)))
            else:
                x = x + mamba2(b, h)
            continue
        if kv_layer is not None and kv_layer[l] == 0:
            x = x + mamba2(b, h) * rs
            h = norm(x, W.get(b + "ffn_norm.weight"))
            gt, up = mm(W.get(b + "ffn_gate.weight"), h), mm(W.get(b + "ffn_up.weight"), h)
            x = x + mm(W.get(b + "ffn_down.weight"), gt / (1 + np.exp(-gt)) * up) * rs
            continue
        if arch == "phi3":                           # qkv_proj: q, k, v rows
            qkv = mm(W.get(b + "attn_qkv.weight"), h)
            q, k, v = np.split(qkv, [nh * hd, (nh + nkv) * hd], axis=1)
        else:
            wq, wk = W.get(b + "attn_q.weight"), W.get(b + "attn_k.weight")
            if arch in ("llama", "granite"):
                wq, wk = unpermute(wq, nh), unpermute(wk, nkv)
            q, k, v = mm(wq, h), mm(wk, h), mm(W.get(b + "attn_v.weight"), h)
        if b + "attn_q.bias" in g.tensors:
            bq, bk = W.get(b + "attn_q.bias"), W.get(b + "attn_k.bias")
            q, k, v = q + bq, k + bk, v + W.get(b + "attn_v.bias")
        q, k = q.reshape(T, nh, hd), k.reshape(T, nkv, hd)
        if arch == "qwen3":                          # Qwen3Attention: q_norm / k_norm over head_dim
            q, k = norm(q, W.get(b + "attn_q_norm.weight")), norm(k, W.get(b + "attn_k_norm.weight"))
        if arch != "granitehybrid":                  # Granite 4.0-H: no position encoding
            q, k = rope(q), rope(k)
        v = v.reshape(T, nkv, hd)
        if kv16:                                     # the 16-bit KV cache: K (after RoPE) and V rows as stored
            k, v = (t.astype(np.float32).astype(np.float16).astype(np.float64) for t in (k, v))
        rep = nh // nkv
        k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
        att = np.einsum("thd,shd->hts", q, k) * a_scale + mask
        att = np.exp(att - att.max(axis=-1, keepdims=True))
        att /= att.sum(axis=-1, keepdims=True)
        o = np.einsum("hts,shd->thd", att, v).reshape(T, nh * hd)
        x = x + mm(W.get(b + "attn_output.weight"), o) * rs
        h = norm(x, W.get(b + "ffn_norm.weight"))
        if arch == "phi3":                           # gate_up_proj: gate, then up
            gt, up = np.split(mm(W.get(b + "ffn_up.weight"), h), 2, axis=1)
        else:
            gt, up = mm(W.get(b + "ffn_gate.weight"), h), mm(W.get(b + "ffn_up.weight"), h)
        x = x + mm(W.get(b + "ffn_down.weight"), gt / (1 + np.exp(-gt)) * up) * rs
    x = norm(x[-1:], W.get("output_norm.weight"))
    head = "output.weight" if "output.weight" in g.tensors else "token_embd.weight"
    dims = g.tensors[head][0]
    logits = np.empty(dims[1])
    xa = act_quant(x) if aq else x
    step = 16384
    for r in range(0, dims[1], step):
        e = min(r + step, dims[1])
        w = W.rows(head, range(r, e)) if g.tensors[head][1] == 8 else \
            ga.file_weights(g, head, dims[1], dims[0], r, e).astype(np.float64)
        logits[r:e] = w @ xa[0]
    return logits / ls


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
    ap.add_argument("--think", action="store_true", help="enable_thinking true (the engine's --think)")
    ap.add_argument("--today", action="store_true", help="define strftime_now (today's date) as Hugging Face does")
    ap.add_argument("--engine-logits")
    ap.add_argument("--engine-tokens", help="the engine's PROMPT_TOKENS, to compare")
    ap.add_argument("--max-kl", type=float, default=1e-3)
    ap.add_argument("--no-forward", action="store_true", help="tokenize only")
    ap.add_argument("--out")
    a = ap.parse_args()
    g = ga.GGUF(a.gguf)
    tok = tokenizer(g)
    status = 0
    if a.tokens:
        ids = [int(t) for t in a.tokens.split(",")]
    else:
        text = a.prompt if a.raw else chat_prompt(g, a.prompt, True if a.think else None, a.today)
        ids = tok.raw(text) if a.raw else tok.encode(text)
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
