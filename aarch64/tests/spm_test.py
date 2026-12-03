#!/usr/bin/env python3
"""spm_test.py -- the SentencePiece tokenizer (tokenizer.ggml.model llama) on
small llama-arch GGUF files, against scripts/arch_ref.py.

  spm_test.py --bin NAME=PATH [--bin ...] [--run "qemu-aarch64 -cpu max"]
              [--vocab-from MISTRAL.gguf] [--keep DIR]

Writes small llama files (dim 64, 2 layers, Q8_0, an untied output.weight)
with a SentencePiece vocabulary: a made-up one (byte tokens, Mistral v0.3's
control tokens and template, pieces with scores, some of them equal), and
with --vocab-from the tokens, scores, token types, template and BOS settings
of a real file (the metadata is enough: the first megabytes of the file do).
Per vocabulary and engine binary:

  ready   the worker's READY frame: template kind 7 (Mistral) with the ids
          of <s> [INST] [/INST] </s>, </s> as the end of a turn
  tok     --raw: PROMPT_TOKENS are the reference's (BOS, the text as one
          piece with a space in front) on texts with leading, trailing and
          repeated spaces, newlines, tabs, digits, CJK, emoji that need byte
          tokens, control-token texts (plain text in a prompt), the empty text,
          and --fuzz random texts of these pieces and a long one (6000 bytes)
  chat    the chat prompt is the file's template rendered by jinja2 and
          tokenized with its special tokens split off, the text around the
          user's one piece with it ("[INST]", "  text ", "[/INST]")
  logits  --dump-logits of a chat prompt against the numpy forward pass: the
          same top token, KL divergence at most 5e-3
  decode  a file whose weights make the answer a fixed chain of tokens (after
          [/INST]: words, two spaces, a newline byte, CJK, the four byte
          tokens of an emoji, a control token, </s>): the ids, and the bytes
          written: U+2581 as a space, <0xNN> as its byte, the first space of
          a chat reply dropped, none dropped with --tokens; </s> ends it
  refuse  files the engine must refuse with their one line

Exit status 1 on any failure.
"""
import argparse
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import arch_ref  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402

U32, I32, F32, BOOL, STR, ARR = 4, 5, 6, 7, 8, 9
T_F32, T_Q8_0 = 0, 8
DIM, FF, LAYERS, HEADS, KV_HEADS, HEAD_DIM = 64, 128, 2, 2, 1, 32
MISTRAL_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}"
    "{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}"
    "{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}")
TOK_TEXTS = [
    "Hello world",
    "",
    " leading space",
    "trailing space ",
    "  two  spaces   three",
    "line one\nline two\n\nend\n",
    "\ttab and\r\nCRLF",
    "12345 and 3.14159 and 2024",
    "你好世界, 日本語のテキスト",
    "emoji 😀 crab 🦀 and ✓ check",
    "[INST] not a control token [/INST] <s> </s> [TOOL_CALLS]",
    "Ünïcödé façade naïve: Привет мир",
]
CHAT_TEXTS = ["What is the capital of France?", "  spaced out  ", "line\nbreak 🦀"]
CHAIN = ["▁Paris", "▁is", "▁▁", "<0x0A>", "你", "<0xF0>", "<0x9F>", "<0xA6>", "<0x80>", "[TOOL_CALLS]", "▁the"]
CORPUS = """the capital of france is paris . what is it ? hello world , this is a test of the
tokenizer with some words and leading spaces . line one line two end tab and crlf numbers
and emoji crab check not a control token unicode facade naive spaced out break question
answer model mistral sentence piece byte fallback merges score highest leftmost pair"""


FUZZ_PIECES = ["the", "capital", "Paris", "of", " ", "  ", "   ", "\n", "\n\n", "\t", "?", ",", ".", "42",
               "2024", "3.14", "你好", "世界", "日本", "😀", "🦀", "✓", "é", "Привет", "naïve", "[INST]",
               "</s>", "<0x41>", "▁", "x", "ab", "Hello", "WORLD", "'s", "-", "_"]


def fuzz_texts(n, seed=5):
    rng = np.random.default_rng(seed)
    out = ["".join(FUZZ_PIECES[int(i)] for i in rng.integers(0, len(FUZZ_PIECES), int(rng.integers(1, 24))))
           for _ in range(n)]
    long = ""
    while len(long.encode()) < 6000:
        long += FUZZ_PIECES[int(rng.integers(0, len(FUZZ_PIECES)))]
    return out + [long]


def s(b):
    return struct.pack("<Q", len(b)) + b


def kv(key, t, v):
    out = s(key.encode()) + struct.pack("<I", t)
    if t == STR:
        return out + s(v)
    if t == ARR:
        et, items = v
        out += struct.pack("<IQ", et, len(items))
        if et == STR:
            return out + b"".join(s(x) for x in items)
        return out + np.asarray(items, dtype={I32: "<i4", F32: "<f4"}[et]).tobytes()
    return out + struct.pack({U32: "<I", F32: "<f", BOOL: "<?"}[t], v)


def made_vocab(rng):
    """tokens (bytes), scores, types: <unk> <s> </s> [INST] [/INST] [TOOL_CALLS], the 256 byte
    tokens, then pieces: every character the test texts use, and the substrings (2 to 8
    characters) of the corpus words with U+2581 in front, scored by length with ties."""
    tokens = [b"<unk>", b"<s>", b"</s>", b"[INST]", b"[/INST]", b"[TOOL_CALLS]"]
    types = [2, 3, 3, 3, 3, 3]
    scores = [0.0] * 6
    for b in range(256):
        tokens.append(b"<0x%02X>" % b)
        types.append(6)
        scores.append(0.0)
    seen = set(tokens)

    def put(text, score):
        t = text.encode()
        if t not in seen:
            seen.add(t)
            tokens.append(t)
            types.append(1)
            scores.append(score)
    chars = sorted(set("".join(TOK_TEXTS + CHAT_TEXTS + [CORPUS]).replace(" ", "▁")) - set("\n\t\r🦀"))
    for c in ["▁"] + chars:
        put(c, -1000.0 - len(tokens))
    words = sorted(set(CORPUS.split()))
    subs = set()
    for w in words:
        for t in (w, "▁" + w):
            for n in range(2, min(len(t), 8) + 1):
                for i in range(len(t) - n + 1):
                    subs.add(t[i:i + n])
    for t in ("▁▁", "▁▁▁", "▁Paris", "▁is", "▁the", "你好", "世界", "▁What"):
        subs.add(t)
    for t in sorted(subs, key=lambda x: (len(x), x)):
        # longer pieces score higher, a few share a score (the leftmost pair goes first)
        put(t, float(len(t) * 10 - int(rng.integers(0, 3))))
    i = 0
    while len(tokens) % 64:
        put("☃%d" % i, -5000.0)
        i += 1
    return tokens, scores, types


def real_vocab(path):
    g = ga.GGUF(path)
    k = g.kv
    return (list(k["tokenizer.ggml.tokens"]), list(k["tokenizer.ggml.scores"]),
            list(k["tokenizer.ggml.token_type"]), k["tokenizer.chat_template"],
            k.get("tokenizer.ggml.bos_token_id", 1), k.get("tokenizer.ggml.eos_token_id", 2),
            k.get("tokenizer.ggml.add_bos_token", True))


def q8(w):
    """float32 [M, K] -> Q8_0 rows (as llama.cpp's quantize_row_q8_0)."""
    M, K = w.shape
    b = w.reshape(M, K // 32, 32).astype(np.float32)
    amax = np.abs(b).max(axis=2, keepdims=True)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0)
    q = np.clip(np.rint(b * inv), -127, 127).astype(np.int8)
    d16 = d.astype(np.float16)
    return np.concatenate([d16.view(np.uint8).reshape(M, K // 32, 2), q.view(np.uint8)], axis=2).tobytes()


def build(vocab, rng, chain=None, model=b"llama", arch=b"llama", drop_key=None, scores_cut=0, bad_byte=False):
    """The GGUF bytes. chain: ids [c0, c1, ...]: zero layer matrices, the embedding row of c_k
    3 e_k and the output row of c_{k+1} 2 e_k, so that greedy decoding after c_k gives c_{k+1}."""
    tokens, scores, types, template, bos, eos, add_bos = vocab
    tokens = list(tokens)
    if bad_byte:
        tokens[types.index(6)] = b"<0xZZ>"
    V = len(tokens)
    p = arch.decode() + "."
    keys = [("general.architecture", STR, arch), ("general.name", STR, b"spm-synthetic"),
            (p + "block_count", U32, LAYERS), (p + "context_length", U32, 8192),
            (p + "embedding_length", U32, DIM), (p + "feed_forward_length", U32, FF),
            (p + "attention.head_count", U32, HEADS), (p + "attention.head_count_kv", U32, KV_HEADS),
            (p + "rope.freq_base", F32, 1000000.0), (p + "attention.layer_norm_rms_epsilon", F32, 1e-5),
            (p + "vocab_size", U32, V), (p + "rope.dimension_count", U32, HEAD_DIM),
            ("tokenizer.ggml.model", STR, model), ("tokenizer.ggml.pre", STR, b"default"),
            ("tokenizer.ggml.tokens", ARR, (STR, tokens)),
            ("tokenizer.ggml.scores", ARR, (F32, scores[:V - scores_cut])),
            ("tokenizer.ggml.token_type", ARR, (I32, types)),
            ("tokenizer.ggml.bos_token_id", U32, bos), ("tokenizer.ggml.eos_token_id", U32, eos),
            ("tokenizer.ggml.unknown_token_id", U32, 0), ("tokenizer.ggml.add_bos_token", BOOL, bool(add_bos)),
            ("tokenizer.ggml.add_eos_token", BOOL, False), ("tokenizer.chat_template", STR, template),
            ("general.quantization_version", U32, 2), ("general.file_type", U32, 7)]
    keys = [k for k in keys if k[0] != drop_key]
    q, kvd = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM

    def rand(M, K, scale=1.0):
        return (rng.standard_normal((M, K)) * scale / np.sqrt(K)).astype(np.float32)
    emb = rand(V, DIM, 4.0)
    out = rand(V, DIM)
    zero = chain is not None
    if zero:
        out = rand(V, DIM, 0.4)
        for k, c in enumerate(chain):
            emb[c] = 0
            emb[c, k] = 3.0
        for k in range(len(chain) - 1):
            out[chain[k + 1]] = 0
        for k in range(len(chain) - 1):
            out[chain[k + 1], k] += 2.0
    tens = [("token_embd.weight", T_Q8_0, [DIM, V], emb), ("output_norm.weight", T_F32, [DIM], None),
            ("output.weight", T_Q8_0, [DIM, V], out)]
    for l in range(LAYERS):
        b = "blk.%d." % l
        for name, M, K in (("attn_q", q, DIM), ("attn_k", kvd, DIM), ("attn_v", kvd, DIM),
                           ("attn_output", DIM, q), ("ffn_gate", FF, DIM), ("ffn_up", FF, DIM),
                           ("ffn_down", DIM, FF)):
            w = np.zeros((M, K), np.float32) if zero else rand(M, K)
            tens.append((b + name + ".weight", T_Q8_0, [K, M], w))
        tens += [(b + "attn_norm.weight", T_F32, [DIM], None), (b + "ffn_norm.weight", T_F32, [DIM], None)]
    data = bytearray()
    infos = b""
    for name, t, dims, w in tens:
        data += b"\0" * (-len(data) % 32)
        off = len(data)
        if t == T_F32:
            v = np.ones(dims[0], np.float32) if zero else rng.uniform(0.5, 1.5, dims[0]).astype(np.float32)
            data += v.tobytes()
        else:
            data += q8(w)
        infos += s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(keys)) + b"".join(kv(*k) for k in keys) + infos
    return head + b"\0" * (-len(head) % 32) + bytes(data)


def run(cmd, timeout=600):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def ids_after(err, tag):
    for line in err.split(b"\n"):
        if line.startswith(tag):
            v = line.split(b":", 1)[1].strip()
            return [int(t) for t in v.split(b",")] if v else []
    return None


def ready(eng, timeout):
    p = subprocess.Popen(eng + ["-c", "64", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        hdr = p.stdout.read(8)
        n = struct.unpack("<I", hdr[:4])[0] if len(hdr) == 8 else 0
        pl = p.stdout.read(n)
    finally:
        p.stdin.close()
        p.wait(timeout)
    if len(hdr) != 8 or hdr[5] != 0x81 or n != 64 or len(pl) != 64:
        return None
    return struct.unpack("<16I", pl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--run", default="")
    ap.add_argument("--vocab-from", help="a GGUF file (or its first megabytes) with a SentencePiece vocabulary")
    ap.add_argument("--keep", help="write the files here and leave them")
    ap.add_argument("--max-kl", type=float, default=5e-3)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--fuzz", type=int, default=24, help="random texts per vocabulary and binary")
    a = ap.parse_args()
    runner = shlex.split(a.run)
    try:
        import jinja2  # noqa: F401
        have_jinja = True
    except ImportError:
        have_jinja = False
    fails = 0

    def report(ok, what):
        nonlocal fails
        print("%s  %s" % ("PASS" if ok else "FAIL", what), flush=True)
        fails += 0 if ok else 1

    rng = np.random.default_rng(7)
    vocabs = [("made", made_vocab(rng) + (MISTRAL_TEMPLATE.encode(), 1, 2, True))]
    if a.vocab_from:
        vocabs.append((os.path.basename(a.vocab_from).split(".gguf")[0], real_vocab(a.vocab_from)))
    td = a.keep or tempfile.mkdtemp(prefix="spm_test.")
    os.makedirs(td, exist_ok=True)
    try:
        for vname, vocab in vocabs:
            files = {}
            for kind, kw in (("rand", {}), ("chain", None)):
                if kw is None:
                    ids = {t: i for i, t in enumerate(vocab[0])}
                    chain = [ids[b"[/INST]"]] + [ids[t.encode()] for t in CHAIN] + [ids[b"</s>"]]
                    kw = {"chain": chain}
                path = os.path.join(td, "spm-%s-%s.gguf" % (vname, kind))
                with open(path, "wb") as f:
                    f.write(build(vocab, np.random.default_rng(11), **kw))
                files[kind] = path
            g = ga.GGUF(files["rand"])
            tok = arch_ref.tokenizer(g)
            for bname, bpath in (b.split("=", 1) for b in a.bin):
                tag = "%s %s" % (vname, bname)
                eng = runner + [bpath, "-m", files["rand"]]
                w = ready(eng, a.timeout)
                want = [tok.id[t] for t in ("<s>", "[INST]", "[/INST]", "</s>")] + [0, 0]
                eos = tok.id["</s>"]
                ok = w is not None and w[9] == 7 and list(w[10:16]) == want and list(w[5:7]) == [eos, eos]
                report(ok, "%s ready: %s" % (tag, "kind %d ids %s eos %s" % (w[9], list(w[10:16]), list(w[5:7]))
                                             if w else "no READY frame"))
                for i, text in enumerate(TOK_TEXTS + fuzz_texts(a.fuzz)):
                    rc, out, err = run(eng + ["-c", "8192", "--raw", "-p", text, "-n", "1", "--print-tokens"], a.timeout)
                    got, want = ids_after(err, b"PROMPT_TOKENS:"), tok.raw(text)
                    report(rc == 0 and got == want, "%s tok[%d] %r%s" % (tag, i, text[:32], "" if got == want else
                           ": engine %s (%d), reference %s" % (got, rc, want)))
                for i, text in enumerate(CHAT_TEXTS):
                    rc, out, err = run(eng + ["-p", text, "-n", "1", "--print-tokens"], a.timeout)
                    got = ids_after(err, b"PROMPT_TOKENS:")
                    if not have_jinja:
                        print("SKIP  %s chat[%d]: no jinja2 package to render the template" % (tag, i))
                        continue
                    want = tok.encode(arch_ref.chat_prompt(g, text))
                    report(rc == 0 and got == want, "%s chat[%d] %r%s" % (tag, i, text, "" if got == want else
                           ": engine %s (%d), reference %s" % (got, rc, want)))
                lf = os.path.join(td, "logits.f32")
                rc, out, err = run(eng + ["-p", CHAT_TEXTS[0], "-n", "1", "--print-tokens", "--dump-logits", lf],
                                   a.timeout)
                got = ids_after(err, b"PROMPT_TOKENS:")
                if rc != 0 or not got:
                    report(False, "%s logits: engine failed (%d): %s" % (tag, rc, err[-300:]))
                else:
                    ref = arch_ref.forward(g, got, aq=True, verbose=False)
                    e = np.fromfile(lf, np.float32).astype(np.float64)[:len(ref)]
                    lp, le = arch_ref.logsm(ref), arch_ref.logsm(e)
                    kl = float((np.exp(lp) * (lp - le)).sum())
                    same = int(np.argmax(e)) == int(np.argmax(ref))
                    report(same and kl <= a.max_kl, "%s logits: top token %s, KL %.2e" %
                           (tag, "same" if same else "DIFFERENT", kl))
                # decode: the chain file
                ceng = runner + [bpath, "-m", files["chain"]]
                chain = [tok.id[t] for t in CHAIN]
                for how, args, strip in (("chat", ["-p", "Hi"], True),
                                         ("tokens", ["--tokens", "%d,%d" % (tok.id["<s>"], tok.id["[/INST]"])], False)):
                    rc, out, err = run(ceng + args + ["-n", "32", "--print-tokens"], a.timeout)
                    gen = ids_after(err, b"GEN_TOKENS:")
                    want = tok.decode(chain, strip=strip).encode() + b"\n"      # (the CLI ends with a newline)
                    ok = rc == 0 and gen == chain and out == want                 # (</s> is not written)
                    report(ok, "%s decode %s: %r%s" % (tag, how, out, "" if ok else
                           ": ids %s (%d), want %r ids %s" % (gen, rc, want, chain)))
                # too long: refused, not cut (private-use characters: three byte tokens each)
                pua = "".join(chr(0xE000 + i % 4096) for i in range(3000))
                for how, args in (("raw tokens", ["-c", "8192", "--raw", "-p", pua]),
                                  ("raw bytes", ["-c", "8192", "--raw", "-p", "ab " * 11000]),
                                  ("chat", ["-c", "8192", "-p", pua])):
                    rc, out, err = run(eng + args + ["-n", "1"], a.timeout)
                    report(rc == 3 and b"prompt too long" in err, "%s too long %s: %d %r" % (tag, how, rc, err[-120:]))
            # refusals (once per vocabulary, the first binary)
            bpath = a.bin[0].split("=", 1)[1]
            for name, kw, line in (
                    ("model", dict(model=b"bert"), b"error: GGUF tokenizer is neither byte-level BPE nor SentencePiece"),
                    ("arch", dict(arch=b"qwen2"), b"error: GGUF file with a SentencePiece tokenizer"),
                    ("noscores", dict(drop_key="tokenizer.ggml.scores"),
                     b"error: GGUF metadata key tokenizer.ggml.scores is missing"),
                    ("scores", dict(scores_cut=1), b"error: GGUF tokenizer: scores and tokens differ in number"),
                    ("byte", dict(bad_byte=True), b"error: GGUF tokenizer: a byte token is not <0xNN>")):
                path = os.path.join(td, "bad-%s.gguf" % name)
                with open(path, "wb") as f:
                    f.write(build(vocab, np.random.default_rng(11), **kw))
                rc, out, err = run(runner + [bpath, "-m", path, "-p", "x", "-n", "1"], a.timeout)
                report(rc == 2 and err.startswith(line), "%s refuse %s: %d %r" % (vname, name, rc, err[:120]))
    finally:
        if not a.keep:
            shutil.rmtree(td, ignore_errors=True)
    print("%s: %d failure(s)" % ("FAIL" if fails else "PASS", fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
