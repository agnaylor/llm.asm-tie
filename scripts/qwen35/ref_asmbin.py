#!/usr/bin/env python3
"""
ref_asmbin.py -- numpy reference of the Qwen3.5 text decoder that reads an
.asmbin v3 file (scripts/ASMBIN_V3.md), for checking an engine without the
Hugging Face weights. Same layer math as ref_numpy.py (which reads the
safetensors file); the weights are the file's Q8_0 values, and every Q8_0
product quantizes its input vector the way the engines do (blocks of 32,
scale = max|x| / 127, round to nearest), so the only differences from an
engine are float summation order and exp/log/sin/cos rounding.

  ref_asmbin.py --model M.asmbin --tokens 1,2,3 [-n N] [--taps]
      prints the greedy continuation (GEN_TOKENS:...), with --taps also
      sum / sum|x| / sum x^2 of the residual stream after every layer.
  ref_asmbin.py --model M.asmbin --engine "CMD ..." [--prompt TEXT | --tokens IDS] [-n N]
                [--tol 2e-3] [--tok-tol 0.02]
      runs the engine (CMD -m M ... --dump-logits F --print-tokens), feeds the
      reference the engine's PROMPT_TOKENS, and compares the logits after the
      prompt (max |diff| / (max - min of the reference logits) <= --tol) and
      the generated ids. Random-weight models have near ties, so a generated
      id may differ where the reference's own top-2 logits are closer than
      --tok-tol of the logit range; the comparison stops there. Exit 0 / 1.

  ref_asmbin.py --model M.asmbin --engine "CMD ..." --prompt TEXT --golden-out FILE
      writes a file with the fields of golden_2b.json that
      scripts/verify_qwen35_real.sh reads (prompt ids from the engine's
      tokenizer; 16 greedy ids from the reference with EOS not obeyed; the
      top-5 logits after the prompt), so that script can be tried on a
      synthetic model.

Needs python3 + numpy.
"""
import argparse
import os
import shlex
import struct
import subprocess
import sys
import tempfile

import numpy as np

f32 = np.float32


class Model:
    def __init__(self, path, act_quant=True):
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        h = bytes(self.mm[:256])
        u32 = lambda o: struct.unpack_from("<I", h, o)[0]
        u64 = lambda o: struct.unpack_from("<Q", h, o)[0]
        if h[:4] != b"ASML" or u32(4) != 3:
            sys.exit(f"{path}: not an .asmbin v3 file")
        self.dim, self.hid, self.L = u32(8), u32(12), u32(16)
        self.H, self.KV, self.hd = u32(20), u32(24), u32(28)
        self.vocab, self.max_seq = u32(32), u32(36)
        self.eps, self.theta = struct.unpack_from("<ff", h, 40)
        self.eos = (u32(48), u32(52))
        self.fp16 = bool(u32(60) & 4)
        self.LK, self.LH, self.LD, self.CK = u32(144), u32(148), u32(156), u32(160)
        self.rot = u32(164) or self.hd
        self.gate = bool(u32(168) & 1)
        self.limit = u32(212) or self.vocab
        self.act_quant = act_quant
        self.qd, self.kvd = self.H * self.hd, self.KV * self.hd
        self.vd = self.LH * self.LD
        self.kd = self.LK * self.LD                                     # key heads: each serves LH / LK value heads
        self.C = 2 * self.kd + self.vd
        table = u64(128)
        self.layers = []
        for l in range(self.L):
            t, qt, *s = struct.unpack_from("<II16Q", self.mm, table + 136 * l)
            # slots 2..5: Q4_0 where the descriptor's weight types say so (flags2 EXT_QUANT)
            mat = lambda slot, M, K: (self.q4 if qt >> 2 * slot & 3 == 1 else self.q8)(s[slot], M, K)
            d = dict(type=t, inn=self.f32(s[0], self.dim), post=self.f32(s[1], self.dim),
                     gu=mat(4, 2 * self.hid, self.dim), dn=mat(5, self.dim, self.hid))
            if t == 0:
                d.update(proj=mat(2, self.qd + 2 * self.kvd + (self.qd if self.gate else 0), self.dim),
                         out=mat(3, self.dim, self.qd), qn=self.f32(s[6], self.hd),
                         kn=self.f32(s[7], self.hd), K=[], V=[])
            else:
                d.update(proj=mat(2, self.C + self.vd, self.dim), out=mat(3, self.dim, self.vd),
                         conv=self.f32(s[6], self.CK * self.C).reshape(self.CK, self.C),
                         nA=self.f32(s[7], self.LH), dtb=self.f32(s[8], self.LH), nw=self.f32(s[9], self.LD),
                         b=self.f32(s[10], self.LH * self.dim).reshape(self.LH, self.dim),
                         a=self.f32(s[11], self.LH * self.dim).reshape(self.LH, self.dim))
            self.layers.append(d)
        self.emb = self.q8(u64(72), self.vocab, self.dim)
        # untied output head (tied flag clear): Q8_0 [vocab, dim] at header offset 112
        self.lm = self.emb if u32(60) & 1 else self.q8(u64(112), self.vocab, self.dim)
        self.fn = self.f32(u64(96), self.dim)
        self.inv_freq = np.exp(-np.log(np.float64(f32(self.theta))) * np.arange(0, self.rot, 2) / self.rot)
        self.reset()

    def f32(self, off, n):
        return np.frombuffer(self.mm, dtype="<f4", count=n, offset=off).astype(f32)

    def q8(self, off, M, K):
        """(int8 [M, K], float32 block scales [M, K/32])"""
        nb = K // 32
        ss = 2 if self.fp16 else 4
        raw = np.frombuffer(self.mm, dtype=np.uint8, count=M * (K + nb * ss), offset=off).reshape(M, K + nb * ss)
        q = raw[:, :K].view(np.int8)
        sc = np.ascontiguousarray(raw[:, K:]).view("<f2" if self.fp16 else "<f4").astype(f32)
        return q, sc

    def q4(self, off, M, K):
        """A Q4_0 matrix as q8 gives it: (int8 code - 8 [M, K], float32 block
        scales [M, K/32]). Row: K/2 bytes of codes, byte j of 64-weight group g
        = weight 64g+j (low nibble) | weight 64g+32+j (high nibble); K/32 fp16."""
        raw = np.frombuffer(self.mm, dtype=np.uint8, count=M * (K // 2 + K // 16), offset=off)
        raw = raw.reshape(M, K // 2 + K // 16)
        c = raw[:, :K // 2].reshape(M, K // 64, 1, 32)
        q = np.concatenate([c & 15, c >> 4], axis=2).reshape(M, K).astype(np.int8) - np.int8(8)
        sc = np.ascontiguousarray(raw[:, K // 2:]).view("<f2").astype(f32)
        return q, sc

    def reset(self):
        for d in self.layers:
            if d["type"] == 0:
                d["K"], d["V"] = [], []
            else:
                d["S"] = np.zeros((self.LH, self.LD, self.LD), f32)
                d["cs"] = np.zeros((self.CK - 1, self.C), f32)

    def matmul(self, W, x):
        q, sc = W
        M, K = q.shape
        nb = K // 32
        xb = x.astype(f32).reshape(nb, 32)
        if self.act_quant:
            amax = np.abs(xb).max(1)
            xs = (amax / f32(127.0)).astype(f32)
            inv = np.where(amax > 0, f32(127.0) / np.where(amax > 0, amax, 1), 0).astype(f32)
            xq = np.rint(xb * inv[:, None]).astype(np.int32)
            dots = np.einsum("mbk,bk->mb", q.reshape(M, nb, 32).astype(np.int32), xq)
            return (dots.astype(f32) * (sc * xs[None, :])).sum(1, dtype=np.float64).astype(f32)
        w = q.reshape(M, nb, 32).astype(f32) * sc[:, :, None]
        return (w.reshape(M, K).astype(np.float64) @ x.astype(np.float64)).astype(f32)

    def row(self, W, r):
        q, sc = W
        return (q[r].reshape(-1, 32).astype(f32) * sc[r][:, None]).reshape(-1)

    def rms(self, x, w):
        x = x.astype(f32)
        return (x / np.sqrt(np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + self.eps) * w).astype(f32)

    @staticmethod
    def silu(x):
        return (x / (1.0 + np.exp(-x.astype(np.float64)))).astype(f32)

    @staticmethod
    def sigmoid(x):
        return (1.0 / (1.0 + np.exp(-x.astype(np.float64))))

    def full_attn(self, d, n, pos):
        p = self.matmul(d["proj"], n)
        q = p[:self.qd].reshape(self.H, self.hd)
        k = p[self.qd:self.qd + self.kvd].reshape(self.KV, self.hd)
        v = p[self.qd + self.kvd:self.qd + 2 * self.kvd].reshape(self.KV, self.hd)
        q, k = self.rms(q, d["qn"]), self.rms(k, d["kn"])
        ang = pos * self.inv_freq
        c, s = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
        half = self.rot // 2

        def rope(x):
            x = x.copy()
            x1, x2 = x[:, :half].copy(), x[:, half:self.rot].copy()
            x[:, :half] = x1 * c - x2 * s
            x[:, half:self.rot] = x2 * c + x1 * s
            return x
        q, k = rope(q), rope(k)
        d["K"].append(k)
        d["V"].append(v)
        Kc, Vc = np.stack(d["K"], 1), np.stack(d["V"], 1)
        o = np.empty((self.H, self.hd), f32)
        g = self.H // self.KV
        for h in range(self.H):
            sc = (Kc[h // g] @ q[h]) * f32(1.0 / np.sqrt(f32(self.hd)))
            pr = np.exp(sc - sc.max())
            pr /= pr.sum()
            o[h] = pr @ Vc[h // g]
        o = o.reshape(-1)
        if self.gate:
            o = (o * self.sigmoid(p[self.qd + 2 * self.kvd:])).astype(f32)
        return self.matmul(d["out"], o)

    def delta_net(self, d, n):
        LH, LD = self.LH, self.LD
        p = self.matmul(d["proj"], n)
        mixed, z = p[:self.C], p[self.C:].reshape(LH, LD)
        b = d["b"].astype(np.float64) @ n.astype(np.float64)
        a = d["a"].astype(np.float64) @ n.astype(np.float64)
        win = np.concatenate([d["cs"], mixed[None]], 0)             # [conv_k, C], oldest first
        y = self.silu((win * d["conv"]).sum(0))
        d["cs"] = win[1:]
        q = y[:self.kd].reshape(self.LK, LD)
        k = y[self.kd:2 * self.kd].reshape(self.LK, LD)
        v = y[2 * self.kd:].reshape(LH, LD)
        l2 = lambda x: x / np.sqrt((x.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6)
        q = (l2(q) / np.sqrt(LD)).astype(f32)
        k = l2(k).astype(f32)
        if LH != self.LK:                                           # value head h reads key head h // (LH / LK)
            q, k = np.repeat(q, LH // self.LK, axis=0), np.repeat(k, LH // self.LK, axis=0)
        beta = self.sigmoid(b)
        sp = a + d["dtb"].astype(np.float64)
        sp = np.where(sp > 20, sp, np.log1p(np.exp(np.minimum(sp, 20))))
        dec = np.exp(d["nA"].astype(np.float64) * sp)
        o = np.empty((LH, LD), f32)
        for h in range(LH):                                         # S[h]: [key, value]
            S = d["S"][h].astype(np.float64) * dec[h]
            kv = S.T @ k[h]
            delta = (v[h] - kv) * beta[h]
            S = S + np.outer(k[h], delta)
            d["S"][h] = S.astype(f32)
            o[h] = (S.T @ q[h]).astype(f32)
        on = self.rms(o, d["nw"]) * self.silu(z)                    # (norm * w) * silu(z)
        return self.matmul(d["out"], on.reshape(-1).astype(f32))

    def step(self, tok, pos, want_logits=True, taps=None):
        if pos == 0:
            self.reset()
        x = self.row(self.emb, tok)
        for d in self.layers:
            n = self.rms(x, d["inn"])
            x = x + (self.full_attn(d, n, pos) if d["type"] == 0 else self.delta_net(d, n))
            n = self.rms(x, d["post"])
            gu = self.matmul(d["gu"], n)
            x = x + self.matmul(d["dn"], self.silu(gu[:self.hid]) * gu[self.hid:])
            if taps is not None:
                x64 = x.astype(np.float64)
                taps.append((float(x64.sum()), float(np.abs(x64).sum()), float((x64 * x64).sum())))
        return self.matmul(self.lm, self.rms(x, self.fn)) if want_logits else None

    def run(self, prompt, n_gen, taps=False):
        """(logits after the prompt, greedy ids, top-2 gap of each pick)"""
        lg = None
        for pos, t in enumerate(prompt):
            tp = [] if taps else None
            lg = self.step(t, pos, pos == len(prompt) - 1, tp)
            if taps:
                for l, v in enumerate(tp):
                    print(f"TAP p={pos} l={l} sum={v[0]:.6e} abs={v[1]:.6e} sq={v[2]:.6e}")
        first = lg
        gen, gaps = [], []
        pos = len(prompt)
        while len(gen) < n_gen and pos < self.max_seq:
            top = np.argsort(-lg[:self.limit])[:2]
            tok = int(top[0])
            gaps.append(float(lg[top[0]] - lg[top[1]]) / float(lg.max() - lg.min()))
            if tok in self.eos:
                break
            gen.append(tok)
            if len(gen) == n_gen:
                break
            lg = self.step(tok, pos)
            pos += 1
        return first, gen, gaps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", help="comma separated prompt token ids")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--engine", help="engine command (binary, optionally behind a runner)")
    ap.add_argument("--engine-args", default="", help="extra engine arguments")
    ap.add_argument("--tol", type=float, default=2e-3)
    ap.add_argument("--tok-tol", type=float, default=0.02)
    ap.add_argument("--no-act-quant", action="store_true", help="float activations (no Q8_0 input quantization)")
    ap.add_argument("--taps", action="store_true")
    ap.add_argument("--golden-out", help="with --engine: write a golden file for verify_qwen35_real.sh")
    a = ap.parse_args()
    m = Model(a.model, act_quant=not a.no_act_quant)
    if not a.engine:
        if not a.tokens:
            sys.exit("--tokens is needed without --engine")
        prompt = [int(x) for x in a.tokens.split(",")]
        _, gen, _ = m.run(prompt, a.n, a.taps)
        print("GEN_TOKENS:" + ",".join(map(str, gen)))
        return 0
    with tempfile.TemporaryDirectory() as td:
        dump = os.path.join(td, "logits.bin")
        cmd = shlex.split(a.engine) + ["-m", a.model, "-n", str(a.n), "-t", "1", "--print-tokens",
                                       "--dump-logits", dump] + shlex.split(a.engine_args)
        cmd += ["--tokens", a.tokens] if a.tokens else ["-p", a.prompt]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err = r.stderr.decode("utf-8", "replace")
        if r.returncode != 0:
            sys.exit(f"engine failed ({r.returncode}): {err[-400:]}")
        eng_logits = np.fromfile(dump, dtype="<f4")
    line = lambda key: next(l for l in err.splitlines() if l.startswith(key))[len(key):]
    prompt = [int(x) for x in line("PROMPT_TOKENS:").split(",")]
    g = line("GEN_TOKENS:")
    eng_gen = [int(x) for x in g.split(",")] if g else []
    if a.golden_out:
        import json
        lg = None
        for pos, t in enumerate(prompt):
            lg = m.step(t, pos, pos == len(prompt) - 1)
        top = [int(i) for i in np.argsort(-lg[:m.limit])[:5]]
        forced = []
        pos = len(prompt)
        cur = lg
        for _ in range(16):
            forced.append(int(np.argmax(cur[:m.limit])))
            cur = m.step(forced[-1], pos)
            pos += 1
        n_eos = next((i for i, t in enumerate(forced) if t in m.eos), len(forced))
        with open(a.golden_out, "w") as f:
            json.dump(dict(model=os.path.basename(a.model), dtype="numpy reference of the .asmbin weights",
                           prompt_text=f"<|im_start|>user\n{a.prompt}<|im_end|>\n<|im_start|>assistant\n"
                                       "<think>\n\n</think>\n\n",
                           prompt_token_ids=prompt, generated_token_ids=forced,
                           first_eos_index_in_generated=n_eos,
                           first_position_top5=[dict(id=i, token="", logit=float(lg[i])) for i in top]), f, indent=1)
        print(f"wrote {a.golden_out}: {len(prompt)} prompt ids, 16 forced ids, first EOS at index {n_eos}")
        return 0
    first, gen, gaps = m.run(prompt, a.n)
    ok = True
    if eng_logits.shape != first.shape:
        print(f"FAIL logits: engine wrote {eng_logits.size} values, vocabulary is {first.size}")
        return 1
    rng = float(first.max() - first.min())
    diff = float(np.abs(eng_logits - first).max()) / rng
    cos = float(np.dot(eng_logits.astype(np.float64), first.astype(np.float64))
                / (np.linalg.norm(eng_logits.astype(np.float64)) * np.linalg.norm(first.astype(np.float64))))
    if not diff <= a.tol:
        ok = False
    print(f"{'PASS' if diff <= a.tol else 'FAIL'} logits after {len(prompt)} prompt tokens: max |diff| / range = "
          f"{diff:.2e} (tol {a.tol:g}), cosine {cos:.9f}")
    same = 0
    note = ""
    for i in range(max(len(gen), len(eng_gen))):
        if i < len(gen) and i < len(eng_gen) and gen[i] == eng_gen[i]:
            same += 1
            continue
        if i < len(gaps) and gaps[i] < a.tok_tol:
            note = f" (stopped at token {i}: the reference's top two logits differ by {gaps[i]:.1e} of the range)"
        else:
            ok = False
            note = f" (token {i}: engine {eng_gen[i:i + 1]}, reference {gen[i:i + 1]})"
        break
    print(f"{'PASS' if ok else 'FAIL'} generated ids: {same} of {len(eng_gen)} compared equal{note}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
