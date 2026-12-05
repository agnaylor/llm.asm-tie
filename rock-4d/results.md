# Measured results

Board: Radxa ROCK 4D, RK3576, 4x Cortex-A72 (2.2 GHz) + 4x Cortex-A53,
8 GB. Armbian 26.11.4, kernel `7.3.6-edge-rockchip64`, CPU governor
`performance`, `/dev/cpu_dma_latency` held by charsiu. Board temperature
80-84 °C under sustained decode.

## CPU

Qwen3-0.6B, `--raw`, prompt
`"Write a long list of numbered facts about the solar system: 1."`,
128 generated tokens, `build/rock-4d/a64/fast/asm-llm`
(`A64_PORTABLE=1`, `A64_CHUNKS_PER_THREAD=32`, `Q8_VARIANT=15`).
Threads 1/2/4 are pinned to CPUs 4-7 (A72 cluster); 7/8 use all CPUs.

| Weights | 1T | 2T | 4T | 7T | 8T | file size |
|---|---:|---:|---:|---:|---:|---:|
| **Q4_0 + Q4 LM head** | **5.87** | **11.25** | **18.62** | **21.88** | **20.26** | 329 MiB |
| Q4_0 + Q8 LM head | - | - | - | 17.67 | - | 404 MiB |
| Q4_K + Q8 LM head | 4.85 | 9.17 | 14.60 | 17.53 | 16.82 | 404 MiB |
| Q8_0 | 4.74 | 8.78 | 10.68 | 13.53 | 11.65 | 614 MiB |

Reference points:

| Engine | Weights | Threads | tok/s |
|---|---|---:|---:|
| Raspberry Pi 5 (issue #76) | Qwen3-0.6B Q8_0 | 1 / 2 / 4 | 15.82 / 18.84 / 16.26 |
| llama.cpp b12894 | Qwen3-0.6B Q4_0 | 4 | 17.29 |
| This engine, ROCK 4D | Qwen3-0.6B Q4_0 + Q4 LM head | 7 | **21.88** |

`-t 7` is the board's sweet spot: it uses seven of the eight CPUs and
avoids the oversubscribed `-t 8`/`-t 16` behaviour. The A72-only `-t 4`
(18.6 tok/s) is still faster than the Pi 5's best 2-thread result.

The default `A64_CHUNKS_PER_THREAD=4` costs ~30% on this board: the
dynamic claim loop does an LL/SC round trip per chunk, and A72's exclusive
monitor is expensive. Setting `A64_CHUNKS_PER_THREAD=32` (fewer, larger
chunks) took Q4_0 from 15.2 to 21.9 tok/s at `-t 7`.

## NPU

`charsiu bench`, Qwen3-0.6B Q4_0 GGUF, 4 threads pinned to the A72 cluster
(`charsiu` default), 64 generated tokens:

| Configuration | tok/s | Quality |
|---|---:|---|
| int4, default 1024-wide group | 27.3 | incoherent |
| **int4, 256-wide group** | **20.7** | usable raw completion |
| int4, 256-wide group + int8 first 2 layers | 18.7 | slightly better |
| all-int8 (`CHARSIU_NPU_INT8_LAYERS=0-27`) | 10.2 | coherent |
| ffn-int4 (`CHARSIU_NPU_W4_ONLY=ffn`) | 12.2 | coherent |

Llama-3.2-1B int4, default chat template:

| Configuration | tok/s | Quality |
|---|---:|---|
| **int4, default 1024-wide group** | **20.1** | coherent chat |

Why Qwen3 int4 needs a narrower group: charsiu's NPU int4 format carries
one scale per group of K, not GGUF's one per 32 weights. The default 1024
costs the 0.6B model ~81.5 perplexity (vs 43.7 for llama.cpp Q4_0). Group
256 recovers usable text at ~20.7 tok/s. The Qwen3 chat template still
repeats tokens at int4; use `-p` raw completion. Llama-3.2-1B is the
coherent chat model at the default group (perplexity 33.3).

## Notes

- The CPU Q4_0 files use standard per-32-weight block scales, not the
  NPU's per-1024 group format; quality is normal llama.cpp Q4_0.
- `Q4_0 + Q4 LM head` is the fastest CPU file. On the sampled prompts it
  stays coherent (`The capital of France is **Paris**.`,
  `17 * 23 = 391`, a correct three-sentence CPU-cache explanation).
- The exact portable build is bit-identical to the x86 engine (measured
  here on Q8; it runs Q4 models too, with the default build's bytes);
  the fast build trades a different float summation order for speed, like
  the x86 fast kernel.
- Run-to-run variance is about 2-3%; the numbers above are single runs
  after a warm-up, on a board at 80-84 °C.
