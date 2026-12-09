# Benchmarks against llama.cpp

Decode throughput in tok/s, this engine / llama.cpp, Q8_0 unless a section says otherwise ([Q4 weights](#graviton-qwen3-with-q4-weights)). Median of 3 interleaved rounds. How the numbers were taken: [Method](#method). What limits them: [Where llama.cpp wins or ties, and other caveats](#where-llamacpp-wins-or-ties-and-other-caveats).

This engine alone: [Time to first response (TTFR)](#time-to-first-response-ttfr) per Graviton generation, and [Thread count and instance size](#thread-count-and-instance-size) on Graviton4 and Graviton5.

## Qwen3-Next-80B-A3B, December 2026

Unsloth's Q4_K_M file (48.5 GB), 16 threads, a 492-token prompt (`scripts/bench/prompt.txt`) and 64 tokens written after it in one run; llama.cpp b12855 `llama-bench -p 492` and `-n 64 -d 492` on the same instance. Median of 2 interleaved rounds, tok/s, TIE / llama.cpp; A/A (TIE's second run in each round) within 1.1%.

| Machine | TIE mode | Prompt | Writing |
|---|---|---:|---:|
| r7g.4xlarge (Graviton3) | `--fast` | 105.2 / 92.3 (1.14x) | 43.8 / 34.4 (1.27x) |
| r7g.4xlarge (Graviton3) | `--exact` | 99.9 / 92.3 (1.08x) | 43.7 / 34.4 (1.27x) |
| r7i.4xlarge (Sapphire Rapids) | `--fast-prompt` | 169.6 / 131.6 (1.29x) | 29.1 / 22.2 (1.31x) |
| r7i.4xlarge (Sapphire Rapids) | `--fast-native` | 169.3 / 131.6 (1.29x) | 29.2 / 22.2 (1.32x) |
| r7i.4xlarge (Sapphire Rapids) | `--exact` | 164.8 / 131.6 (1.25x) | 29.2 / 22.2 (1.32x) |
| r7a.4xlarge (AMD Zen 4) | `--fast-prompt` | 193.3 / 155.9 (1.24x) | 22.3 / 18.9 (1.18x) |

- On x86 a chunk of 128 tokens with 10 experts a token has 1,280 (token, expert) pairs; with the old limit of 1,024 the prompt took the per-expert path: 124.9 tok/s exact (0.96x llama.cpp on a first r7i). Raising `MOE_PMAX` to 2,048 brought it to 155.9 there with the same bytes.
- x86 fast mode's Q4_K expert rows in a prompt chunk went expert by expert (`q4kf`, one expert's tokens at a time): `--fast-prompt` read 111.0 tok/s (0.84x llama.cpp). llama.cpp's `mul_mat_id` runs each expert's rows once over every token routed to it, with the inputs rounded to 8 bits per 256 values (q8_K). Fast mode now does the same through the pool-job path exact mode already used (`moe_pj`), with fast mode's Q4_K kernel: 169.6 tok/s (1.29x). On AMD Zen 4 (r7a.4xlarge, VNNI without AMX) `--fast-prompt` went from 111.9 (0.72x) to 193.3 (1.24x). Exact mode's bytes are unchanged.
- Qwen3.6-35B-A3B UD-Q4_K_M on the same instance, `--fast-prompt` before / after: prompt 146.4 / 202.8 tok/s (0.90x / 1.24x llama.cpp's 163.2), writing 29.4 / 29.5; `--exact` 203.5 / 203.0, unchanged.
- Spot instances, us-west-2c (the r7a.4xlarge us-west-2a), one run of each binary per round.

## Speculative decoding, December 2026

Greedy decode with a draft model ([server/README.md](../server/README.md#speculative-decoding)): tok/s from the first written token to the last, the target alone (GENERATE) / with Qwen3-0.6B Q8_0 as draft (SPEC steps, `aarch64/tests/spec_test.py`), 3 chat and extraction prompts, 48 to 96 tokens, the same tokens in both. GitHub runners with 4 vCPUs at 4 threads; the x86 runner's CPU differed from run to run (runs 47967911325, 47969747158, 47971813117, 47975631161).

| runner | target | k = 4 | measured k (`--adapt`, up to 4) | acceptance (k = 4) |
|---|---|---:|---:|---:|
| x86, Xeon 6975P-C | Qwen3-8B Q4_K_M | 5.07 / 7.78 (1.53×) | | 51% |
| x86, EPYC 9V74 (Zen 4) | Qwen3-8B Q4_K_M | 5.52 / 6.56 (1.19×) | | 51% |
| x86, EPYC 9V45 (Zen 5) | Qwen3-8B Q4_K_M | 7.61 / 8.40 (1.10×) | | 51% |
| x86, EPYC 7763 (Zen 3, no AVX-512) | Qwen3-8B Q4_K_M | 5.67 / 3.89 (0.69×) | 5.61 / 5.46 (0.97×) | 50% |
| x86, EPYC 7763 | Qwen3-1.7B Q8_0 | 20.15 / 14.14 (0.70×) | 19.93 / 16.97 (0.85×) | 55% |
| arm64, Neoverse N2 | Qwen3-8B Q4_K_M | 7.46 / 5.21 (0.70×) | 7.44 / 7.29 (0.98×) | 50% |
| arm64, Neoverse N2 | Qwen3-1.7B Q8_0 | 25.21 / 20.08 (0.80×) | 25.33 / 22.33 (0.88×) | 55% |

What a verify pass costs decides it: the time of a pass over g and k drafts, as a multiple of one step (one token), 4 threads, median of 9:

| runner | target | k = 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| x86, EPYC 9V74 (Zen 4) | Qwen3-8B Q4_K_M | 1.93 | 2.01 | 2.19 | 2.20 | 2.41 | 2.40 | 2.52 |
| x86, EPYC 9V74 (Zen 4) | Qwen3-1.7B Q8_0 | 2.62 | 2.62 | 2.63 | 2.65 | 2.64 | 2.67 | 2.67 |
| arm64, Neoverse N2 | Qwen3-8B Q4_K_M | 1.79 | 2.50 | 3.22 | 4.00 | 4.70 | 5.43 | 6.17 |
| arm64, Neoverse N2 | Qwen3-1.7B Q8_0 | 1.36 | 1.69 | 2.05 | 2.43 | 2.75 | 3.06 | 3.37 |

- On ARM a Q4_K pass costs nearly one step per token: the exact Q4_K kernels for several tokens (one vector at a time below 4 tokens, `q4cm` in groups of 8 from 4 on) are bound by their arithmetic at this size, so drafts barely pay there; Q8_0 passes share the weight reads. A cheaper exact Q4_K kernel for 2 to 8 tokens is what would make speculation pay for Q4_K_M targets on ARM.
- On x86 with AVX-512 a pass costs about two steps from 2 tokens on, whatever k, so k of 4 to 7 pays when the draft's tokens are often right; without AVX-512 (Zen 3) it did not pay at k = 4.
- With measured k the server never falls far below the target alone: where drafts do not pay it settles on 0 (the target alone) and tries a neighbour now and then.

16 vCPUs, us-west-2 Spot, December 7: Graviton4 m8g.4xlarge and Xeon Platinum 8488C c7i.4xlarge, target and draft workers at 16 threads each. 6 chat, extraction and code prompts, up to 128 tokens; per prompt the median of 3 interleaved runs (target alone, then with draft); the table gives all tokens over all median times, target alone / with draft. Every row gave the target's own tokens. Draft Qwen3-0.6B Q8_0 unless noted; p = `--pmin` (the server's `DRAFT_P_MIN`).

| target | k | Graviton4 | Xeon 8488C | acceptance |
|---|---|---:|---:|---:|
| Qwen3-8B Q4_K_M | 2 | 40.08 / 38.38 (0.96×) | 18.18 / 21.64 (1.19×) | 68% |
| Qwen3-8B Q4_K_M | 3 | 40.07 / 36.59 (0.91×) | 18.18 / 23.79 (1.31×) | 62% |
| Qwen3-8B Q4_K_M | 4 | 39.99 / 35.65 (0.89×) | 18.04 / 22.78 (1.26×) | 54% |
| Qwen3-8B Q4_K_M | 7 | 40.05 / 37.91 (0.95×) | 17.86 / 22.31 (1.25×) | 42% |
| Qwen3-8B Q4_K_M | 6, p 0.6 | 40.11 / 43.89 (1.09×) | 18.13 / 26.46 (1.46×) | 76% |
| Qwen3-8B Q4_K_M | 8, p 0.6 | 40.04 / 40.77 (1.02×) | 18.09 / 26.02 (1.44×) | 73% |
| Qwen3-8B Q4_K_M | measured, up to 6, p 0.6 | 40.05 / 41.66 (1.04×) | 18.19 / 21.30 (1.17×) | |
| Qwen3-8B Q4_K_M | 4, draft Qwen3-1.7B Q8_0 | 40.13 / 31.11 (0.78×) | 17.67 / 17.85 (1.01×) | 62% |
| Qwen3-14B Q4_K_M | 2 | 22.62 / 22.30 (0.99×) | 10.13 / 14.49 (1.43×) | 69% |
| Qwen3-14B Q4_K_M | 3 | 22.62 / 20.71 (0.92×) | 10.07 / 15.02 (1.49×) | 59% |
| Qwen3-14B Q4_K_M | 4 | 22.68 / 21.08 (0.93×) | 9.98 / 15.73 (1.58×) | 53% |
| Qwen3-14B Q4_K_M | 7 | 22.61 / 22.02 (0.97×) | 10.12 / 15.33 (1.51×) | 40% |
| Qwen3-14B Q4_K_M | 6, p 0.6 | 22.69 / 26.46 (1.17×) | 10.11 / 17.32 (1.71×) | 74% |
| Qwen3-14B Q4_K_M | 8, p 0.6 | 22.67 / 24.25 (1.07×) | 10.14 / 17.65 (1.74×) | 71% |
| Qwen3-14B Q4_K_M | measured, up to 6, p 0.6 | 22.61 / 23.49 (1.04×) | 10.13 / 13.08 (1.29×) | |
| Qwen3-14B Q4_K_M | 4, draft Qwen3-1.7B Q8_0 | 22.62 / 19.71 (0.87×) | 10.15 / 13.82 (1.36×) | 61% |
| Qwen3-8B Q8_0 | 4 | 29.94 / 41.85 (1.40×) | 12.44 / 18.99 (1.53×) | 52% |
| Qwen3-8B Q8_0 | 6 | 29.97 / 39.09 (1.30×) | 12.44 / 19.71 (1.59×) | 42% |
| Qwen3-8B Q8_0 | 6, p 0.6 | 29.97 / 47.07 (1.57×) | 12.44 / 20.66 (1.66×) | 75% |
| Qwen3-8B Q8_0 | 8, p 0.6 | 29.88 / 46.88 (1.57×) | 12.45 / 21.11 (1.70×) | 71% |
| Qwen3-8B Q8_0 | measured, up to 6, p 0.6 | 29.94 / 42.83 (1.43×) | 12.45 / 16.98 (1.36×) | |
| Qwen3.6-35B-A3B UD-Q4_K_M, draft Qwen3.5-0.8B Q8_0 | 3 | 61.09 / 56.45 (0.92×) | | 64% |
| Qwen3.6-35B-A3B UD-Q4_K_M, draft Qwen3.5-0.8B Q8_0 | 4, p 0.6 | 61.26 / 58.70 (0.96×) | | 90% |

- k = 6 with p 0.6 was the best or near-best fixed setting on both instances: drafting stops at the first token the draft gives less than 0.6, so long runs are tried where the draft is sure and wasted passes are few. These are the server's defaults (`DRAFT_K=6`, `DRAFT_P_MIN=0.6`).
- Measured k stayed at or above the target alone but well under the best fixed k, so it stays opt-in (`DRAFT_ADAPT=1`).
- Qwen3.6-35B-A3B decodes at about 61 tok/s alone; slower with a draft at both settings tried, even at 90% acceptance. Not broken down further; the likely causes are that a 0.8B draft step is large next to a 3B-active target step, and that a pass over several tokens reads more experts than one step.
- The x86 build does not draft for Qwen3.5 / Qwen3.6 targets (no DeltaNet rollback there; the target reports k = 0), so that row has no x86 number.
- Not measured: an EPYC instance at 16 threads (no c7a Spot capacity that day; EPYC only on the 4-vCPU runners above), against llama.cpp's speculative decoding.

## Long contexts, December 2026

What stopped long prompts before this change, all on the engines' own side (`scripts/load/longctx.py` drives the worker as the server does):

- A prompt held at most 8,192 tokens whatever `-c` said (`MAX_PROMPT_TOKENS`: `-p`, `--tokens`, a worker request), and a worker frame at most 65,536 bytes.
- A TEXT segment, which is how the server sends message text, needed as many free slots as it had bytes, so one request carried at most about 8 KB of text (some 2,500 tokens of English); longer chats came back 400 `context_length_exceeded`. A 12,288-token request of text: refused (error 8) on Graviton4, where the same text goes through in one request now.
- Context itself was not the limit: a GGUF file's `context_length` is honoured (Qwen3 40,960, Qwen3.6 262,144) and `-c` sizes the cache. Neither was attention: positions are split into chunks of 512 across the threads, and prompt chunks walk K and V once per 8 tokens.
- Memory: the cache is 32-bit floats in exact mode, the default (Qwen3-8B 288 KiB a token for K and V, 9 GiB at 32k; Qwen3-14B 320 KiB, 10 GiB; `--kv q8` takes 17/64 of that). On a 16 GiB machine Qwen3-14B Q4_K_M with a 32-bit cache ran out of memory between 16k and 32k tokens; with `--kv q8` it held 16.7k tokens in 11.5 GiB.

Graviton4 (m8g.4xlarge, 16 vCPU, 16 threads), Qwen3-8B Q4_K_M, one context filled to each depth in turn, exact mode, one machine; prompt tok/s / decode tok/s / peak RSS (the 16-bit run at 31k was lost to a Spot interruption):

| Depth | 32-bit | 16-bit | 8-bit |
|---:|---:|---:|---:|
| 3,869 | 115.2 / 27.9 / 6.8 GiB | 114.1 / 31.6 / 6.3 GiB | 113.2 / 30.4 / 6.0 GiB |
| 8,146 | 70.8 / 20.8 / 8.1 GiB | 69.7 / 24.5 / 6.9 GiB | 68.6 / 21.8 / 6.4 GiB |
| 16,632 | 44.4 / 13.8 / 10.6 GiB | 43.4 / 16.9 / 8.3 GiB | 42.5 / 15.7 / 7.2 GiB |
| 31,261 | 26.4 / 8.7 / 14.9 GiB | | 25.2 / 10.1 / 8.5 GiB |

At 31k tokens the 8-bit cache takes 6.3 GiB less than the 32-bit one and decodes 16% faster; prompts read 4% slower. The 16-bit cache stays ahead of it in decode on ARM (7% at 16k).

Qwen3.6-35B-A3B UD-Q4_K_M (its attention layers keep a 32-bit cache: 40 KiB a token, 5 GiB at 128k), Graviton3 (r7g.4xlarge, 16 threads), exact mode, one context:

| Depth | prompt tok/s | decode tok/s | peak RSS |
|---:|---:|---:|---:|
| 3,933 | 132.8 | 43.9 | 24.7 GiB |
| 16,496 | 94.8 | 30.2 | 25.3 GiB |
| 31,521 | 63.7 | 23.3 | 26.1 GiB |
| 73,870 | 37.6 | 13.5 | 28.2 GiB |

The step to 131k tokens was lost to a Spot interruption; at 73,870 tokens the cache is 2.9 GiB, and reading the prompt is what grows (attention over all earlier positions).

Qwen3-8B Q4_K_M, one context filled to each depth in turn, exact mode, all on one 4-vCPU GitHub runner per architecture (run 47989681020); prompt tok/s is the speed of reading the text added since the depth before, decode tok/s is 32 tokens written at that depth, peak RSS after it:

| Machine | Depth | 32-bit (main) | 32-bit | 16-bit | 8-bit |
|---|---:|---:|---:|---:|---:|
| Neoverse V3, 4 vCPU | 4k to 5k | 28.1 / 6.60 / 6.8 GiB | 26.2 / 6.24 / 7.2 GiB | 23.2 / 6.47 / 6.5 GiB | 24.8 / 6.22 / 6.1 GiB |
| | 8k | 17.9 / 5.16 / 8.1 GiB | 17.1 / 4.93 / 8.1 GiB | 14.1 / 5.26 / 7.0 GiB | 15.6 / 5.14 / 6.4 GiB |
| | 16k | 11.5 / 3.11 / 10.5 GiB | 11.5 / 3.21 / 10.5 GiB | 9.1 / 3.47 / 8.2 GiB | 10.3 / 3.17 / 7.2 GiB |
| Xeon 6975P, 4 vCPU | 4k to 5k | 47.6 / 4.07 / 6.8 GiB | 43.0 / 3.82 / 7.1 GiB | 44.7 / 4.29 / 6.4 GiB | 44.1 / 4.46 / 6.1 GiB |
| | 8k | 29.3 / 3.22 / 8.0 GiB | 27.6 / 3.18 / 8.0 GiB | 28.6 / 3.75 / 6.9 GiB | 27.0 / 3.98 / 6.3 GiB |
| | 16k | 18.7 / 2.30 / 10.4 GiB | 18.9 / 2.32 / 10.4 GiB | 19.4 / 2.88 / 8.2 GiB | 18.7 / 3.17 / 7.1 GiB |

Each cell is prompt tok/s / decode tok/s / peak RSS. "main" is the engine before the change, fed in requests of 1,900 tokens (its limit), so its first depth is 4,000 tokens where the others' is 5,074; the 32-bit columns agree within run-to-run noise at 8k and 16k. The 8-bit cache saves 3.3 GiB at 16k on both. On x86 it decodes 37% faster than the 32-bit cache at 16k (10% faster than 16-bit) at the same prompt speed. On ARM its widening costs: prompts 10% slower than 32-bit at 16k (13% faster than 16-bit), decode level with 32-bit and 9% behind 16-bit.

Retrieval at depth (`longctx.py needle`, run 48016531897, 4-vCPU runners, exact mode, one request each; [VERIFICATION.md](VERIFICATION.md#8-bit-kv-cache)):

| Machine | Model, cache | Tokens | Depth | Found | Prompt tok/s | Peak RSS |
|---|---|---:|---|---|---:|---:|
| x86 runner | Qwen3-8B Q4_K_M, 8-bit | 29,366 | 10%, 90% | both | 16.9 | 8.30 GiB |
| ARM runner | Qwen3-8B Q4_K_M, 8-bit | 29,366 | 50% | yes | 5.6 | 8.29 GiB |
| ARM runner | Qwen3-8B Q4_K_M, 32-bit | 15,174 | 50% | yes | 7.7 | 10.03 GiB |
| ARM runner | Qwen3-14B Q4_K_M, 8-bit | 15,174 | 90% | yes | 4.0 | 11.31 GiB |

Prompt tok/s here is the whole prompt in one request, so it is lower than the per-step figures above.


### Reading the 8-bit cache as llama.cpp does, YaRN, 64k and 128k

`--kv q8` now reads K as int8 dot products against a quantized query ([USAGE.md](USAGE.md#exact-and-fast-mode)); the 8-bit columns above are the earlier version, which widened every value. Qwen3-8B Q4_K_M, one context filled to each depth in turn, exact mode, main and this change on one 4-vCPU GitHub runner per architecture (runs 48099541361 for ARM, 48125515375 for x86, before the rebase onto 4bea64c; prompt tok/s / decode tok/s):

| Machine | Depth | 8-bit, main | 8-bit, int8 dots | 16-bit |
|---|---:|---:|---:|---:|
| Neoverse N2, 4 vCPU | 7,653 | 8.8 / 4.39 | 9.4 / 5.06 | 8.6 / 4.82 |
| | 16,389 | 6.2 / 2.98 | 7.0 / 3.52 | 5.7 / 3.16 |
| Xeon 6975P, 4 vCPU | 7,653 | 37.1 / 4.16 | 40.8 / 4.08 | 38.8 / 3.91 |
| | 16,389 | 19.5 / 3.26 | 22.7 / 3.31 | 19.4 / 2.90 |

On ARM the int8 dot products decode 18% faster than the widened rows at 16k and 11% faster than the 16-bit cache, and read prompts 13% faster; on x86 (prompt chunks on AVX-512 VNNI) prompts read 16% faster at 16k and decode is level (-2% at 8k, +1.5% at 16k, one run each). Peak RSS is the same as before.

Retrieval and speed at 64k and 128k (`longctx.py needle`, one request each, the code at half depth, exact mode, Graviton4 (m8g.8xlarge or c8g.8xlarge, 32 vCPU, 32 threads); prompt tok/s is the whole prompt in one request, decode tok/s the 24 tokens of the answer at that depth):

| Model, cache | Tokens | Found | Prompt tok/s | Decode tok/s | Peak RSS |
|---|---:|---|---:|---:|---:|
| Qwen3-8B-128K Q4_K_M, 8-bit (m8g.8xlarge) | 60,331 | yes | 56.1 | 13.48 | 11.24 GiB |
| Qwen3-8B-128K Q4_K_M, 8-bit (c8g.8xlarge) | 125,704 | yes | 29.4 | 6.27 | 17.28 GiB |
| Qwen3.6-35B-A3B UD-Q4_K_M, 32-bit in its 10 attention layers (c8g.8xlarge) | 127,898 | yes | 72.2 | 12.78 | 30.85 GiB |

Qwen3-8B here is Unsloth's Qwen3-8B-128K Q4_K_M file, which asks for YaRN (factor 4 over 32,768 positions, [MODELS.md](MODELS.md#gguf)).

## AMD `--fast-native`, December 2026

`--fast-native` ([USAGE.md](USAGE.md#exact-and-fast-mode)) is `--fast-prompt`, and while generating it reads a GGUF file's Q6_K matrices, and the q|k|v groups whose attn_v is Q6_K next to Q4_K attn_q and attn_k, as the file's rows (6.56 and 4.5 bits a weight) instead of the 8.5-bit rows they become at load. A Q4_K_M file has them in half its layers (attn_v, ffn_down) and as its LM head, so each generated token reads about as many bytes as llama.cpp's. The server turns it on by itself on AMD CPUs with AVX-512 VNNI. Decode tok/s writing 64 tokens after a one-word prompt and after one of about 2,300 tokens (`-c 8192`), all 16 vCPUs, best of 5 interleaved rounds: main's server mode (`--fast-prompt`) / `--fast-native` / llama.cpp b12855 `llama-bench -t 16` at depth 0 or 2,048, the faster of `-fa 0` and `-fa 1`, on the same instance:

| instance | model | no context | ~2,300 tokens |
|---|---|---:|---:|
| c7a.4xlarge (EPYC 9R14) | Qwen3-1.7B Q4_K_M | 57.9 / 65.7 / 60.5 | 49.4 / 54.8 / 45.3 |
| c7a.4xlarge (EPYC 9R14) | Mistral-7B Q4_K_M | 16.06 / 17.60 / 17.03 | 15.21 / 16.45 / 15.02 |
| c7a.4xlarge (EPYC 9R14) | Qwen3-14B Q4_K_M | 8.07 / 8.93 / 8.81 | 7.65 / 8.40 / 8.12 |
| c8a.4xlarge (EPYC 9R45) | Qwen3-1.7B Q4_K_M | 82.5 / 94.3 / 84.7 | 70.6 / 78.9 / 69.0 |
| c8a.4xlarge (EPYC 9R45) | Mistral-7B Q4_K_M | 22.8 / 25.0 / 24.2 |  |

`--exact` decode is unchanged (c7a Mistral 16.04 / 16.03, Qwen3-14B 8.07 / 8.07). Prompts read the 8-bit rows with `--fast-prompt`'s kernels in both modes, at the same places in memory (the copies sit after the layers): c7a, median of 14 runs in ABBA order, Mistral 512 tokens 220.7 / 221.3, 2,048 tokens 201.5 / 201.7, Qwen3-14B 512 tokens 116.6 / 116.4. On c8a, best of 7, 512 tokens: Mistral 398.2 / 400.1, Qwen3-1.7B 1986 / 1972.

Peak RSS writing 8 tokens (c7a): Qwen3-1.7B 1,279 / 1,419 MB (+11%), Mistral-7B 4,897 / 5,856 MB (+20%), Qwen3-14B 10,754 / 12,429 MB (+16%): the loader keeps the 8-bit rows for prompts and the file's rows for generating. Exact mode and `--fast-prompt` keep main's memory.

The output is the same on every thread count and on ARM and x86 (Qwen3-1.7B and Mistral-7B at `-t 1, 8` and all CPUs on c7i and c8a against c6g; `make test-fast-native-x86`, `make test-arch-parity`), and differs from `--fast-prompt`'s. Elsewhere it is not the default: on c7i (Sapphire Rapids) it writes faster too (Qwen3-1.7B 69.9 / 73.4, Mistral 19.1 / 20.0 with `--fast-prompt` / `--fast-native`) but Intel keeps `--fast-prompt`; on Graviton, where decode is limited by arithmetic more than by memory, `--fast` / `--fast-native` (an earlier build, the same arithmetic): c7g Qwen3-1.7B 127.5 / 138.6, Mistral 38.4 / 39.1; c8g 164.3 / 160.8 and 45.1 / 43.7; c6g Qwen3-1.7B 103.9 / 103.1.

Default modes, main / this build, best of 5 to 7: c7i `--fast-prompt` Qwen3-1.7B 69.84 / 69.87, 2,300 tokens 58.22 / 58.26, `--exact` 69.46 / 69.32; c8g `--fast` Mistral 46.54 / 46.40, 2,300 tokens 38.77 / 38.61, Qwen3-1.7B 163.17 / 162.87, `--exact` 46.35 / 46.36 and 163.39 / 162.51; c7g `--fast` Mistral 38.08 / 38.04, 2,300 tokens 32.42 / 32.41, Qwen3-1.7B 131.08 / 131.34, `--exact` 37.95 / 37.95 and 130.36 / 130.23; c6g `--fast` Mistral 29.50 / 29.37, `--exact` 29.34 / 29.24. The same binary run twice in these rounds differs by up to 0.3%.

## Exact mode, December 2026

Exact mode now does one float step per block of 32 ([What exact means](VERIFICATION.md#what-exact-means)), so it runs on the VNNI and AMX kernels on x86 and the `sdot`/`smmla` kernels on ARM. Prompt of 560 tokens, then 128 tokens written, `--exact`, best of 3, tok/s, previous exact / current exact. Every row's output is the same bytes on all three machines at 1, 8 and 16 threads.

| instance | model | threads | prompt | decode |
|---|---|---:|---:|---:|
| c7i.4xlarge | Qwen3-0.6B Q8_0 | 8 | 952 / 1520 (1.60x) | 101.5 / 92.8 |
| c7i.4xlarge | Qwen3-0.6B Q8_0 | 16 | 934 / 1525 (1.63x) | 103.4 / 104.7 |
| c7i.4xlarge | Qwen3-1.7B Q8_0 | 8 | 358 / 692 (1.94x) | 42.0 / 40.6 |
| c7i.4xlarge | Qwen3-1.7B Q8_0 | 16 | 361 / 669 (1.85x) | 43.8 / 45.1 |
| c7i.4xlarge | Qwen3-1.7B Q4_K_M | 8 | 357 / 567 (1.59x) | 50.5 / 48.9 |
| c7i.4xlarge | Qwen3-1.7B Q4_K_M | 16 | 361 / 595 (1.65x) | 58.2 / 58.3 |
| c7i.4xlarge | Mistral-7B Q4_K_M | 8 | 70 / 123 (1.77x) | 15.4 / 14.9 |
| c7i.4xlarge | Mistral-7B Q4_K_M | 16 | 66 / 124 (1.88x) | 18.2 / 17.9 |
| c7i.4xlarge | Qwen3-8B Q8_0 | 8 | 72 / 185 (2.57x) | 11.2 / 10.4 |
| c7i.4xlarge | Qwen3-8B Q8_0 | 16 | 69 / 171 (2.47x) | 11.6 / 11.3 |
| c7a.4xlarge | Qwen3-0.6B Q8_0 | 8 | 790 / 1238 (1.57x) | 91.2 / 91.5 |
| c7a.4xlarge | Qwen3-0.6B Q8_0 | 16 | 1303 / 2000 (1.54x) | 86.4 / 87.7 |
| c7a.4xlarge | Qwen3-1.7B Q8_0 | 8 | 288 / 532 (1.85x) | 36.0 / 36.2 |
| c7a.4xlarge | Qwen3-1.7B Q8_0 | 16 | 536 / 982 (1.83x) | 36.0 / 36.5 |
| c7a.4xlarge | Qwen3-1.7B Q4_K_M | 8 | 282 / 473 (1.68x) | 49.0 / 49.5 |
| c7a.4xlarge | Qwen3-1.7B Q4_K_M | 16 | 531 / 895 (1.68x) | 48.2 / 47.8 |
| c7a.4xlarge | Mistral-7B Q4_K_M | 8 | 61 / 97 (1.58x) | 14.5 / 14.4 |
| c7a.4xlarge | Mistral-7B Q4_K_M | 16 | 118 / 184 (1.57x) | 14.6 / 14.7 |
| c7a.4xlarge | Qwen3-8B Q8_0 | 8 | 60 / 114 (1.89x) | 8.8 / 8.8 |
| c7a.4xlarge | Qwen3-8B Q8_0 | 16 | 115 / 215 (1.86x) | 8.9 / 8.9 |
| c7g.4xlarge | Qwen3-0.6B Q8_0 | 8 | 220 / 818 (3.72x) | 104.9 / 153.8 |
| c7g.4xlarge | Qwen3-0.6B Q8_0 | 16 | 413 / 1464 (3.55x) | 167.2 / 188.8 |
| c7g.4xlarge | Qwen3-1.7B Q8_0 | 8 | 74 / 349 (4.69x) | 45.2 / 71.2 |
| c7g.4xlarge | Qwen3-1.7B Q8_0 | 16 | 139 / 633 (4.54x) | 73.6 / 88.4 |
| c7g.4xlarge | Qwen3-1.7B Q4_K_M | 8 | 82 / 158 (1.92x) | 50.1 / 79.0 |
| c7g.4xlarge | Qwen3-1.7B Q4_K_M | 16 | 157 / 298 (1.90x) | 85.2 / 111.5 |
| c7g.4xlarge | Mistral-7B Q4_K_M | 8 | 17 / 33 (1.92x) | 13.6 / 23.3 |
| c7g.4xlarge | Mistral-7B Q4_K_M | 16 | 33 / 62 (1.90x) | 24.2 / 35.2 |
| c7g.4xlarge | Qwen3-8B Q8_0 | 8 | 15 / 79 (5.18x) | 9.0 / 18.2 |
| c7g.4xlarge | Qwen3-8B Q8_0 | 16 | 28 / 142 (5.01x) | 15.9 / 23.0 |

On c7i at 8 threads decode is 3 to 9% slower than before (the previous exact mode read one token with a VNNI kernel of its own order); at 16 threads it is level or faster. In the sections below, `--fast-prompt` rows for 8-bit files are what exact mode now gives, and "exact" columns are the previous definition.

## 16-bit KV cache, December 2026

`--kv f16`, the default with `--fast` and `--fast-prompt`, keeps K and V in 16-bit floats and widens them exactly as attention reads them ([VERIFICATION.md](VERIFICATION.md#16-bit-kv-cache)). Decode tok/s writing 64 tokens after a one-word prompt, or one of about 2,300 or 6,100 tokens of this repository's docs (`-c 8192`), the server's mode (`--fast-prompt` on x86, `--fast` on ARM), 16 threads, best of 3: `--kv f32` / `--kv f16` / llama.cpp b12855 `llama-bench -ctk f16 -ctv f16` at depth 0, 2,048 or 6,144, the faster of `-fa 0` and `-fa 1`, on the same instance:

| instance | model | no context | ~2,300 tokens | ~6,100 tokens |
|---|---|---:|---:|---:|
| c7i.4xlarge | Qwen3-0.6B Q8_0 | 132.9 / 134.9 / 121.9 | 68.0 / 85.5 / 67.5 | 31.8 / 48.8 / 38.7 |
| c7i.4xlarge | Qwen3-1.7B Q8_0 | 49.6 / 49.8 / 46.2 | 36.9 / 41.2 / 35.7 | 24.4 / 30.4 / 25.3 |
| c7i.4xlarge | Mistral-7B Q4_K_M | 18.4 / 18.5 / 14.9 | 14.8 / 16.2 / 12.3 | 11.2 / 13.3 / 9.5 |
| c7i.4xlarge | Qwen3-8B Q8_0 | 11.6 / 11.6 / 10.9 | 10.2 / 10.7 / 9.4 | 8.4 / 9.2 / 7.4 |
| c7a.4xlarge | Qwen3-0.6B Q8_0 | 107.0 / 97.9 / 105.0 | 61.3 / 77.1 / 67.1 | 35.5 / 50.4 / 41.9 |
| c7a.4xlarge | Qwen3-1.7B Q8_0 | 39.3 / 39.6 / 39.4 | 30.2 / 33.5 / 32.9 | 22.8 / 28.7 / 25.1 |
| c7a.4xlarge | Mistral-7B Q4_K_M | 15.5 / 15.8 / 16.9 | 13.5 / 14.6 / 14.9 | 11.3 / 13.1 / 12.0 |
| c7a.4xlarge | Qwen3-8B Q8_0 | 9.3 / 9.3 / 9.4 | 8.4 / 8.9 / 8.6 | 7.6 / 8.3 / 7.4 |
| c8g.4xlarge | Qwen3-0.6B Q8_0 | 301.1 / 302.1 / 255.7 | 151.5 / 174.2 / 109.5 | 92.7 / 113.8 / 53.9 |
| c8g.4xlarge | Qwen3-1.7B Q8_0 | 125.9 / 126.2 / 115.7 | 88.2 / 94.9 / 73.0 | 64.5 / 73.9 / 42.4 |
| c8g.4xlarge | Mistral-7B Q4_K_M | 45.1 / 45.1 / 38.2 | 32.5 / 36.3 / 26.7 | 23.7 / 27.9 / 17.1 |
| c8g.4xlarge | Qwen3-8B Q8_0 | 30.8 / 30.9 / 29.9 |  |  |
| c7g.4xlarge | Qwen3-0.6B Q8_0 | 220.4 / 236.7 / 212.8 | 123.2 / 147.2 / 93.2 | 75.1 / 97.1 / 48.4 |
| c7g.4xlarge | Qwen3-1.7B Q8_0 | 96.1 / 96.0 / 90.1 | 69.2 / 76.1 / 58.9 | 50.9 / 60.0 / 35.0 |
| c7g.4xlarge | Mistral-7B Q4_K_M | 37.8 / 38.0 / 32.2 | 29.6 / 31.3 / 22.0 |  |

At 8 threads the gains are alike: on c7i +19 to +31% for Qwen3-0.6B at 2,300 and 6,100 tokens, +6 to +12% for Mistral; on c8g +8 to +23%. With no context the two caches are within the rounds' noise (-9 to +8%). Prompt reading (723 and 2,302 tokens, 8 and 16 threads) changes by -3 to +1% on c7i, 0 to +8% on c7a, 0 to +3% on c8g and -3 to +1% on c7g. Memory: [MODELS.md](MODELS.md#memory).

The table is of the change over an earlier main. On the build as merged, with Q8_0 decode on AMD at 4 threads per CCD, c7a.4xlarge Qwen3-0.6B, `--kv f32` / `--kv f16` / llama.cpp: 2,300 tokens 59.7 / 77.0 / 61.0 at 8 threads and 54.1 / 73.3 / 65.9 at 16; 6,100 tokens 34.6 / 51.3 / 35.7 and 34.1 / 51.8 / 40.8. On c7i 68.2 / 82.0 / 66.2 and 72.0 / 89.9 / 68.5 at 2,300 tokens, 36.5 / 47.7 / 36.5 and 35.2 / 51.3 / 39.7 at 6,100.

SmolLM2-1.7B and Phi-4-mini Q8_0 (c7i, 2,200 to 2,500-token prompt, `--kv f32` / `--kv f16`): SmolLM2 prompt 261 / 353 at 8 threads and 343 / 378 at 16, decode at that depth 28.2 / 35.9 and 33.5 / 40.6; Phi-4-mini prompt 212 / 244 and 237 / 250, decode 18.5 / 19.7 and 19.1 / 20.9. Peak RSS after a 3,600-word prompt: SmolLM2 4.44 / 3.19 GB, Phi-4-mini 5.13 / 4.60 GB.

## Graviton, Qwen3

`.16xlarge` instances (64 vCPU).

Qwen3-0.6B:

| Threads | Graviton2 (N1) | Graviton3 (V1) | Graviton4 (V2) | Graviton5 (V3, 2 NUMA nodes) |
|---:|---:|---:|---:|---:|
| 1 | 28.0 / 27.9 | 41.5 / 40.5 | 39.3 / 38.0 | 55.8 / 53.9 |
| 2 | 52.4 / 49.6 | 75.8 / 70.2 | 73.0 / 69.5 | 100.3 / 97.5 |
| 4 | 94.8 / 85.1 | 133.5 / 122.1 | 125.8 / 119.5 | 168.0 / 142.6 |
| 8 | 150.1 / 131.0 | 199.1 / 186.3 | 205.7 / 187.7 | 264.5 / 209.4 |
| 16 | 194.7 / 171.5 | 242.1 / 214.1 | 284.8 / 257.2 | 345.5 / 215.6 |
| 32 | 195.4 / 175.8 | 261.3 / 227.5 | 338.4 / 277.2 | 327.9 / 199.7 |
| 64 | 182.9 / 141.2 | 240.6 / 188.7 | 264.9 / 200.4 | 232.6 / 161.7 |

Qwen3-1.7B:

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 |
|---:|---:|---:|---:|---:|
| 1 | 10.3 / 10.1 | 15.0 / 14.8 | 14.2 / 13.9 | 19.6 / 19.9 |
| 2 | 19.3 / 18.6 | 28.1 / 28.1 | 25.8 / 25.4 | 36.7 / 32.8 |
| 4 | 36.3 / 33.4 | 51.3 / 47.6 | 49.0 / 45.9 | 58.9 / 52.4 |
| 8 | 58.4 / 54.2 | 80.1 / 69.3 | 82.4 / 78.2 | 103.2 / 82.6 |
| 16 | 80.0 / 74.2 | 97.6 / 95.5 | 121.1 / 115.8 | 150.2 / 84.9 |
| 32 | 79.4 / 75.8 | 110.8 / 106.1 | 163.5 / 147.8 | 144.4 / 83.0 |
| 64 | 78.7 / 70.5 | 117.2 / 104.6 | 144.2 / 131.9 | 136.4 / 80.6 |

Qwen3-4B:

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 |
|---:|---:|---:|---:|---:|
| 1 | 4.3 / 4.3 | 6.3 / 6.3 | 6.2 / 6.0 | 8.6 / 8.2 |
| 8 | 25.9 / 24.4 | 35.6 / 34.9 | 35.4 / 35.4 | 45.1 / 35.1 |
| 16 | 35.8 / 33.8 | 45.2 / 44.1 | 56.0 / 53.3 | 66.1 / 36.2 |
| 32 | 35.5 / 34.7 | 51.0 / 49.5 | 73.6 / 69.1 | 65.3 / 35.9 |
| 64 | 36.0 / 33.8 | 54.9 / 51.8 | 71.7 / 65.9 | 64.8 / 37.1 |

Summary of the 76 points above:

- This engine is ahead or level in 74. The two others are one-thread points about 1% behind (Graviton5 on 1.7B, 19.6 vs 19.9; Graviton3 on 4B, 6.26 vs 6.31).
- At one thread both engines wait on memory and are within a few percent of each other everywhere.
- Lead at the best thread count of each engine:

| | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|---|---:|---:|---:|
| Graviton2 | 11% | 6% | 4% |
| Graviton3 | 15% | 10% | 6% |
| Graviton4 | 22% | 11% | 6% |
| Graviton5 | 60% | 77% | 78% |

That is 4-22% on Graviton2-4 and 60-78% on Graviton5. The Graviton5 figures are not equalised for memory placement:

- On Graviton5 most of the gap is memory placement across the two NUMA nodes: llama.cpp started under `numactl --interleave=all` reached 284 tok/s at 16 threads on Qwen3-0.6B, against which the lead is 22% (345.5 against 284). The Q4 sweep ran all three models with llama.cpp interleaved, with another prompt and llama.cpp version: 14% on Qwen3-0.6B (328.7 against 289.2), 7% on Qwen3-1.7B (136.8 against 128.4), and 7% behind on Qwen3-4B (53.4 against 57.3). Tables: [Graviton5 with llama.cpp interleaved](#graviton5-with-llamacpp-interleaved). The engine's own NUMA copy is described in [USAGE.md](USAGE.md#numa).

## Graviton3 and Graviton4, several sequences, long contexts and prompts

c7g.4xlarge (Graviton3) and c8g.4xlarge (Graviton4), 16 vCPU each, 16 threads, Qwen3-0.6B Q8_0, the same GGUF file on both sides, llama.cpp b12855. This engine: fast build, `--kernel il8mmla`. Median of 3 runs. Scripts: `scripts/load/bbatch.sh`, `scripts/load/ctxbench.sh` (run on an instance by `scripts/load/1-run.sh` with `SCRIPT=speed.sh`).

Batched decode, all sequences together, tok/s (64 tokens per sequence; this engine `--batch B`, llama.cpp `llama-batched-bench`, S_TG column):

| sequences | Graviton3, this engine | Graviton3, llama.cpp | lead | Graviton4, this engine | Graviton4, llama.cpp | lead |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 246 | 195 | 26% | 283 | 216 | 31% |
| 2 | 463 | 287 | 61% | 527 | 297 | 77% |
| 4 | 823 | 621 | 33% | 911 | 659 | 38% |
| 8 | 1,044 | 822 | 27% | 1,131 | 838 | 35% |
| 16 | 1,221 | 999 | 22% | 1,355 | 1,035 | 31% |

One request's decode speed with context already in the cache, tok/s (64 tokens generated; this engine after a raw prompt of about that length, llama.cpp `llama-bench -p 0 -n 64 -d N`, the faster of flash attention off and on):

| context, tokens | Graviton3, this engine | Graviton3, llama.cpp | lead | Graviton4, this engine | Graviton4, llama.cpp | lead |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 251 | 220 | 14% | 287 | 240 | 19% |
| 512 (ours: 551) | 189 | 156 | 21% | 216 | 173 | 25% |
| 2048 (ours: 2,151) | 132 | 96 | 37% | 152 | 107 | 43% |
| 3072 (ours: 3,226) | 107 | 78 | 37% | 124 | 85 | 45% |

Reading the prompt, tok/s (this engine: its prefill line, prompts read in chunks of up to 32 tokens; llama.cpp `llama-bench -p N -n 0`, the faster of flash attention off and on):

| prompt, tokens | Graviton3, this engine | Graviton3, llama.cpp | lead | Graviton4, this engine | Graviton4, llama.cpp | lead |
|---:|---:|---:|---:|---:|---:|---:|
| 512 (ours: 551) | 1,253 | 571 | 2.2x | 1,401 | 667 | 2.1x |
| 2048 (ours: 2,151) | 607 | 267 | 2.3x | 681 | 316 | 2.2x |
| 3072 (ours: 3,226) | 444 | 197 | 2.2x | 500 | 235 | 2.1x |

- The batched path needs the `il8mmla` kernel (i8mm). The default table picks `il16sdot` on Graviton3; with prompts read in chunks (the default) the engine takes `il8mmla` instead wherever the CPU has i8mm ([USAGE.md](USAGE.md#kernel-selection)). On one sequence the two kernels decode within 3% of each other on Graviton3, except Qwen3-1.7B at 8 threads (80 against 71 tok/s, [DESIGN.md](../aarch64/DESIGN.md), "Run-time kernel selection").
- The first table is the engine's `--batch` benchmark. The server batches requests through engine slots ([server/README.md](../server/README.md#slots)): on 12 CPUs of the same machine type, one client per slot, 221 tok/s with one slot, 540 with four and 675 with sixteen on Graviton3; 233, 592 and 751 on Graviton4.
- One instance per type, one model, one thread count.

### A 4-vCPU Graviton3

c7g.xlarge (4 vCPU, about $0.15 an hour), the same method as above (`scripts/load/ctxbench.sh`): Qwen3-0.6B Q8_0, llama.cpp b12855 the faster of flash attention off and on, median of 3, tok/s.

| threads | context, tokens | this engine | llama.cpp | lead |
|---:|---:|---:|---:|---:|
| 4 | 0 | 129 | 110 | 17% |
| 4 | 512 (ours: 551) | 92 | 63 | 45% |
| 4 | 2048 (ours: 2,151) | 53 | 33 | 60% |
| 4 | 3072 (ours: 3,226) | 41 | 25 | 62% |
| 3 | 0 | 103 | 92 | 12% |
| 3 | 512 | 73 | 49 | 47% |
| 3 | 2048 | 40 | 25 | 61% |
| 3 | 3072 | 32 | 19 | 67% |

Reading the prompt at 4 threads: 356, 168 and 121 tok/s for 512, 2,048 and 3,072 tokens, against llama.cpp's 154, 67 and 50 (2.3 to 2.5x).

## Time to first response (TTFR)

Time to first response is nearly all the time to read the prompt: its length divided by the prompt speed. Prompts are read in chunks of up to 128 tokens by default ([USAGE.md](USAGE.md#prompts-in-chunks-batched-decode)); `--no-batch-prompt` reads them one token at a time.

16 threads on a 16-vCPU instance of each Graviton generation, Qwen3-0.6B Q8_0, ARM fast build, seconds to read the prompt (prompt length / median prompt tok/s), chunks / one token at a time:

| Graviton | instance | kernel with chunks | 512 tokens | 2,000 tokens |
|---|---|---|---:|---:|
| Graviton2 | c6g.4xlarge | `il16sdot` (default) | 0.80 / 2.66 | 5.58 / 14.96 |
| Graviton3 | c7g.4xlarge | `il8mmla` (default) | 0.50 / 2.19 | 3.93 / 11.19 |
| Graviton4 | c8g.4xlarge | `il8mmla` (default) | 0.44 / 1.71 | 3.36 / 8.93 |
| Graviton5 | c9g.4xlarge | `il8mmla` | 0.52 / 2.87 | 3.81 / 14.76 |
| Graviton5 | c9g.4xlarge | `il16sdot` | 0.42 / 2.87 | 3.37 / 14.76 |

Chunks cut the time to first response 2.7 to 6.8 times at 16 threads. Graviton2 and Graviton3 come from the [chunks on / off table](#arm-prompts-in-chunks-with-every-q8-kernel). On Graviton5 the kernel table picks `il8mmla` at every thread count, and on a machine with more than one NUMA node the engine keeps the weights on 4 KiB pages ([USAGE.md](USAGE.md#numa)). c9g.16xlarge (two nodes), 16 threads, 512-token prompt, median of 3, prompt / decode tok/s:

| model | `il8mmla`, 4 KiB pages | `il8mmla`, huge pages | `r1none`, one token at a time |
|---|---:|---:|---:|
| Qwen3-0.6B | 1936 / 284 | 1937 / 223 | 372 / 264 |
| Qwen3-1.7B | 901 / 138 | 895 / 117 | 165 / 130 |

The same holds at 32 threads and with 2,000-token prompts. On a c9g.4xlarge (one node) huge pages make no clear difference (Qwen3-0.6B, 16 threads: 1782 / 154 with, 1800 / 145 without) and stay on. The c9g.4xlarge `il8mmla` prompt figures in the table and the TTFR rows above were not reproduced in those runs (1714 to 1800 tok/s at 16 threads on 512 tokens, against 991).

Prompt and decode speed, tok/s, c8g.4xlarge (Graviton4) and c9g.4xlarge (Graviton5), 16 vCPU each, prompts of repeated English prose, 64-token answers, median of 5 rounds. Prompt speed with chunks per kernel and one token at a time; decode with `il8mmla`, after the prompt:

Graviton4, c8g.4xlarge:

| threads | prompt, tokens | chunks, `il8mmla` | chunks, `il16sdot` | one token at a time | decode |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 118.7 | 85.8 | 42.9 | 28.7 |
| 1 | 2000 | 49.1 | 42.8 | 27.6 | 16.6 |
| 4 | 512 | 471.5 | 341.2 | 141.0 | 95.0 |
| 4 | 2000 | 217.8 | 182.6 | 94.7 | 59.0 |
| 8 | 512 | 832.8 | 592.3 | 237.6 | 157.8 |
| 8 | 2000 | 364.1 | 327.2 | 151.5 | 103.6 |
| 16 | 512 | 1156.7 | 967.1 | 299.0 | 216.2 |
| 16 | 2000 | 594.8 | 533.6 | 223.9 | 156.9 |

Graviton5, c9g.4xlarge:

| threads | prompt, tokens | chunks, `il8mmla` | chunks, `il16sdot` | one token at a time | decode |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 148.2 | 101.7 | 50.6 | 33.7 |
| 1 | 2000 | 71.0 | 59.1 | 32.4 | 19.2 |
| 4 | 512 | 563.5 | 394.0 | 145.2 | 98.0 |
| 4 | 2000 | 261.9 | 218.3 | 100.8 | 61.9 |
| 8 | 512 | 611.9 | 734.5 | 194.3 | 132.1 |
| 8 | 2000 | 342.4 | 392.3 | 135.8 | 87.2 |
| 16 | 512 | 991.2 | 1209.9 | 178.2 | 125.4 |
| 16 | 2000 | 524.8 | 594.0 | 135.5 | 92.9 |

## Thread count and instance size

One request's decode speed depends on the instance size as well as the chip: a smaller instance gets a smaller share of the chip's memory bandwidth and cache. The same measurements on the 64-vCPU sizes, c8g.16xlarge (Graviton4) and c9g.16xlarge (Graviton5), chunks on, median of 3 rounds, beside the 4xlarge figures above (median of 5), tok/s.

Decode (`il8mmla`) after a 512-token prompt:

| threads | c8g.4xlarge | c8g.16xlarge | c9g.4xlarge | c9g.16xlarge |
|---:|---:|---:|---:|---:|
| 1 | 28.7 | - | 33.7 | - |
| 4 | 95.0 | 103.3 | 98.0 | 120.0 |
| 8 | 157.8 | 166.7 | 132.1 | 192.7 |
| 16 | 216.2 | 233.2 | 125.4 | 254.4 |
| 32 | - | 259.2 | - | 238.9 |
| 48 | - | 236.3 | - | 210.5 |
| 63 | - | 219.9 | - | 187.3 |

Decode (`il8mmla`) after a 2,000-token prompt:

| threads | c8g.4xlarge | c8g.16xlarge | c9g.4xlarge | c9g.16xlarge |
|---:|---:|---:|---:|---:|
| 1 | 16.6 | - | 19.2 | - |
| 4 | 59.0 | 63.9 | 61.9 | 71.8 |
| 8 | 103.6 | 110.3 | 87.2 | 124.1 |
| 16 | 156.9 | 168.6 | 92.9 | 186.3 |
| 32 | - | 222.8 | - | 166.3 |

Prompt speed with chunks on the 64-vCPU sizes, `il8mmla` / `il16sdot`:

| threads | prompt, tokens | c8g.16xlarge | c9g.16xlarge |
|---:|---:|---:|---:|
| 4 | 512 | 454.7 / 347.0 | 581.6 / 401.0 |
| 8 | 512 | 915.1 / 667.8 | 595.8 / 758.8 |
| 16 | 512 | 1634.5 / 1219.7 | 1057.5 / 1295.3 |
| 32 | 512 | 2025.3 / 1724.3 | 1530.4 / 1852.5 |
| 48 | 512 | 1931.5 / 1919.9 | 1747.8 / 2055.9 |
| 63 | 512 | 1995.9 / 1993.8 | 1861.7 / 2176.3 |
| 4 | 2000 | 234.7 / 194.7 | 280.6 / 230.4 |
| 8 | 2000 | 454.6 / 381.0 | 380.3 / 434.5 |
| 16 | 2000 | 807.3 / 687.0 | 669.9 / 782.2 |
| 32 | 2000 | 1112.2 / 1011.0 | 1042.9 / 1174.0 |

- Graviton4 scales to every vCPU of a c8g.4xlarge: 216.2 tok/s at 16 threads, 7% under the c8g.16xlarge at the same thread count. The 16xlarge reaches 259.2 at 32 threads, 20% more.
- Graviton5 on a c9g.4xlarge stops gaining decode speed at about 8 threads (132.1 at 8, 125.4 at 16). On a c9g.16xlarge it scales to 16 threads (254.4, twice the 4xlarge) and is ahead of Graviton4 at 4 to 16 threads; from 32 threads Graviton4 is ahead.
- Prompts keep scaling past the point where decode stops: 1,850 to 2,180 tok/s with the faster kernel at 32 to 63 threads on both 16xlarge sizes.

Which size to pick:

- Graviton4: a c8g.4xlarge; a c8g.16xlarge at 32 threads adds about 20% per request.
- Graviton5: for one request's decode speed, a c9g.16xlarge at 16 threads; a c9g.4xlarge gives no more decode past 8 threads, though more threads there still shorten the time to first response.
- Long prompts: the larger size on either chip, since prompt reading scales to 32 threads and beyond.

### Automatic thread count

What the automatic `-t` picks, against one thread fewer (upstream's rule) and, with SMT, the physical core count. Qwen3-0.6B Q8_0, `scripts/load/ctxbench.sh` at fork main e98990b, median of 3, tok/s; decode with an empty context and after 2,048 tokens, prompt of 512 tokens:

| instance | threads | decode, empty | decode, 2,048 | prompt, 512 |
|---|---:|---:|---:|---:|
| c7g.xlarge (Graviton3, 4 vCPU) | 3 | 101.8 | 41.3 | 272.4 |
| | **4** | 128.2 | 53.5 | 362.2 |
| c8g.4xlarge (Graviton4, 16 vCPU) | 15 | 269.5 | 143.2 | 1293.3 |
| | **16** | 291.5 | 154.9 | 1418.7 |
| c7a.4xlarge (Zen 4, 16 vCPU, no SMT) | 15 | 104.0 | 61.1 | 1293.7 |
| | **16** | 101.5 | 61.0 | 1341.1 |
| c7i.4xlarge (Sapphire Rapids, 8 cores, 16 vCPU) | 8 | 125.2 | 64.1 | 831.8 |
| | 15 | 133.3 | 73.1 | 814.2 |
| | **16** | 106.0 | 64.2 | 692.6 |

Bold: the automatic count (every usable CPU, up to 64: [below](#x86-every-cpu)). Where each vCPU is a core, every CPU wins or ties (0.6B decode on the c7a.4xlarge is within 2.5%; Qwen3-1.7B: c8g.4xlarge +6% decode and +10% prompt at 16; c7a.4xlarge +3% decode and +9% prompt). On the c7i.4xlarge, 16 threads then lost to both 15 and 8, and the engine kept one CPU free with SMT until the measurement below. Raw output: `threads-hw/20261203-124237` in the benchmark bucket.

Measured again on the c7i.4xlarge after the pool change in [x86, decode at 16 threads](#x86-decode-at-16-threads) (main 7a74b1f, best of 3, 750-token prompt, decode with an empty cache and after about 2,100 tokens), 16 threads against 15: Qwen3-0.6B prompt +4%, decode +4% empty and -3% at 2,100; Qwen3-1.7B +5%, +5%, +1%; Phi-4-mini +4%, +5%, +40% (13.1 to 18.3 tok/s); Qwen3-8B +3%, +5%, +5%. So the automatic count is 16 there too. Known small loss: Qwen3-0.6B decode with a long context, 68.2 tok/s at 16 threads against 70.1 at 15. Since [x86, decode shares by core and L3 domain](#x86-decode-shares-by-core-and-l3-domain), 16 threads beat 15 there (87.5 against 83.1 tok/s). Raw output: `threads-all/20261203-2159`.

#### Under a CPU quota

`docker run --cpus=N` on the same 16-vCPU hosts, the engine in the container: N threads against N - 1, best of 3, tok/s. With a light second process in the same container (a shell loop) N still wins, by less, though the cgroup then reports throttling for N and none for N - 1:

| instance | cpus | Qwen3-0.6B prompt / decode | Qwen3-1.7B prompt / decode | Phi-4-mini prompt / decode | with a second process |
|---|---:|---|---|---|---|
| c8g.4xlarge | 4 | 306 / 107 → 409 / 137 | 142 / 39 → 189 / 49 | 64 / 18 → 84 / 22 | +13 to 24% |
| | 8 | 627 / 191 → 718 / 226 | 298 / 74 → 337 / 84 | 133 / 35 → 150 / 39 | +6 to 11% |
| c7a.4xlarge | 4 | 292 / 86 → 394 / 113 | 109 / 29 → 146 / 38 | 48 / 12 → 64 / 16 | +19 to 24% |
| | 8 | 653 / 101 → 747 / 115 | 249 / 35 → 281 / 40 | 108 / 16 → 123 / 18 | +6 to 9% |
| c7i.4xlarge | 4 | 330 / 52 → 433 / 68 | 123 / 18 → 161 / 24 | 51 / 9 → 66 / 11 | +13 to 22% |
| | 8 | 689 / 112 → 771 / 126 | 259 / 40 → 294 / 45 | 109 / 19 → 122 / 22 | +1 to 7% |

The released server image (0.5.4) with `THREADS=N - 1` and `N`, a streamed chat answer of 64 tokens, best of 3, seconds: c8g.4xlarge Qwen3-0.6B 2.93 → 2.21 (4 CPUs), 1.45 → 1.27 (8); Qwen3-1.7B 7.53 → 5.66, 3.60 → 3.18; c7a.4xlarge Qwen3-0.6B 3.31 → 2.53, 1.73 → 1.57; Qwen3-1.7B 10.11 → 7.65, 5.46 → 4.84; c7i.4xlarge Qwen3-0.6B 2.87 → 2.29, 1.60 → 1.52; Qwen3-1.7B 7.92 → 6.22, 4.08 → 4.02. So under a quota both engines use one thread per CPU of it, SMT or not.

## Graviton and Apple M5, Qwen3.5-2B

Real weights on c6g / c7g / c8g / c9g `.16xlarge`. Fast mode with the existing kernel table (not retuned for this model) against llama.cpp (unsloth `Qwen3.5-2B-Q8_0.gguf`, `llama-bench`, median of 3). Ours / llama.cpp at 1 thread, 8 threads, and each side's best thread count:

| Machine | 1 thread | 8 threads | best (threads) |
|---|---|---|---|
| Graviton2 | 9.0 / 8.6 | 52.8 / 48.0 | 69.9 (32) / 64.1 (16) |
| Graviton3 | 13.5 / 12.7 | 74.2 / 67.3 | 107.4 (64) / 89.6 (32) |
| Graviton4 | 15.2 / 14.1 | 77.3 / 67.9 | 158.1 (32) / 130.9 (32) |
| Graviton5 | 16.9 / 16.1 | 83.6 / 65.3 | 112.2 (64) / 65.3 (8) |

This engine is ahead at all 28 points measured (7 thread counts on 4 chips). One instance per type.

Apple M5 (Linux VM), Qwen3.5-2B:

| Run | 1 thread | 4 | 8 | 12 |
|---|---:|---:|---:|---:|
| this engine alone | 34 | 100 | 113 | 124 |
| interleaved with llama.cpp, this engine | 32.2 | 96.8 | 112.6 | 120.1 |
| interleaved with llama.cpp, llama.cpp | 24.9 | 66.0 | 102.0 | 94.3 |

### Qwen3.5 prompts in chunks

Qwen3.5 models read prompts in chunks of 32 tokens, like Qwen3 ([USAGE.md](USAGE.md#prompts-in-chunks-batched-decode)); the output bytes are those of one token at a time (logits of a 700-token prompt and 48 generated tokens identical with chunks, with `--no-batch-prompt` and on the commit before, both models, both machines). c8g.4xlarge (Graviton4) and c7g.4xlarge (Graviton3), 16 vCPU each, ARM fast build, prompts of repeated English prose, 32-token answers, median of 3, prompt tok/s with chunks / one token at a time on the commit before. Decode speed is unchanged (0.93 to 1.12 times, the spread at 8 threads is run to run):

| model | threads | prompt, tokens | Graviton4 | Graviton3 |
|---|---:|---:|---:|---:|
| Qwen3.5-2B Q8_0 | 8 | 512 | 392 / 98 | 328 / 90 |
| Qwen3.5-2B Q8_0 | 8 | 2000 | 361 / 92 | 289 / 89 |
| Qwen3.5-2B Q8_0 | 16 | 512 | 660 / 138 | 580 / 107 |
| Qwen3.5-2B Q8_0 | 16 | 2000 | 591 / 133 | 488 / 105 |
| Kev-4B export | 8 | 512 | 155 / 36 | 130 / 37 |
| Kev-4B export | 8 | 2000 | 141 / 38 | 120 / 32 |
| Kev-4B export | 16 | 512 | 266 / 56 | 232 / 44 |
| Kev-4B export | 16 | 2000 | 245 / 54 | 211 / 43 |

Kev-4B on Kev's `transfer-v4` test suite through `/v1/systemone` (the server's SCORE and POINT requests read their prompts in chunks too), all threads, median engine time per request:

| | Graviton4 | Graviton3 |
|---|---:|---:|
| first 150 questions, one token at a time | 1,253 ms | 1,583 ms |
| first 150 questions, chunks | 428 ms | 515 ms |
| all 764 questions, chunks | 452 ms | 533 ms |

The answers and logits are the same as one token at a time on every question (150 compared on each machine, and all 764 against the earlier Graviton4 run), so accuracy stays 0.840. Graviton3 is 2.6 s per request in [MODELS.md](MODELS.md#kev-decision-models) with 12 threads and one token at a time. In a 32-token chunk of the Kev export at 16 threads on Graviton4, the DeltaNet head jobs and phases take 7% of the time and the serial part (embeddings, the conv over the chunk's tokens) 4%; the rest is the batched matmuls.

### x86, Qwen3.5 prompts in chunks

The x86 Qwen3.5 build read prompts one token at a time. It now reads them in the ARM engine's chunks (up to 128 tokens): each token runs its layers on its own stack, parks at every matmul, and one batched matmul serves the chunk; a chunk's DeltaNet heads run across the thread pool. The arithmetic per token is unchanged, so the bytes are those of one token at a time and of the ARM engine: Qwen3.5-2B Q4_K_M logits and text identical to the previous build and to Graviton3 in `--exact`, `--fast` and `--fast-prompt`, at 1, 8 and 16 threads, for 10, 500 and 2,000-token prompts, on c7i and c7a.

c7i.4xlarge (Sapphire Rapids) and c7a.4xlarge (Zen 4), 16 vCPU, prompts of repeated English prose, best of 3, prompt tok/s, this build / one token at a time / llama.cpp b12855 `llama-bench` on the same instance (`-fa` 0 and 1, the faster):

| model | mode | threads | prompt | c7i | c7a |
|---|---|---:|---:|---:|---:|
| Qwen3.5-2B Q4_K_M | fast | 8 | 500 | 315 / 41 / 580 | 224 / 28 / 330 |
| Qwen3.5-2B Q4_K_M | fast | 16 | 500 | 319 / 46 / 701 | 321 / 40 / 555 |
| Qwen3.5-2B Q4_K_M | fast | 16 | 2,000 | 307 / 45 / 682 | 298 / 39 / 552 |
| Qwen3.5-2B Q4_K_M | exact | 16 | 500 | 169 / 76 / 701 | 211 / 48 / 555 |
| Qwen3.5-2B Q4_K_M | exact | 16 | 2,000 | 170 / 74 / 682 | 214 / 46 / 552 |
| Qwen3.5-2B Q8_0 | exact | 16 | 500 | 189 / — / 510 | 247 / — / 530 |

The c7a column comes from an instance that ran about 25% slower than another c7a with the same binaries; the Q8_0 c7a row is from that other instance (llama.cpp 530 there). In fast mode x86 Qwen3.5 prompts went from about 0.07 of llama.cpp to 0.45 to 0.68; the rest of the gap is in the per-token layers between matmuls, which still run one token at a time.

### x86, Qwen3.5 chunks on the VNNI and AMX kernels

The chunk matmuls of the x86 Qwen3.5 build ran on the AVX2 kernels, one row and one token at a time; most of a chunk's time went to the Q8_0 rows (the loader widens a Q4_K_M file's Q5_K and Q6_K tensors to Q8_0). On CPUs with AVX-512 VNNI they now take the Qwen3 build's batched kernels: Q8_0 rows on AMX tiles (Sapphire Rapids) or VNNI, exact Q4_K rows on the VNNI Q4_K kernel, and the chunk's inputs are quantized across the pool. Both kernels follow the exact arithmetic: Qwen3.5-2B Q4_K_M and Q8_0 logits and text identical to the previous build in `--exact`, `--fast` and `--fast-prompt`, at 1, 8 and 16 threads, for 10, 500 and 2,000-token prompts, and the Q4_K_M ones identical to Graviton3, on c7i and c7a.

c7i.4xlarge and c7a.4xlarge, prompts of repeated English prose, best of 3, prompt tok/s, this build / the previous one / llama.cpp b12855 `llama-bench` on the same instance (`-fa` 0 and 1, the faster; 512 and 2,048 tokens):

| model | mode | threads | prompt | c7i | c7a |
|---|---|---:|---:|---:|---:|
| Qwen3.5-2B Q4_K_M | fast | 8 | 500 | 439 / 275 / 464 | 379 / 257 / 372 |
| Qwen3.5-2B Q4_K_M | fast | 16 | 500 | 406 / 269 / 557 | 543 / 352 / 683 |
| Qwen3.5-2B Q4_K_M | fast | 16 | 2,000 | 389 / 259 / 537 | 559 / 399 / 668 |
| Qwen3.5-2B Q4_K_M | exact | 8 | 500 | 372 / 142 / 464 | 348 / 159 / 372 |
| Qwen3.5-2B Q4_K_M | exact | 16 | 500 | 365 / 146 / 557 | 506 / 260 / 683 |
| Qwen3.5-2B Q8_0 | exact | 8 | 500 | 432 / 160 / 349 | 375 / 164 / 283 |
| Qwen3.5-2B Q8_0 | exact | 16 | 500 | 393 / 164 / 390 | 543 / 267 / 530 |
| Qwen3.5-2B Q8_0 | exact | 16 | 2,000 | 379 / 159 / 385 | 552 / 267 / 522 |

These instances ran llama.cpp slower than the ones of the section above (c7i 557 against 701 at 16 threads), so compare within a row. c7i.4xlarge has 8 cores with two threads each: 16 threads share the AMX and VNNI units of 8 cores, and this build loses a little going from 8 to 16 where llama.cpp gains 20%. At 8 threads x86 Qwen3.5 prompts are now 0.80 to 1.33x llama.cpp, at 16 threads 0.66 to 1.06x; the rest of the gap is in the per-token work between matmuls.

### x86, Qwen3.5 chunk work between the matmuls

After the kernels above, most of what was left of a chunk ran one token at a time between the matmuls. Now the tokens park at those points and one pool job serves the chunk: per DeltaNet layer one job over the key heads, each over the chunk's tokens in order (the causal conv of its channels, SiLU, the l2norms, then its value heads: a and b, the state update in one core's cache, the gated norm, silu(z) * o), as the ARM engine reads a chunk; per attention layer one job over every token's attention items; the SwiGLU across the pool; and the matmuls write each token's output in place instead of through a 2 MB-per-token staging copy. Every head, item and value keeps its operations and their order: Qwen3.5-2B Q4_K_M and Q8_0 logits and text identical to the previous build in `--exact`, `--fast` and `--fast-prompt`, at 1, 8 and 16 threads, for 10, 500 and 2,000-token prompts, on c7i and c7a.

c7i.4xlarge and c7a.4xlarge, best of 3, prompt tok/s, this build / the previous one / llama.cpp b12855 `llama-bench` on the same instance (`-fa` 0 and 1, the faster; 512 and 2,048 tokens):

| model | mode | threads | prompt | c7i | c7a |
|---|---|---:|---:|---:|---:|
| Qwen3.5-2B Q4_K_M | fast | 8 | 500 | 570 / 443 / 464 | 510 / 377 / 370 |
| Qwen3.5-2B Q4_K_M | fast | 16 | 500 | 582 / 406 / 542 | 877 / 558 / 689 |
| Qwen3.5-2B Q4_K_M | fast | 16 | 2,000 | 554 / 389 / 534 | 882 / 559 / 676 |
| Qwen3.5-2B Q4_K_M | exact | 8 | 500 | 474 / 377 / 464 | 459 / 348 / 370 |
| Qwen3.5-2B Q4_K_M | exact | 16 | 500 | 498 / 370 / 542 | 791 / 502 / 689 |
| Qwen3.5-2B Q4_K_M | exact | 16 | 2,000 | 481 / 355 / 534 | 810 / 508 / 676 |
| Qwen3.5-2B Q8_0 | exact | 8 | 500 | 553 / 433 / 348 | 497 / 376 / 283 |
| Qwen3.5-2B Q8_0 | exact | 16 | 500 | 545 / 393 / 389 | 867 / 548 / 527 |
| Qwen3.5-2B Q8_0 | exact | 16 | 2,000 | 535 / 379 / 381 | 899 / 558 / 518 |

x86 Qwen3.5 prompts are now 1.00 to 1.76x llama.cpp at 8 threads and 0.90 to 1.74x at 16; fast mode is ahead everywhere (1.04x and up). The one row behind is c7i exact Q4_K at 16 threads. A c7i.4xlarge has 8 cores with two threads each; with the pool's job timings (a `-DTP_PROF` build), a 2,000-token prompt on c7i spends 2.6 s in matmuls at 8 threads and 2.7 s at 16, against 0.9 s and 0.8 s in the jobs between them and 0.2 s outside the pool: the matmul kernels keep each core's vector units busy (instructions per cycle per core 1.9 to 2.4 at both thread counts), so a core's second thread adds nothing to them. AMX for the Q8_0 rows of K = 2,048 did not help either (within 3%).

Graviton5 and Graviton2. Same prompts and answers, median of 3, prompt tok/s with chunks / one token at a time (`--no-batch-prompt`), decode tok/s with chunks. The logits and the 48 generated tokens are the same in every mode, at every thread count and on all three machines, and on c9g.16xlarge also with `--numa-interleave=0`:

| model | machine | threads | prompt 512 | prompt 2000 | decode |
|---|---|---:|---:|---:|---:|
| Qwen3.5-2B Q8_0 | c6g.4xlarge | 8 | 151 / 65 | 141 / 61 | 45 to 49 |
| Qwen3.5-2B Q8_0 | c6g.4xlarge | 16 | 288 / 81 | 266 / 78 | 61 to 62 |
| Qwen3.5-2B Q8_0 | c9g.4xlarge | 8 | 528 / 96 | 489 / 96 | 74 |
| Qwen3.5-2B Q8_0 | c9g.4xlarge | 16 | 915 / 99 | 730 / 95 | 73 to 75 |
| Qwen3.5-2B Q8_0 | c9g.16xlarge | 16 | 937 / 161 | 874 / 150 | 109 to 117 |
| Qwen3.5-2B Q8_0 | c9g.16xlarge | 32 | 1,457 / 158 | 1,355 / 145 | 117 |
| Qwen3.5-2B Q8_0 | c9g.16xlarge | 64 | 1,811 / 140 | 1,644 / 138 | 113 to 115 |
| Kev-4B export | c6g.4xlarge | 8 | 58 / 26 | 54 / 24 | 19 to 22 |
| Kev-4B export | c6g.4xlarge | 16 | 113 / 33 | 105 / 32 | 27 to 29 |
| Kev-4B export | c9g.4xlarge | 8 | 213 / 40 | 191 / 38 | 33 to 34 |
| Kev-4B export | c9g.4xlarge | 16 | 369 / 38 | 333 / 37 | 32 |
| Kev-4B export | c9g.16xlarge | 16 | 386 / 61 | 356 / 59 | 49 to 51 |
| Kev-4B export | c9g.16xlarge | 32 | 638 / 64 | 579 / 60 | 54 |
| Kev-4B export | c9g.16xlarge | 64 | 799 / 62 | 740 / 58 | 53 to 55 |

On the two-node c9g.16xlarge the default placement (weights interleaved over both nodes) matters for decode: with `--numa-interleave=0` Qwen3.5-2B decodes at 74 to 77 tok/s and the Kev export at 31 to 35, against 109 to 117 and 49 to 55 interleaved; prompt reading changes by 1 to 15%.

Kev-4B on all 764 questions of `transfer-v4` on c9g.4xlarge (Graviton5, 16 vCPU, all threads): median 444 ms per request, logits identical to the Graviton4 run on every question, so accuracy 0.840 on the 656 clean items (0.823 on all 764).

Stock Qwen3.5 GGUF files. The Q8_0 file (unsloth `Qwen3.5-2B-Q8_0.gguf`) already read its prompts in chunks. A Q4_K_M file has projections whose rows are of more than one weight type in the engine (attn_qkv Q5_K beside a Q4_K attn_gate, attn_v Q6_K in some layers), which the layer table keeps as pieces; prompt chunks now multiply each piece for every token of the chunk too, where they used to read such a file one token at a time. Unsloth `Qwen3.5-2B-Q4_K_M.gguf`, c9g.4xlarge, prompt tok/s with chunks / the commit before, same logits and tokens as one token at a time:

| threads | prompt 512 | prompt 2000 |
|---:|---:|---:|
| 8 | 256 / 122 | 246 / 121 |
| 16 | 395 / 124 | 381 / 116 |

and on c9g.16xlarge 395 / 160 at 16 threads, 711 / 177 at 32 and 1,107 / 169 at 64 (512 tokens); on c6g.4xlarge (Graviton2) 109 / 71 at 8 threads and 211 / 98 at 16 (512 tokens), 103 / 65 and 201 / 94 (2000 tokens). Decode is unchanged (84 to 90 tok/s on c9g.4xlarge, 47 to 71 on c6g.4xlarge).

### x86, Qwen3.5 decode: the DeltaNet step on the thread pool

Writing a token, the x86 Qwen3.5 build ran each DeltaNet layer's work between its two matmuls on the calling thread alone: the causal conv and SiLU of the q, k and v channels, the l2norms, the a and b dots, the 16 heads' state updates, the gated norm and silu(z) * o. The pool's threads waited for it: at 8 threads on c7i, `perf` put 19% of all samples in their spin loop (12.5% for Qwen3-1.7B Q8_0). llama.cpp splits its gated delta net over the threads by head. That work is now one pool job over the key heads, each doing for its own channels and value heads what a prompt chunk's job does for each token ([above](#x86-qwen35-chunk-work-between-the-matmuls)). Every channel and head keeps its operations: Qwen3.5-2B Q8_0 and Q4_K_M, `--fast-prompt` and `--exact`, 64 tokens after "Hi" and 32 after a 2,000-token prompt, logits and text identical to the build before at 1, 5, 8 and 16 threads on c7i and c7a. Prompt reading is unchanged (within 1%).

c7i.4xlarge and c7a.4xlarge, `--fast-prompt` (the images' mode), median of 3, llama.cpp b12855 `llama-bench -n 32` at depth 0 and 2,048 interleaved with the engine on the same instance, the faster of `-fa 0` and `-fa 1`. Decode tok/s, before / after / llama.cpp:

| machine | model | threads | empty | after 2,000 tokens |
|---|---|---:|---:|---:|
| c7i | Qwen3.5-2B Q8_0 | 8 | 35.7 / 39.2 / 39.3 | 34.4 / 37.1 / 37.7 |
| c7i | Qwen3.5-2B Q8_0 | 16 | 41.4 / 46.6 / 41.3 | 39.4 / 44.2 / 39.7 |
| c7i | Qwen3.5-2B Q4_K_M | 8 | 40.8 / 45.2 / 37.2 | 38.6 / 42.5 / 35.2 |
| c7i | Qwen3.5-2B Q4_K_M | 16 | 49.3 / 56.5 / 44.6 | 46.7 / 52.8 / 42.6 |
| c7a | Qwen3.5-2B Q8_0 | 8 | 35.1 / 36.8 / 33.1 | 34.0 / 35.6 / 32.2 |
| c7a | Qwen3.5-2B Q8_0 | 16 | 35.2 / 37.0 / 34.8 | 34.3 / 36.0 / 34.1 |
| c7a | Qwen3.5-2B Q4_K_M | 8 | 44.2 / 46.8 / 47.1 | 42.2 / 44.7 / 45.6 |
| c7a | Qwen3.5-2B Q4_K_M | 16 | 44.3 / 47.1 / 50.6 | 42.8 / 45.4 / 49.2 |

`--exact` gives the same rows within 1% (c7i Q8_0 at 8 threads after 2,000 tokens: 37.4). Still behind: c7i Q8_0 at 8 threads after 2,000 tokens (0.98 to 0.99x), and the Q4_K_M file on c7a (0.92 to 0.99x), whose 5- and 6-bit tensors the loader makes 8-bit rows, as with the other Q4_K_M files there.

## Embeddings and reranking, Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B

Through the server against llama.cpp b12855's `llama-server` (`--embedding --pooling last`, `--reranking`) on the same machine and thread count, one request at a time, Q8_0 on both sides: TIE's `.asmbin` export; for llama.cpp, Qwen's `Qwen3-Embedding-0.6B-Q8_0.gguf` and its own conversion of the reranker. Embeddings and the x86 reranking rows: TIE on main ac05032 with the embedding and reranking commits; the Graviton reranking rows: the same commits on the previous main, f77b2bd.

Embeddings per second, TIE / llama.cpp, inputs of 16, 128 and 512 tokens, one input or a batch of 16 per request:

| machine | threads | 16, one | 16, batch | 128, one | 128, batch | 512, one |
|---|---:|---:|---:|---:|---:|---:|
| Graviton4 (c8g.4xlarge) | 8 | 59.2 / 54.6 | 59.7 / 56.3 | 9.0 / 4.9 | 9.1 / 4.9 | 1.8 / 0.6 |
| Graviton4 (c8g.4xlarge) | 16 | 84.8 / 82.0 | 93.1 / 75.0 | 14.6 / 6.1 | 15.1 / 6.2 | 3.0 / 1.1 |
| Graviton3 (c7g.4xlarge) | 8 | 52.6 / 51.3 | 53.9 / 53.2 | 7.7 / 4.3 | 7.7 / 4.4 | 1.5 / 0.5 |
| Graviton3 (c7g.4xlarge) | 16 | 75.0 / 81.2 | 81.4 / 77.6 | 13.1 / 5.6 | 13.4 / 5.6 | 2.7 / 1.0 |
| c7i.4xlarge | 8 | 36.1 / 44.8 | 35.9 / 46.3 | 6.1 / 9.0 | 6.3 / 9.3 | 1.5 / 2.3 |
| c7i.4xlarge | 16 | 32.4 / 52.0 | 33.2 / 56.8 | 6.9 / 10.0 | 6.7 / 10.1 | 1.6 / 2.7 |
| c7a.4xlarge | 8 | 33.8 / 38.5 | 34.5 / 39.5 | 6.7 / 6.3 | 6.7 / 6.3 | 1.6 / 1.4 |
| c7a.4xlarge | 16 | 39.8 / 59.3 | 41.2 / 61.7 | 11.0 / 10.5 | 11.2 / 10.4 | 2.7 / 2.7 |

On Graviton TIE is 1.8 to 3.0 times llama.cpp from 128 tokens on, and 0.92 to 1.24 at 16 tokens. On x86 it is not ahead: 0.6 to 0.8 of llama.cpp on c7i at every size; on c7a 1.0 to 1.1 from 128 tokens and 0.67 to 0.88 at 16.

Reranking, 16 documents of 128 tokens and a 16-token query per request, documents per second:

| machine | threads | TIE | llama.cpp | ratio |
|---|---:|---:|---:|---:|
| Graviton4 (c8g.4xlarge) | 8 | 7.1 | 1.9 | 3.7 |
| Graviton4 (c8g.4xlarge) | 16 | 11.8 | 3.7 | 3.2 |
| Graviton3 (c7g.4xlarge) | 8 | 6.1 | 1.7 | 3.6 |
| Graviton3 (c7g.4xlarge) | 16 | 10.5 | 3.3 | 3.2 |
| c7i.4xlarge | 8 | 5.9 | 5.0 | 1.2 |
| c7i.4xlarge | 16 | 5.2 | 6.2 | 0.8 |
| c7a.4xlarge | 8 | 5.5 | 3.5 | 1.5 |
| c7a.4xlarge | 16 | 8.7 | 6.6 | 1.3 |

The x86 rows are with SCORE and POINT prompt runs through the batched prefill; before it, the x86 engine read them one token at a time and managed 1.1 and 0.9 documents per second on c7i, 1.0 and 0.8 on c7a. c7i is slower at 16 threads than at 8 (8 cores, 2 threads each; c7a has 16 cores). Batches of 16 inputs or documents of 512 tokens were not measured: the server packs a batch into engine requests by their 64 KiB size, not by tokens, so 16 × 512 tokens went to the engine as one request and the engine refused it against the 4096-token context the runs used (HTTP 400, `context_length_exceeded`).

## Graviton4, SmolLM2 and Granite 3.x

Stock Q8_0 GGUF files (bartowski's), c8g.4xlarge (Graviton4, 16 vCPU), fast build, median of 3; llama.cpp b12855's `llama-bench`, the faster of flash attention off and on. Prompts of about 512 and 2048 tokens; decode with that much context in the cache. tok/s, TIE / llama.cpp:

| model | threads | prompt, 512 | prompt, 2048 | decode, empty | decode, 2048 |
|---|---:|---:|---:|---:|---:|
| SmolLM2-1.7B-Instruct | 8 | 292 / 237 | 175 / 138 | 69.8 / 75.6 | 52.9 / 42.9 |
| SmolLM2-1.7B-Instruct | 16 | 484 / 412 | 284 / 250 | 115.1 / 112.5 | 81.0 / 70.0 |
| granite-3.1-2b-instruct | 8 | 213 / 148 | 146 / 86 | 55.5 / 49.8 | 35.7 / 28.8 |
| granite-3.1-2b-instruct | 16 | 368 / 260 | 254 / 156 | 81.9 / 73.0 | 56.5 / 46.5 |
| granite-3.1-8b-instruct | 8 | 74.5 / 55.2 | 56.4 / 37.3 | 18.0 / 16.3 | 14.0 / 11.0 |
| granite-3.1-8b-instruct | 16 | 130 / 100 | 100 / 67.9 | 27.6 / 26.2 | 22.0 / 19.2 |

SmolLM2-1.7B at 8 threads with an empty context is the one case where llama.cpp decodes faster (0.92×). Every ratio, the 512-context decode and the checks: [MODELS.md](MODELS.md#smollm2-and-granite-3x-gguf).

## Graviton4, Granite 4.0-H (Mamba-2 hybrid)

IBM's GGUF files, m8g.4xlarge (Graviton4, 16 vCPU, Spot), `scripts/bench/reproduce.sh` with the files pinned in `pins.tsv`: prompt = reading `prompt.txt` (513 tokens) against `llama-bench -p 513`, decode = writing 64 tokens against `llama-bench -n 64`; llama.cpp b12855, flash attention at its default; median of 3 interleaved rounds. tok/s, TIE / llama.cpp, the server's mode (`--fast`):

| model | threads | prompt | decode |
|---|---:|---:|---:|
| granite-4.0-h-350m Q8_0 | 1 | 252 / 146 | 77.7 / 59.2 |
| granite-4.0-h-350m Q8_0 | 8 | 1491 / 1040 | 315 / 235 |
| granite-4.0-h-350m Q8_0 | 16 | 2244 / 1779 | 465 / 294 |
| granite-4.0-h-1b Q8_0 | 1 | 64.5 / 41.5 | 19.1 / 16.6 |
| granite-4.0-h-1b Q8_0 | 8 | 406 / 304 | 84.0 / 72.1 |
| granite-4.0-h-1b Q8_0 | 16 | 641 / 529 | 130 / 110 |
| granite-4.0-h-micro Q8_0 | 1 | 30.4 / 22.1 | 9.1 / 8.4 |
| granite-4.0-h-micro Q8_0 | 8 | 202 / 164 | 43.0 / 36.9 |
| granite-4.0-h-micro Q8_0 | 16 | 329 / 291 | 64.9 / 60.1 |
| granite-4.0-h-micro Q4_K_M | 1 | 29.1 / 16.2 | 10.0 / 7.4 |
| granite-4.0-h-micro Q4_K_M | 8 | 190 / 119 | 58.5 / 45.4 |
| granite-4.0-h-micro Q4_K_M | 16 | 314 / 209 | 88.2 / 70.2 |

The same-binary A/A spread was 1.2% or less on every row. TIE wrote the same text at every thread count and round. Exact mode (`--exact`), the same machine right after:

| model | threads | prompt | decode |
|---|---:|---:|---:|
| granite-4.0-h-350m Q8_0 | 1 | 252 / 145 | 76.7 / 61.2 |
| granite-4.0-h-350m Q8_0 | 16 | 2245 / 1780 | 458 / 297 |
| granite-4.0-h-1b Q8_0 | 1 | 64.9 / 41.7 | 19.1 / 16.7 |
| granite-4.0-h-1b Q8_0 | 16 | 642 / 528 | 128 / 110 |
| granite-4.0-h-micro Q8_0 | 1 | 30.4 / 22.0 | 9.1 / 8.1 |
| granite-4.0-h-micro Q8_0 | 8 | 202 / 164 | 41.1 / 36.3 |
| granite-4.0-h-micro Q8_0 | 16 | 327 / 290 | 62.4 / 59.6 |
| granite-4.0-h-micro Q4_K_M | 1 | 26.7 / 16.0 | 10.0 / 7.2 |
| granite-4.0-h-micro Q4_K_M | 8 | 180 / 119 | 57.2 / 42.3 |
| granite-4.0-h-micro Q4_K_M | 16 | 302 / 208 | 78.4 / 67.2 |

In exact mode the A/A spread reached 3.6% (micro Q8_0, 16 threads) and 12.3% (micro Q4_K_M, 16 threads); every ratio there is larger than its spread.

## x86, Granite 4.0-H (Mamba-2 hybrid)

IBM's GGUF files, `scripts/bench/reproduce.sh` with the files pinned in `pins.tsv` (as on Graviton4 above): prompt = reading `prompt.txt` (513 tokens) against `llama-bench -p 513`, decode = writing 64 tokens against `llama-bench -n 64`; llama.cpp b12855 (`GGML_NATIVE=ON`); median of 3 interleaved rounds; `MODE=exact` (`--exact`) then `MODE=fast` (`--fast`) on the same Spot instance. tok/s, TIE / llama.cpp (llama.cpp's own numbers do not depend on the mode).

m7i.4xlarge (Xeon Platinum 8488C, Sapphire Rapids, 16 vCPU):

| model | threads | prompt exact | decode exact | prompt fast | decode fast |
|---|---:|---:|---:|---:|---:|
| granite-4.0-h-350m Q8_0 | 1 | 504 / 219 | 32.7 / 30.3 | 500 / 216 | 32.4 / 29.8 |
| granite-4.0-h-350m Q8_0 | 8 | 2726 / 1410 | 218 / 170 | 2699 / 1385 | 218 / 170 |
| granite-4.0-h-350m Q8_0 | 16 | 2890 / 1450 | 233 / 182 | 2886 / 1444 | 234 / 184 |
| granite-4.0-h-1b Q8_0 | 1 | 136 / 46.5 | 7.4 / 6.8 | 136 / 46.6 | 7.4 / 6.9 |
| granite-4.0-h-1b Q8_0 | 8 | 833 / 329 | 52.7 / 47.0 | 834 / 331 | 53.0 / 47.2 |
| granite-4.0-h-1b Q8_0 | 16 | 830 / 361 | 59.4 / 48.4 | 831 / 360 | 59.3 / 48.3 |
| granite-4.0-h-micro Q8_0 | 1 | 62.0 / 29.9 | 3.6 / 3.5 | 64.8 / 30.4 | 3.7 / 3.5 |
| granite-4.0-h-micro Q8_0 | 8 | 433 / 208 | 26.0 / 24.5 | 432 / 211 | 26.3 / 24.9 |
| granite-4.0-h-micro Q8_0 | 16 | 417 / 227 | 28.2 / 25.4 | 420 / 224 | 28.5 / 25.6 |
| granite-4.0-h-micro Q4_K_M | 1 | 55.6 / 40.4 | 4.7 / 4.2 | 75.4 / 41.6 | 4.7 / 4.2 |
| granite-4.0-h-micro Q4_K_M | 8 | 369 / 281 | 33.3 / 28.7 | 517 / 293 | 33.4 / 28.8 |
| granite-4.0-h-micro Q4_K_M | 16 | 385 / 337 | 41.0 / 32.4 | 510 / 359 | 41.1 / 32.4 |

m7a.4xlarge (EPYC 9R14, Zen 4, 16 vCPU):

| model | threads | prompt exact | decode exact | prompt fast | decode fast |
|---|---:|---:|---:|---:|---:|
| granite-4.0-h-350m Q8_0 | 1 | 316 / 175 | 65.4 / 54.2 | 316 / 175 | 65.5 / 54.7 |
| granite-4.0-h-350m Q8_0 | 8 | 1747 / 975 | 188 / 137 | 1748 / 975 | 189 / 137 |
| granite-4.0-h-350m Q8_0 | 16 | 2970 / 1667 | 191 / 145 | 2993 / 1670 | 191 / 147 |
| granite-4.0-h-1b Q8_0 | 1 | 75.8 / 39.8 | 16.1 / 13.6 | 75.9 / 40.0 | 16.2 / 13.6 |
| granite-4.0-h-1b Q8_0 | 8 | 500 / 262 | 44.5 / 39.9 | 503 / 261 | 44.5 / 39.9 |
| granite-4.0-h-1b Q8_0 | 16 | 867 / 462 | 45.3 / 40.6 | 864 / 463 | 45.5 / 40.6 |
| granite-4.0-h-micro Q8_0 | 1 | 36.5 / 18.2 | 6.3 / 5.7 | 36.6 / 18.1 | 6.6 / 5.7 |
| granite-4.0-h-micro Q8_0 | 8 | 260 / 130 | 21.1 / 19.8 | 261 / 130 | 21.0 / 19.9 |
| granite-4.0-h-micro Q8_0 | 16 | 485 / 237 | 21.6 / 20.3 | 486 / 237 | 21.6 / 20.3 |
| granite-4.0-h-micro Q4_K_M | 1 | 35.5 / 24.1 | 7.8 / 11.3 | 38.3 / 24.1 | 7.5 / 11.2 |
| granite-4.0-h-micro Q4_K_M | 8 | 254 / 163 | 32.3 / 31.9 | 275 / 160 | 32.4 / 32.0 |
| granite-4.0-h-micro Q4_K_M | 16 | 479 / 296 | 33.8 / 32.3 | 515 / 295 | 33.8 / 32.4 |

TIE wrote the same text at every thread count and round in both modes on both machines; the A/A spread was 1.5% or less on every row but micro Q8_0 at 1 thread (3.3% m7i exact, 8.9% / 3.8% m7a exact / fast), where every ratio is larger. TIE is faster on every row but one: micro Q4_K_M at 1 thread on the EPYC wrote 7.8 (exact) / 7.5 (fast) tokens per second against llama.cpp's 11.3, the one-token Q4_K rows then being AVX2 only. Main has since moved those rows to AVX-512 VNNI with the same bytes (`q4k1v_body`, [x86, Q4_K decode rows on AVX-512 VNNI](#x86-q4_k-decode-rows-on-avx-512-vnni)): 8.3 there on m7a at one thread, still behind llama.cpp's 11.2, and since [x86, Zen 4 decode at one to four threads](#x86-zen-4-decode-at-one-to-four-threads) 9.8 against 11.0; from 2 threads on, and on the Xeon, TIE leads.

## Nemotron 3 Nano 4B (Mamba-2 hybrid)

NVIDIA's `NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf`, `scripts/bench/reproduce.sh` with the file pinned in `pins.tsv` (`MODELS=nemotron-3-nano-4b-q4_k_m THREADS="1 8 16"`): prompt = reading `prompt.txt` (505 tokens with this tokenizer) against `llama-bench -p 505`, decode = writing 64 tokens against `llama-bench -n 64`; llama.cpp b12855 (`GGML_NATIVE=ON`); median of 3 interleaved rounds, Spot instances, us-west-2. tok/s, TIE / llama.cpp.

m8g.4xlarge (Graviton4, 16 vCPU):

| threads | prompt exact | decode exact | prompt fast | decode fast |
|---:|---:|---:|---:|---:|
| 1 | 25.4 / 6.6 | 7.8 / 4.9 | 26.5 / 6.6 | 7.8 / 4.9 |
| 8 | 161 / 48.2 | 40.2 / 31.1 | 164 / 48.2 | 42.5 / 31.1 |
| 16 | 265 / 83.8 | 66.5 / 51.0 | 270 / 83.9 | 66.7 / 51.0 |

m7i.4xlarge (Xeon Platinum 8488C, Sapphire Rapids, 16 vCPU):

| threads | prompt exact | decode exact | prompt `--fast-prompt` | decode `--fast-prompt` |
|---:|---:|---:|---:|---:|
| 1 | 61.5 / 15.9 | 3.6 / 3.1 | 60.8 / 15.8 | 3.6 / 3.2 |
| 8 | 376 / 110 | 26.0 / 20.7 | 386 / 108 | 25.8 / 21.1 |
| 16 | 387 / 128 | 28.6 / 25.9 | 388 / 130 | 28.6 / 26.8 |

The `--fast-prompt` columns (the server's mode on this CPU) ran on a second m7i.4xlarge after the first was taken back by a Spot interruption. The A/A spread was 0.7% or less on every row but the m7i's `--fast-prompt` row at 1 thread (2.9%). TIE wrote the same text at every thread count and round, and llama.cpp did too. The file's Q4_K_M has `Q5_0` matrices wherever a row is dim = 3136 long (3136 is no multiple of 256); TIE reads them as its 8-bit rows (no arithmetic: `q - 16`) and runs them on its Q8_0 kernels. Where llama.cpp's time goes on this file was not profiled.

An Apple M5 Max (Linux arm64 container, 18 CPUs, `--fast`), the same script, while other containers ran on the machine (llama.cpp's 16-thread decode, 1.2 tok/s, and the 18% A/A spread there say how much): 1 thread 35.5 / 11.5 prompt, 13.7 / 9.1 decode; 8 threads 194 / 66.4 and 57.7 / 34.6.

## x86, SmolLM2 and Granite 3.x

The same files on c7i.4xlarge (Intel Sapphire Rapids, 8 cores, 16 vCPU) and c7a.4xlarge (AMD Zen 4, 16 vCPU), x86 default build, mean of 2 runs; llama.cpp b12855 `llama-bench`, the faster of flash attention off and on. tok/s, TIE / llama.cpp:

| machine | model | threads | prompt, 512 | prompt, 2048 | decode, empty | decode, 2048 |
|---|---|---:|---:|---:|---:|---:|
| c7a.4xlarge | SmolLM2-1.7B-Instruct | 8 | 246 / 267 | 190 / 238 | 38.5 / 39.7 | 28.2 / 28.3 |
| c7a.4xlarge | SmolLM2-1.7B-Instruct | 16 | 451 / 504 | 335 / 443 | 38.1 / 40.5 | 28.1 / 29.1 |
| c7a.4xlarge | granite-3.1-2b-instruct | 8 | 170 / 173 | 143 / 155 | 27.0 / 26.5 | 23.0 / 20.9 |
| c7a.4xlarge | granite-3.1-2b-instruct | 16 | 313 / 319 | 264 / 287 | 26.1 / 27.2 | 18.8 / 22.2 |
| c7a.4xlarge | granite-3.1-8b-instruct | 8 | 53.7 / 56.8 | 49.7 / 53.3 | 8.7 / 8.6 | 7.9 / 7.7 |
| c7a.4xlarge | granite-3.1-8b-instruct | 16 | 104 / 110 | 96.1 / 102 | 8.8 / 8.8 | 7.8 / 8.0 |
| c7i.4xlarge | SmolLM2-1.7B-Instruct | 8 | 248 / 580 | 177 / 458 | 44.2 / 46.5 | 31.8 / 31.6 |
| c7i.4xlarge | SmolLM2-1.7B-Instruct | 16 | 254 / 679 | 204 / 544 | 42.5 / 49.3 | 31.6 / 34.2 |
| c7i.4xlarge | SmolLM2-1.7B-Instruct, `--fast-prompt` | 8 | 452 / 580 | 265 / 458 | 46.3 / 46.5 | 31.5 / 31.6 |
| c7i.4xlarge | SmolLM2-1.7B-Instruct, `--fast-prompt` | 16 | 464 / 679 | 316 / 544 | 44.2 / 49.3 | 31.3 / 34.2 |
| c7i.4xlarge | granite-3.1-2b-instruct | 8 | 168 / 360 | 143 / 279 | 31.0 / 30.4 | 25.4 / 23.2 |
| c7i.4xlarge | granite-3.1-2b-instruct | 16 | 167 / 405 | 150 / 329 | 29.4 / 32.1 | 24.4 / 25.2 |
| c7i.4xlarge | granite-3.1-2b-instruct, `--fast-prompt` | 8 | 341 / 360 | 257 / 279 | 31.0 / 30.4 | 25.3 / 23.2 |
| c7i.4xlarge | granite-3.1-2b-instruct, `--fast-prompt` | 16 | 329 / 405 | 254 / 329 | 29.4 / 32.1 | 24.0 / 25.2 |
| c7i.4xlarge | granite-3.1-8b-instruct | 8 | 51.1 / 132 | 47.5 / 116 | 10.8 / 9.8 | 9.3 / 8.5 |
| c7i.4xlarge | granite-3.1-8b-instruct | 16 | 58.8 / 148 | 54.5 / 132 | 10.6 / 10.2 | 8.8 / 8.9 |
| c7i.4xlarge | granite-3.1-8b-instruct, `--fast-prompt` | 8 | 150 / 132 | 124 / 116 | 10.8 / 9.8 | 9.3 / 8.5 |
| c7i.4xlarge | granite-3.1-8b-instruct, `--fast-prompt` | 16 | 139 / 148 | 118 / 132 | 10.7 / 10.2 | 8.9 / 8.9 |

On c7i llama.cpp reads prompts with AMX; `--fast-prompt` (on by itself in the server images on AMX CPUs) closes most of the gap. The checks: [MODELS.md](MODELS.md#x86-on-the-real-files).

### x86, prompt attention in groups of tokens with one head per item

Models with an odd number of query heads per KV head (SmolLM2: one, Phi-4-mini: three, Qwen2.5-0.5B: seven) read a prompt chunk's attention one token at a time. They now walk the cached K and V once for each group of 8 tokens, as the models with pairs of heads do, with the operations of one head per token in the same order: text and logits identical to the build before in `--exact` and `--fast`, `--kv f16` and `--kv f32` (SmolLM2-1.7B, Phi-4-mini, Qwen2.5-0.5B, Qwen3-0.6B Q8_0; about 800-token prompts at 1, 7 and 16 threads, 2,500 at 16; c7i and c7a). SmolLM2-1.7B Q8_0, `--fast-prompt` with the 16-bit cache, best of 3, prompt tok/s, before / after / llama.cpp b12855 (the faster of `-fa 0` and `-fa 1`, 750, 2,048 and 6,144 tokens) on the same instance:

| machine | threads | ~800 tokens | ~2,500 tokens | ~6,500 tokens |
|---|---:|---:|---:|---:|
| c7i.4xlarge | 8 | 454 / 505 / 445 | 295 / 360 / 370 | 159 / 207 / 234 |
| c7i.4xlarge | 16 | 424 / 464 / 508 | 289 / 346 / 436 | 165 / 213 / 291 |
| c7a.4xlarge | 8 | 420 / 454 / 259 | 301 / 356 / 232 | 169 / 232 / 170 |
| c7a.4xlarge | 16 | 750 / 831 / 492 | 548 / 662 / 438 | 277 / 439 / 324 |

SmolLM2 prompts on c7i at 8 threads are now 0.88 to 1.13x llama.cpp (were 0.68 to 1.02x), at 16 threads 0.73 to 0.91x (were 0.57 to 0.83x); on c7a 1.35 to 1.75x.

### x86, attention on AVX-512

On CPUs with AVX-512 and heads of 64 or 128, attention widens each block of 32 cached K rows once for all of an item's tokens and heads, sums eight scores together and lets two rows or heads share each V row, with the operations of each score and output element unchanged: text and logits identical to the build before for Qwen3-0.6B, Qwen3-1.7B Q4_K_M, SmolLM2-1.7B, Phi-4-mini, Qwen2.5-0.5B and Mistral-7B Q4_K_M in `--exact`, `--fast-prompt` and `--fast` (c7i and c7a), and the same hashes on c7i, c7a and c8g in every mode with `--kv f16` and `--kv f32`. `--fast-prompt`, median of 3, prompt tok/s, before / after / llama.cpp b12855 `-fa 1` (the same token counts) on the same instance:

| machine | model | threads | ~900 tokens | ~2,500 tokens | ~6,500 tokens |
|---|---|---:|---:|---:|---:|
| c7i.4xlarge | SmolLM2-1.7B Q8_0 | 8 | 574 / 666 / 432 | 401 / 531 / 357 | 225 / 345 / 227 |
| c7i.4xlarge | SmolLM2-1.7B Q8_0 | 16 | 554 / 638 / 491 | 396 / 526 / 405 | 231 / 361 / 285 |
| c7a.4xlarge | SmolLM2-1.7B Q8_0 | 8 | 449 / 479 / 254 | 357 / 413 / 223 | 232 / 300 / 166 |
| c7a.4xlarge | SmolLM2-1.7B Q8_0 | 16 | 729 / 773 / 480 | 587 / 672 / 416 | 387 / 490 / 314 |

Other models, 2,160 to 2,560-token prompts, 16 threads, c7i / c7a: Qwen3-0.6B Q8_0 775 / 1165 / 842 and 1225 / 1390 / 985; Phi-4-mini Q8_0 252 / 317 / 222 and 328 / 357 / 225; Mistral-7B Q4_K_M 146 / 169 / 114 and 171 / 179 / 139; Qwen2.5-0.5B Q8_0 1188 / 1743 / 1512 and 1893 / 2237 / 1477.

Writing 64 tokens after a prompt, 16 threads, before / after / llama.cpp at the same depth (the faster of `-fa 0` and `-fa 1`): Qwen3-0.6B after 6,103 tokens 54.5 / 56.2 / 38.7 on c7i, 53.9 / 54.3 / 41.5 on c7a; Mistral-7B Q4_K_M after 2,560 tokens 16.1 / 15.9 / 11.5 on c7i, 14.16 / 14.17 / 14.33 on c7a. On c7a Mistral's attention already costs about half of llama.cpp's per token; the 1% gap is in the Q4_K weights (15.0 against llama.cpp's 16.5 with no context, on the main before the AMX prompt kernels).

## Graviton4, Phi-4-mini

bartowski's Phi-4-mini-instruct Q8_0 GGUF file, same setup as above (c8g.4xlarge, Graviton4, 16 vCPU, fast build, median of 3; llama.cpp b12855 `llama-bench`, the faster of flash attention off and on). tok/s, TIE / llama.cpp:

| model | threads | prompt, 512 | prompt, 2048 | decode, empty | decode, 2048 |
|---|---:|---:|---:|---:|---:|
| Phi-4-mini-instruct | 8 | 163 / 119 | 98.9 / 73.2 | 35.6 / 36.1 | 24.7 / 22.9 |
| Phi-4-mini-instruct | 16 | 279 / 215 | 178 / 133 | 60.7 / 57.4 | 39.8 / 39.0 |

At 8 threads with an empty context llama.cpp decodes slightly faster (0.99×). The checks: [MODELS.md](MODELS.md#phi-4-mini-gguf).

## x86, Phi-4-mini

The same file on the x86 engine (default build): c7i.4xlarge (Xeon Platinum 8488C, Sapphire Rapids, 8 cores, 16 vCPU) and c7a.4xlarge (EPYC 9R14, Zen 4, 16 cores). Median of 3; prompts of 551 and 2,151 tokens against llama.cpp's 512 and 2,048; llama.cpp b12855 `llama-bench` (`-DGGML_NATIVE=ON`: AMX on the c7i), the faster of flash attention off and on. tok/s, TIE / llama.cpp:

| machine | threads | prompt 512 | prompt 2048 | decode, empty | decode, 2048 in cache |
|---|---:|---:|---:|---:|---:|
| c7a | 8 | 125 / 135 | 107 / 120 | 18.4 / 18.4 | 15.4 / 15.6 |
| c7a | 16 | 240 / 262 | 204 / 232 | 18.5 / 18.5 | 14.7 / 16.7 |
| c7i | 8 | 109 / 287 | 87.4 / 241 | 21.5 / 21.1 | 16.5 / 17.3 |
| c7i | 16 | 112 / 320 | 102 / 268 | 21.1 / 21.9 | 14.6 / 18.3 |
| c7i, `--fast-prompt` | 8 | 274 / 287 | 176 / 241 | 21.6 / 21.1 | 17.3 / 17.3 |
| c7i, `--fast-prompt` | 16 | 273 / 320 | 190 / 268 | 21.3 / 21.9 | 14.9 / 18.3 |

On the c7i the exact kernels read prompts at 0.35 to 0.38 of llama.cpp's AMX speed, as with Qwen3 above; `--fast-prompt` (AMX) brings that to 0.71 to 0.95, with output of its own. Decode with 2048 tokens in the cache at 16 threads was 0.79 to 0.88 of llama.cpp's; it is now 0.95 on the c7a and 1.06 on the c7i ([x86, decode at 16 threads](#x86-decode-at-16-threads)). The checks: [MODELS.md](MODELS.md#phi-4-mini-gguf).

## Graviton4 and Sapphire Rapids, Qwen3-8B to 32B, Llama 3.1-8B, Qwen2.5-7B

Stock Q8_0 GGUF files, one AWS instance per model, run 20261203-1911 (raw output: `bigmodels-hw2/20261203-1911` in the benchmark bucket). Files: Qwen's own `Qwen3-8B-Q8_0.gguf`, `Qwen3-14B-Q8_0.gguf` and `Qwen3-32B-Q8_0.gguf`, bartowski's `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` and `Qwen2.5-7B-Instruct-Q8_0.gguf`, at the revisions and sha256 in [VERIFICATION.md](VERIFICATION.md#qwen3-8b-to-32b-llama-31-8b-qwen25-7b-real-files).

- ARM: c8g.4xlarge (Graviton4, 16 vCPU, 32 GiB) for the 7B and 8B files, r8g.4xlarge (Graviton4, 16 vCPU, 128 GiB) for 14B and 32B. Fast build (`make inference-a64-fast`).
- x86: c7i.4xlarge (Sapphire Rapids, 8 cores, 16 vCPU, 32 GiB) for the 7B and 8B files, r7i.4xlarge (the same CPU, 128 GiB) for 14B. Default build (`make inference`). Qwen3-32B was not run on x86 here; Qwen's Q4_K_M files of Qwen3-14B and 32B: [below](#x86-qwen3-14b-and-qwen3-32b-q4_k_m).
- This engine: `asm-llm -m FILE -p PROMPT --raw -n 64 -t N -c 2048`, median of 3. The prompt is 22 copies of one 23-word sentence; decode is measured after that prompt and after "Hello" (an empty context).
- llama.cpp b12855 (commit 9a278b0), built on the machine: `llama-bench -m FILE -p 512 -n 64 -t N -fa 0,1 -r 3`, the faster of flash attention off and on.

ARM, tok/s, TIE / llama.cpp (ratio):

| model | instance | threads | prompt | decode, empty | decode after the prompt (TIE) |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | c8g.4xlarge | 8 | 86.4 / 63.8 (1.35×) | 20.0 / 19.5 (1.03×) | 18.8 |
| Qwen3-8B | c8g.4xlarge | 16 | 151.6 / 115.4 (1.31×) | 33.4 / 31.8 (1.05×) | 31.1 |
| Qwen2.5-7B-Instruct | c8g.4xlarge | 8 | 90.1 / 73.1 (1.23×) | 20.6 / 19.0 (1.08×) | 19.3 |
| Qwen2.5-7B-Instruct | c8g.4xlarge | 16 | 157.4 / 136.0 (1.16×) | 32.7 / 31.4 (1.04×) | 30.8 |
| Llama-3.1-8B-Instruct | c8g.4xlarge | 8 | 87.3 / 65.9 (1.33×) | 19.9 / 19.4 (1.03×) | 17.6 |
| Llama-3.1-8B-Instruct | c8g.4xlarge | 16 | 152.6 / 120.2 (1.27×) | 31.1 / 30.1 (1.03×) | 29.1 |
| Qwen3-14B | r8g.4xlarge | 8 | 45.9 / 35.6 (1.29×) | 9.9 / 11.0 (0.90×) | 9.7 |
| Qwen3-14B | r8g.4xlarge | 16 | 80.2 / 67.0 (1.20×) | 17.1 / 16.6 (1.02×) | 15.8 |
| Qwen3-32B | r8g.4xlarge | 8 | 19.7 / 13.6 (1.45×) | 4.95 / 4.58 (1.08×) | 4.17 |
| Qwen3-32B | r8g.4xlarge | 16 | 35.4 / 26.6 (1.33×) | 7.78 / 7.55 (1.03×) | 7.40 |

x86, tok/s. The prompt with the default exact path and with `--fast-prompt` (the 8-bit AMX path the images use on these CPUs); decode is the same either way:

| model | instance | threads | prompt, exact / `--fast-prompt` / llama.cpp | decode, empty, TIE / llama.cpp |
|---|---|---:|---:|---:|
| Qwen3-8B | c7i.4xlarge | 8 | 51.3 / 151.4 / 122.4 (0.42×, 1.24×) | 11.3 / 10.6 (1.06×) |
| Qwen3-8B | c7i.4xlarge | 16 | 56.0 / 132.0 / 157.0 (0.36×, 0.84×) | 11.4 / 11.2 (1.02×) |
| Qwen2.5-7B-Instruct | c7i.4xlarge | 8 | 64.3 / 191.2 / 180.8 (0.36×, 1.06×) | 12.6 / 12.0 (1.05×) |
| Qwen2.5-7B-Instruct | c7i.4xlarge | 16 | 73.4 / 190.5 / 207.7 (0.35×, 0.92×) | 12.2 / 11.8 (1.03×) |
| Llama-3.1-8B-Instruct | c7i.4xlarge | 8 | 48.9 / 141.9 / 120.4 (0.41×, 1.18×) | 11.4 / 10.7 (1.07×) |
| Llama-3.1-8B-Instruct | c7i.4xlarge | 16 | 54.7 / 128.7 / 132.5 (0.41×, 0.97×) | 11.3 / 11.1 (1.01×) |
| Qwen3-14B | r7i.4xlarge | 8 | 26.0 / 80.8 / 83.0 (0.31×, 0.97×) | 6.56 / 6.05 (1.09×) |
| Qwen3-14B | r7i.4xlarge | 16 | 35.9 / 76.5 / 74.9 (0.48×, 1.02×) | 6.21 / 6.17 (1.01×) |

- llama.cpp decodes faster in one case: Qwen3-14B on Graviton4 at 8 threads (0.90×; 1.04× in a later run, [below](#qwen3-14b-and-32b-with-q4_k_m-and-qwen3-32b-on-48-vcpus)).
- On x86 the exact prompt path is 0.31 to 0.48× llama.cpp; `--fast-prompt` is 0.84 to 1.24×, behind at 16 threads on three of the four files. Decode on x86 is level (1.01 to 1.09×).
- Loading, `-p hi -n 1` with the page cache dropped first ("cold") and again ("warm"): cold 61 to 67 s for the 7B and 8B files, 119 to 120 s for 14B, 265 s for 32B (about 130 MB/s from the instance's disk on every one); warm 1.9 to 2.0 s (ARM) and 3.5 to 4.2 s (x86) for 7B and 8B, 3.3 s and 6.6 s for 14B, 7.4 s for 32B.
- Peak resident memory of that run: on ARM the file size within 0.03 GB (8.73 GB for Qwen3-8B, 15.72 GB for 14B, 34.84 GB for 32B); on x86 0.58 to 0.85 GB more (9.39 GB for Qwen3-8B, 16.55 GB for 14B). The KV cache grows on top as the context fills ([MODELS.md](MODELS.md#memory)).
- One instance per type and one run; repeatability across instances is not tested.

### Qwen3-14B and 32B with Q4_K_M, and Qwen3-32B on 48 vCPUs

Qwen's own `Qwen3-14B-Q4_K_M.gguf` and `Qwen3-32B-Q4_K_M.gguf` beside the Q8_0 files, on r8g.4xlarge (Graviton4, 16 vCPU, 128 GiB) and c8g.12xlarge (Graviton4, 48 vCPU, 96 GiB), run 20261204-r15. Default build and mode (`--exact`), with the exact Q4_K prompt kernel [below](#arm-exact-q4_k-prompt-chunks-eight-tokens-per-weight-load). Writing: `-p Hi -n 64`; prompt: 501 tokens, `-n 1`; best of 2. llama.cpp b12855: `llama-bench -p 512 -n 64 -r 2`, the faster of flash attention off and on. tok/s, this engine / llama.cpp:

| model | instance | threads | prompt | decode, empty |
|---|---|---:|---:|---:|
| Qwen3-14B Q8_0 | r8g.4xlarge | 8 | 51.5 / 35.6 (1.45×) | 11.2 / 10.8 (1.04×) |
| Qwen3-14B Q8_0 | r8g.4xlarge | 16 | 90.8 / 66.8 (1.36×) | 17.3 / 16.6 (1.04×) |
| Qwen3-14B Q4_K_M | r8g.4xlarge | 8 | 31.3 / 27.0 (1.16×) | 15.0 / 11.5 (1.30×) |
| Qwen3-14B Q4_K_M | r8g.4xlarge | 16 | 55.8 / 48.3 (1.16×) | 23.9 / 20.2 (1.18×) |
| Qwen3-32B Q4_K_M | r8g.4xlarge | 8 | 13.1 / 11.1 (1.18×) | 6.4 / 5.3 (1.21×) |
| Qwen3-32B Q4_K_M | r8g.4xlarge | 16 | 23.4 / 20.1 (1.17×) | 10.7 / 9.4 (1.14×) |
| Qwen3-32B Q4_K_M | c8g.12xlarge | 16 | 28.4 / 24.5 (1.16×) | 11.1 / 10.4 (1.06×) |
| Qwen3-32B Q4_K_M | c8g.12xlarge | 24 | 38.2 / 33.0 (1.16×) | 14.4 / 13.2 (1.09×) |
| Qwen3-32B Q4_K_M | c8g.12xlarge | 32 | 49.2 / 42.4 (1.16×) | 17.1 / 15.9 (1.08×) |
| Qwen3-32B Q4_K_M | c8g.12xlarge | 48 | 63.8 / 57.0 (1.12×) | 16.5 / 17.3 (0.95×) |
| Qwen3-32B Q8_0 | c8g.12xlarge | 16 | 47.2 / 32.2 (1.47×) | 7.5 / 7.3 (1.02×) |
| Qwen3-32B Q8_0 | c8g.12xlarge | 24 | 62.6 / 45.1 (1.39×) | 10.1 / 9.6 (1.05×) |
| Qwen3-32B Q8_0 | c8g.12xlarge | 32 | 78.3 / 57.9 (1.35×) | 11.6 / 11.2 (1.04×) |
| Qwen3-32B Q8_0 | c8g.12xlarge | 48 | 97.2 / 80.1 (1.21×) | 11.2 / 11.3 (0.99×) |

- Qwen3-32B writes at 10.7 tok/s with Q4_K_M on 16 vCPU, and at 17.1 (Q4_K_M) or 11.6 (Q8_0) with 32 threads on 48 vCPU, against 7.78 for Q8_0 on 16 vCPU above. Before the exact Q4_K prompt kernel, the Q4_K_M prompt columns were 0.80 to 0.83× llama.cpp.
- The Qwen3-14B Q8_0 point at 8 threads, 0.90× in the run above, is 1.04× here (same instance type, another instance and day).
- Writing stops gaining past 32 threads, then the default thread count's cap (now every CPU, 48 there), while llama.cpp keeps gaining to 47. Qwen3-32B Q4_K_M on the c8g.12xlarge, 3 interleaved rounds, median, this engine / llama.cpp (`-n 128`, flash attention on): 32 threads 16.7 / 15.5, 40: 16.8 / 16.6, 44: 16.4 / 16.9, 46: 16.9 / 17.0, 47: 16.7 / 17.1, 48: 16.2 / 17.1. Best against best, 0.99×. At this size writing is bound by memory bandwidth, and the engine reads more bytes per token than the file holds: the file's Q6_K tensors (`ffn_down` and `attn_v` in 32 of the 64 layers, and the output matrix) become Q8_0 rows at load ([MODELS.md](MODELS.md#tensor-types)), and the interleaved Q4_K copy keeps each sub-block's scale and min as a byte. By the tensor shapes that is about 21.0 GB a token against 19.3 GB for llama.cpp (+9%).

### Sapphire Rapids prompts, 7B to 14B, on main with AMX

The c7i prompt figures above and in the Mistral section below predate AMX for every prompt matrix ([below](#x86-amx-for-every-prompt-matrix-q4_k-included)). Measured again on main 77d39a0, one c7i.4xlarge per file group, the engine and llama.cpp b12855 `llama-bench -p 512,2048 -n 0` interleaved round by round on the same instance, median of 3, llama.cpp the faster of `-fa 0` and `-fa 1`. Prompts of 501 and 2,001 tokens against llama.cpp's 512 and 2,048. Prompt tok/s, `--fast-prompt` (the images' mode) / `--exact` / llama.cpp, and the engine's range against llama.cpp:

| file | threads | 512 tokens | 2,048 tokens |
|---|---:|---:|---:|
| Mistral-7B-Instruct-v0.3 Q8_0 | 8 | 187 / 188 / 123 (1.52x) | 166 / 167 / 109 (1.52 to 1.53x) |
| Mistral-7B-Instruct-v0.3 Q8_0 | 16 | 182 / 181 / 137 (1.32 to 1.33x) | 162 / 162 / 120 (1.35x) |
| Mistral-7B-Instruct-v0.3 Q4_K_M | 8 | 193 / 149 / 122 (1.22 to 1.58x) | 173 / 136 / 108 (1.26 to 1.60x) |
| Mistral-7B-Instruct-v0.3 Q4_K_M | 16 | 193 / 157 / 142 (1.10 to 1.36x) | 173 / 142 / 126 (1.13 to 1.38x) |
| Qwen3-8B Q8_0 | 8 | 203 / 202 / 125 (1.62 to 1.63x) | 175 / 177 / 109 (1.61 to 1.62x) |
| Qwen3-8B Q8_0 | 16 | 196 / 192 / 139 (1.38 to 1.41x) | 171 / 171 / 122 (1.40x) |
| Qwen3-8B Q4_K_M | 8 | 208 / 159 / 123 (1.30 to 1.70x) | 181 / 143 / 115 (1.24 to 1.57x) |
| Qwen3-8B Q4_K_M | 16 | 204 / 164 / 150 (1.09 to 1.36x) | 177 / 147 / 129 (1.14 to 1.36x) |
| granite-3.1-8b-instruct Q8_0 | 8 | 170 / 173 / 116 (1.47 to 1.49x) | 152 / 153 / 100 (1.52 to 1.53x) |
| granite-3.1-8b-instruct Q8_0 | 16 | 168 / 166 / 119 (1.40 to 1.42x) | 152 / 149 / 111 (1.34 to 1.36x) |
| Qwen3-14B Q8_0 | 8 | 106 / 106 / 66 (1.60 to 1.61x) | 94 / 95 / 59 (1.59 to 1.61x) |
| Qwen3-14B Q8_0 | 16 | 105 / 105 / 73 (1.44x) | 93 / 94 / 66 (1.41 to 1.42x) |
| Qwen3-14B Q4_K_M | 8 | 109 / 81 / 65 (1.24 to 1.67x) | 97 / 75 / 59 (1.27 to 1.64x) |
| Qwen3-14B Q4_K_M | 16 | 109 / 89 / 77 (1.15 to 1.42x) | 97 / 81 / 70 (1.16 to 1.39x) |

Every one of these prompt points is now ahead of llama.cpp, in both modes; the 0.84 to 0.99x c7i prompt ratios for Mistral-7B Q8_0 and Qwen3-8B / 14B in the older tables are superseded. Files: Qwen's own `Qwen3-8B-*.gguf` and `Qwen3-14B-*.gguf`, bartowski's Mistral (61fd416) and Granite (7a0f633) files. Raw output: `gapsweep/gs-20261205-1058` in the benchmark bucket.

## x86, Mistral v0.3

bartowski's Mistral-7B-Instruct-v0.3 Q8_0 and Q4_K_M files on the x86 engine (default build, fork main 1b70913 with the SentencePiece change): c7i.4xlarge (Xeon Platinum 8488C, Sapphire Rapids, 8 cores, 16 vCPU) and c7a.4xlarge (EPYC 9R14, Zen 4, 16 cores). Mean of 2 runs; prompts of 596 and 2,324 tokens against llama.cpp's 512 and 2,048; llama.cpp b12855 `llama-bench` (`-DGGML_NATIVE=ON`: AMX on the c7i), the faster of flash attention off and on. tok/s, TIE / llama.cpp:

| machine | file | threads | prompt 512 | prompt 2048 | decode, empty | decode, 2048 in cache |
|---|---|---:|---:|---:|---:|---:|
| c7a | Q8_0 | 8 | 61.3 / 65.5 | 57.2 / 61.6 | 9.8 / 9.8 | 8.9 / 8.8 |
| c7a | Q8_0 | 16 | 118 / 127 | 110 / 116 | 9.9 / 9.9 | 8.7 / 9.2 |
| c7a | Q4_K_M | 8 | 48.5 / 85.5 | 45.8 / 78.5 | 13.5 / 16.8 | 11.9 / 14.2 |
| c7a | Q4_K_M | 16 | 94.6 / 162 | 89.3 / 145 | 13.6 / 16.9 | 11.5 / 15.2 |
| c7i | Q8_0 | 8 | 57.4 / 146 | 53.6 / 129 | 12.4 / 11.4 | 10.8 / 10.0 |
| c7i | Q8_0 | 16 | 65.6 / 160 | 61.3 / 143 | 12.2 / 12.0 | 9.9 / 10.5 |
| c7i | Q8_0, `--fast-prompt` | 8 | 164 / 146 | 138 / 129 | 12.4 / 11.4 | 10.8 / 10.0 |
| c7i | Q8_0, `--fast-prompt` | 16 | 152 / 160 | 131 / 143 | 12.2 / 12.0 | 10.2 / 10.5 |
| c7i | Q4_K_M | 8 | 40.7 / 135 | 38.8 / 120 | 14.9 / 13.1 | 12.7 / 11.2 |
| c7i | Q4_K_M | 16 | 43.2 / 150 | 41.5 / 134 | 16.3 / 15.7 | 13.9 / 13.0 |
| c7i | Q4_K_M, `--fast-prompt` | 8 | 49.7 / 135 | 46.7 / 120 | 14.9 / 13.1 | 12.6 / 11.2 |
| c7i | Q4_K_M, `--fast-prompt` | 16 | 50.5 / 150 | 48.0 / 134 | 16.2 / 15.7 | 13.6 / 13.0 |

Writing a 7B model is limited by memory bandwidth: the Q8_0 file writes about 10 tok/s on the c7a and 12 on the c7i, the Q4_K_M file 13.5 and 16. On the c7a the Q4_K_M file writes at 0.76 to 0.84 of llama.cpp's speed. Prompts on the c7i are 0.29 to 0.43 of llama.cpp's AMX speed with the exact kernels; `--fast-prompt` brings the Q8_0 file to 0.92 to 1.13, and does little for the Q4_K_M file (no Q4_K kernel). These Q4_K_M runs predate the [Q4_K prompt chunks on AVX-512 VNNI](#x86-q4_k-prompt-chunks-on-avx-512-vnni). The Q4_K_M file now writes at 15.7 tok/s on the c7a and 19.2 on the c7i ([Q4_K rows per layer](#x86-q4_k_m-files-q4_k-rows-per-layer)). The checks: [MODELS.md](MODELS.md#mistral-v03-on-the-x86-64-engine).

## Graviton, Qwen3 with Q4 weights

c6g / c7g / c8g / c9g `.16xlarge` (64 vCPU), real weights. Decode tok/s, median of 3 interleaved rounds, 64 generated tokens, `scripts/bench_q4.sh`.

- This engine: fast mode, the kernels the table selected at the time, which differs from the shipped table on Graviton5 only (below, and [USAGE.md](USAGE.md#kernel-selection)). Q4_0 files are exported with `--quant q4_0`, Q4_K files with `--quant q4_k` and the importance matrices in `scripts/imatrix/` for 0.6B and 1.7B. The embedding / LM head is Q8_0 in all of them.
- llama.cpp: tag b12855 (commit 9a278b0), gcc 11.5.0 of Amazon Linux 2023, two builds of that commit:
  - plain: `cmake -B build-off -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DGGML_CPU_KLEIDIAI=OFF` (OFF is the default of that commit);
  - KleidiAI: the same with `-DGGML_CPU_KLEIDIAI=ON`. It reports the DOTPROD kernels on Graviton2, SVE on Graviton3 and I8MM on Graviton4 and Graviton5, for Q4_0 and Q8_0 tensors; SME is not available on these chips.
  - Run as `llama-bench -m <gguf> -ngl 0 -p 0 -n 64 -r 1 -t N` on the unsloth `Qwen3-<size>-{Q4_0,Q4_K_M,Q8_0}.gguf` files. The KleidiAI build ran the Q4_0 file only.
- Prompt of this engine: the default of `bench_q4.sh` ("Explain the difference between L1, L2, and L3 CPU caches and why cache locality matters."), which is not the prompt of the Q8_0 tables above.

What the comparison does not equalise:

- Formats. llama.cpp's Q4_K_M stores some tensors at higher precision than 4 bits, and the unsloth Q4_0 file holds a q6_K embedding and some q4_1 tensors, so neither file is the same format as this engine's Q4_K or Q4_0. The quality of llama.cpp's files ([VERIFICATION.md](VERIFICATION.md#quality-against-llamacpp)) and of this engine's own Q4 exports ([MODELS.md](MODELS.md#quality)) was measured with different texts and methods, so this is not a comparison at a measured equal quality.
- Memory placement on Graviton5. The instance has two NUMA nodes, and this engine interleaves its weight copy across them. In the main sweep llama.cpp ran without `numactl --interleave=all`; a second Graviton5 sweep runs it with it ([below](#graviton5-with-llamacpp-interleaved)), and the summary table uses that one for Graviton5.
- Graviton2 on Qwen3-4B is partial: the sweep reached its time limit, and its figures are medians of 2 or 3 rounds.

Qwen3-1.7B, Graviton2:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.5 | 11.9 | 10.0 | 9.1 | 11.3 | 7.5 | 10.2 |
| 4 | 36.7 | 43.9 | 36.9 | 32.6 | 38.5 | 27.4 | 34.0 |
| 8 | 60.1 | 77.2 | 66.5 | 58.3 | 64.1 | 49.7 | 55.1 |
| 16 | 80.6 | 113.9 | 105.0 | 92.0 | 89.9 | 81.8 | 74.5 |
| 32 | 80.5 | 116.2 | 113.2 | 112.4 | 96.1 | 103.9 | 75.1 |
| 64 | 80.0 | 112.9 | 113.4 | 101.8 | 88.8 | 99.5 | 70.7 |

Qwen3-1.7B, Graviton3:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15.1 | 19.0 | 16.8 | 14.4 | 20.0 | 10.4 | 14.4 |
| 4 | 48.6 | 64.1 | 57.6 | 49.3 | 61.8 | 36.5 | 47.4 |
| 8 | 80.0 | 102.0 | 99.0 | 83.4 | 96.7 | 64.5 | 75.2 |
| 16 | 96.6 | 142.4 | 138.9 | 121.5 | 119.7 | 103.3 | 91.6 |
| 32 | 111.5 | 155.2 | 151.3 | 141.9 | 128.3 | 123.4 | 102.6 |
| 64 | 119.6 | 164.9 | 158.8 | 142.4 | 125.9 | 126.4 | 105.1 |

Qwen3-1.7B, Graviton4:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.1 | 20.9 | 19.3 | 15.6 | 19.1 | 13.2 | 16.0 |
| 4 | 51.2 | 70.0 | 66.6 | 53.9 | 59.0 | 47.0 | 48.7 |
| 8 | 84.5 | 118.7 | 110.7 | 94.3 | 94.2 | 82.8 | 82.5 |
| 16 | 125.5 | 174.8 | 166.9 | 148.4 | 137.4 | 134.3 | 117.4 |
| 32 | 162.0 | 218.1 | 218.0 | 191.7 | 169.6 | 176.7 | 147.3 |
| 64 | 155.9 | 202.8 | 206.4 | 172.7 | 155.1 | 176.6 | 139.2 |

Qwen3-1.7B, Graviton5 (llama.cpp without interleaving):

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.9 | 26.5 | 22.6 | 19.2 | 25.4 | 16.4 | 19.1 |
| 4 | 56.1 | 82.0 | 72.3 | 66.8 | 72.5 | 55.7 | 50.5 |
| 8 | 90.6 | 129.0 | 96.7 | 107.8 | 108.4 | 95.6 | 81.8 |
| 16 | 135.6 | 193.9 | 158.2 | 136.7 | 115.8 | 127.1 | 84.9 |
| 32 | 129.3 | 186.2 | 182.0 | 131.8 | 116.0 | 124.7 | 83.5 |
| 64 | 124.9 | 163.5 | 164.7 | 117.9 | 108.4 | 115.6 | 80.8 |

Qwen3-0.6B, Graviton2:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.6 | 32.4 | 27.5 | 22.6 | 30.3 | 19.5 | 27.5 |
| 4 | 95.2 | 109.7 | 94.4 | 75.6 | 91.5 | 66.3 | 85.6 |
| 8 | 149.1 | 179.2 | 159.1 | 127.8 | 139.3 | 112.7 | 130.4 |
| 16 | 193.8 | 243.7 | 225.6 | 186.2 | 180.0 | 169.7 | 171.7 |
| 32 | 199.5 | 260.3 | 249.9 | 221.7 | 185.5 | 203.1 | 174.3 |
| 64 | 190.2 | 205.4 | 207.1 | 165.5 | 148.9 | 174.1 | 140.5 |

Qwen3-0.6B, Graviton3:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 41.6 | 50.4 | 45.1 | 34.5 | 50.3 | 26.8 | 39.8 |
| 4 | 123.3 | 151.3 | 139.0 | 111.4 | 138.7 | 88.4 | 121.5 |
| 8 | 201.1 | 239.3 | 223.5 | 183.2 | 204.3 | 149.7 | 184.7 |
| 16 | 244.4 | 310.5 | 295.5 | 254.7 | 251.7 | 222.8 | 219.8 |
| 32 | 259.9 | 327.3 | 325.6 | 268.1 | 248.2 | 257.9 | 222.9 |
| 64 | 243.3 | 258.1 | 257.9 | 215.2 | 207.6 | 210.7 | 187.2 |

Qwen3-0.6B, Graviton4:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.6 | 53.9 | 50.6 | 38.8 | 49.5 | 34.6 | 42.5 |
| 4 | 132.4 | 165.9 | 155.6 | 127.3 | 137.7 | 114.1 | 123.4 |
| 8 | 212.1 | 255.6 | 244.2 | 210.7 | 209.1 | 191.7 | 194.2 |
| 16 | 297.9 | 355.0 | 341.6 | 305.5 | 281.9 | 286.2 | 265.4 |
| 32 | 342.9 | 391.3 | 391.7 | 322.6 | 299.8 | 303.9 | 273.3 |
| 64 | 289.0 | 293.3 | 297.7 | 220.0 | 206.3 | 249.9 | 208.3 |

Qwen3-0.6B, Graviton5 (llama.cpp without interleaving):

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50.6 | 67.0 | 59.2 | 48.8 | 63.6 | 43.3 | 49.2 |
| 4 | 150.9 | 197.0 | 178.9 | 143.4 | 153.5 | 125.3 | 126.5 |
| 8 | 240.3 | 295.9 | 255.0 | 230.5 | 224.1 | 199.1 | 180.6 |
| 16 | 316.8 | 392.3 | 369.3 | 273.6 | 217.9 | 261.3 | 178.7 |
| 32 | 311.6 | 355.7 | 366.4 | 252.6 | 229.6 | 232.0 | 175.9 |
| 64 | 237.7 | 248.9 | 246.6 | 186.2 | 170.7 | 196.0 | 154.2 |

Qwen3-4B, Graviton2 (partial: medians of 2 or 3 rounds):

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.5 | 5.3 | 4.3 | 4.2 | 4.9 | 3.5 | 4.3 |
| 4 | 15.8 | 19.6 | 16.2 | 15.6 | 17.4 | 13.0 | 15.1 |
| 8 | 26.0 | 35.2 | 29.8 | 28.5 | 30.3 | 24.1 | 24.6 |
| 16 | 35.7 | 54.5 | 50.3 | 46.2 | 44.3 | 41.2 | 33.9 |
| 32 | 35.8 | 56.3 | 54.0 | 55.4 | 48.5 | 51.1 | 34.9 |
| 64 | 35.9 | 56.5 | 56.1 | 52.8 | 46.5 | 49.8 | 33.4 |

Qwen3-4B, Graviton3:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.5 | 8.2 | 7.2 | 7.4 | 9.0 | 4.9 | 6.3 |
| 4 | 20.7 | 28.8 | 25.5 | 25.8 | 28.9 | 17.9 | 21.2 |
| 8 | 31.6 | 47.8 | 44.1 | 43.0 | 47.2 | 32.2 | 34.1 |
| 16 | 42.7 | 67.7 | 66.4 | 62.1 | 59.5 | 52.4 | 41.9 |
| 32 | 50.1 | 75.9 | 74.0 | 72.0 | 65.7 | 62.1 | 48.4 |
| 64 | 54.7 | 84.0 | 82.7 | 77.2 | 69.9 | 67.4 | 51.9 |

Qwen3-4B, Graviton4:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.9 | 9.1 | 8.2 | 7.4 | 8.3 | 6.3 | 6.7 |
| 4 | 22.0 | 32.0 | 29.2 | 26.4 | 28.0 | 22.6 | 21.6 |
| 8 | 36.1 | 53.9 | 51.0 | 47.1 | 45.9 | 40.2 | 37.2 |
| 16 | 56.4 | 86.6 | 81.8 | 75.8 | 69.6 | 66.5 | 54.9 |
| 32 | 85.3 | 117.7 | 113.0 | 102.3 | 90.2 | 90.2 | 78.6 |
| 64 | 76.2 | 112.5 | 111.5 | 104.8 | 91.1 | 101.3 | 71.1 |

Qwen3-4B, Graviton5 (llama.cpp without interleaving):

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.7 | 10.8 | 9.2 | 9.1 | 10.9 | 7.5 | 7.3 |
| 4 | 24.6 | 35.0 | 32.8 | 30.2 | 30.2 | 24.1 | 20.6 |
| 8 | 40.3 | 57.6 | 42.7 | 47.5 | 45.9 | 40.0 | 30.7 |
| 16 | 58.9 | 91.5 | 71.2 | 51.5 | 47.0 | 47.3 | 29.5 |
| 32 | 56.3 | 86.8 | 89.9 | 52.7 | 47.5 | 47.9 | 29.8 |
| 64 | 57.1 | 86.1 | 86.0 | 54.6 | 50.3 | 51.0 | 33.1 |

### Prompts in chunks with Q4_K matrices (q4kb)

Unsloth's `Qwen3-1.7B-Q4_K_M.gguf` (revision d7f544e), prompt tok/s against llama.cpp b12855 `llama-bench -p N -n 0` (the faster of flash attention off and on), `scripts/load/ctxbench.sh`, median of 3. Before: release 0.5.4 and main up to 6886a5c, where a Q4_K_M file's prompt went one token at a time (its `attn_v` has its own weight type). After: prompt chunks with q4kb (`smmla`, one activation scale per 256 values). "one-vector" is the same build with `--no-q4k-batch`: chunks, the bytes of one token at a time.

| machine | threads | prompt | before | one-vector | q4kb | llama.cpp | q4kb / llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| c8g.4xlarge (Graviton4) | 8 | 512 | 114.6 | 181.2 | 314.8 | 186.3 | 1.69 |
| c8g.4xlarge (Graviton4) | 8 | 2,048 | 92.5 | 145.2 | 218.9 | 118.8 | 1.84 |
| c8g.4xlarge (Graviton4) | 16 | 512 | 168.8 | 325.8 | 547.3 | 335.5 | 1.63 |
| c8g.4xlarge (Graviton4) | 16 | 2,048 | 142.3 | 262.4 | 390.5 | 215.4 | 1.81 |
| c7g.4xlarge (Graviton3) | 8 | 512 | 104.8 | 150.2 | 256.2 | 168.3 | 1.52 |
| c7g.4xlarge (Graviton3) | 8 | 2,048 | 84.2 | 123.4 | 188.5 | 103.1 | 1.83 |
| c7g.4xlarge (Graviton3) | 16 | 512 | 142.5 | 278.8 | 461.3 | 308.9 | 1.49 |
| c7g.4xlarge (Graviton3) | 16 | 2,048 | 120.1 | 224.9 | 329.9 | 191.0 | 1.73 |

Writing is unchanged (1.26 to 1.61x llama.cpp on these files). Last-token logits after real prompts of 1,500 to 9,000 characters, q4kb against `--no-q4k-batch`: same top token in every case; KL 0.0008 to 0.003 on Mistral-7B Q4_K_M. Graviton2 has no i8mm and keeps the one-vector kernel.

bartowski's `Mistral-7B-Instruct-v0.3-Q4_K_M.gguf` (revision 61fd416), the same comparison. "one-vector": `--no-q4k-batch` (chunks, the bytes of one token at a time).

| machine | threads | prompt | one-vector | q4kb | llama.cpp | q4kb / llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| c8g.4xlarge (Graviton4) | 8 | 512 | 39.1 | 72.1 | 48.6 | 1.48 |
| c8g.4xlarge (Graviton4) | 8 | 2,048 | 34.5 | 57.5 | 36.3 | 1.58 |
| c8g.4xlarge (Graviton4) | 16 | 512 | 71.3 | 127.2 | 87.0 | 1.46 |
| c8g.4xlarge (Graviton4) | 16 | 2,048 | 63.0 | 103.1 | 65.4 | 1.58 |
| c7g.4xlarge (Graviton3) | 8 | 512 | 31.9 | 58.0 | 45.3 | 1.28 |
| c7g.4xlarge (Graviton3) | 8 | 2,048 | 28.8 | 48.5 | 32.3 | 1.50 |
| c7g.4xlarge (Graviton3) | 16 | 512 | 60.1 | 107.0 | 82.4 | 1.30 |
| c7g.4xlarge (Graviton3) | 16 | 2,048 | 53.4 | 87.3 | 60.0 | 1.46 |

Writing on this file stays at 1.19 to 1.48x llama.cpp. On unsloth's `Qwen3-1.7B-Q4_K_S.gguf` (revision d7f544e, its `attn_v` and `ffn_down` partly Q5_K, which the loader makes Q8_0), four raw prompts of 300 to 2,600 words, last-token logits, q4kb against one token at a time: KL 1.4e-3 to 2.1e-3, largest difference 1.7 to 2.4% of the largest logit, the same top token on three of the four (Apple M5, linux/arm64 container). `--no-q4k-batch` gives the bytes of one at a time. The engine's q4kb logits agree with `aarch64/tests/q4kb_ref.py`, the same rounding in numpy, to within 0.5% of the largest logit on the generated test files; on one of them (synth-g6-q4ks) the 256-value activation scale alone moves the logits 0.18 of the largest from one at a time, which is why the test checks against q4kb_ref.py and not against one at a time.

### Graviton5 with llama.cpp interleaved

One c9g.16xlarge, the same source, llama.cpp builds and files as the main sweep, with every llama.cpp run started under `numactl --interleave=all`. Threads 8, 16, 32 and 64, 3 rounds. These are the Graviton5 figures to compare with; the Graviton5 tables above show llama.cpp without interleaving.

Qwen3-1.7B, Graviton5, llama.cpp interleaved:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 94.7 | 130.2 | 97.4 | 111.4 | 116.4 | 99.7 | 94.2 |
| 16 | 136.8 | 195.5 | 161.3 | 166.3 | 154.3 | 152.6 | 128.4 |
| 32 | 129.3 | 183.5 | 187.2 | 175.7 | 151.9 | 169.9 | 120.0 |
| 64 | 123.3 | 160.5 | 161.0 | 143.7 | 128.9 | 146.3 | 108.4 |

Qwen3-0.6B, Graviton5, llama.cpp interleaved:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 240.4 | 300.2 | 255.5 | 247.8 | 253.5 | 219.1 | 231.8 |
| 16 | 328.7 | 398.2 | 372.2 | 338.4 | 317.9 | 312.3 | 289.1 |
| 32 | 314.9 | 361.9 | 357.5 | 299.0 | 265.7 | 289.4 | 249.9 |
| 64 | 239.8 | 247.4 | 250.4 | 186.9 | 179.5 | 212.5 | 174.4 |

Qwen3-4B, Graviton5, llama.cpp interleaved:

| Threads | Q8_0 | Q4_0 | Q4_K | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | llama.cpp Q4_K_M | llama.cpp Q8_0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 35.0 | 57.5 | 42.9 | 55.5 | 56.8 | 47.3 | 42.6 |
| 16 | 53.4 | 92.6 | 71.7 | 82.8 | 77.3 | 75.5 | 57.3 |
| 32 | 53.0 | 86.7 | 88.7 | 90.0 | 78.5 | 85.8 | 56.6 |
| 64 | 51.2 | 86.7 | 86.5 | 80.2 | 73.0 | 77.9 | 53.8 |

In both Graviton5 sweeps the engine's Q4 table selected `q4r1` from 5 threads up. The shipped table selects `q4il` up to 8 threads, from these runs: at 8 threads on Qwen3-1.7B, forced `q4il` gives 126.1 tok/s for Q4_K against 98.1 for `q4r1`. The 8-thread Graviton5 figures here are therefore those of the slower kernel.

Best thread count of each side, tok/s (threads). Graviton2 to Graviton4 from the main sweep, Graviton5 from the interleaved one (8 to 64 threads):

| Model | Chip | Q4_0 | llama.cpp Q4_0, better build | lead | Q4_K | llama.cpp Q4_K_M | lead | Q8_0 | llama.cpp Q8_0 | lead |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | Graviton2 | 116.2 (32) | 112.4 (32, plain) | +3% | 113.4 (64) | 103.9 (32) | +9% | 80.6 (16) | 75.1 (32) | +7% |
| Qwen3-1.7B | Graviton3 | 164.9 (64) | 142.4 (64, plain) | +16% | 158.8 (64) | 126.4 (64) | +26% | 119.6 (64) | 105.1 (64) | +14% |
| Qwen3-1.7B | Graviton4 | 218.1 (32) | 191.7 (32, plain) | +14% | 218.0 (32) | 176.7 (32) | +23% | 162.0 (32) | 147.3 (32) | +10% |
| Qwen3-1.7B | Graviton5, llama.cpp interleaved | 195.5 (16) | 175.7 (32, plain) | +11% | 187.2 (32) | 169.9 (32) | +10% | 136.8 (16) | 128.4 (16) | +7% |
| Qwen3-0.6B | Graviton2 | 260.3 (32) | 221.7 (32, plain) | +17% | 249.9 (32) | 203.1 (32) | +23% | 199.5 (32) | 174.3 (32) | +14% |
| Qwen3-0.6B | Graviton3 | 327.3 (32) | 268.1 (32, plain) | +22% | 325.6 (32) | 257.9 (32) | +26% | 259.9 (32) | 222.9 (32) | +17% |
| Qwen3-0.6B | Graviton4 | 391.3 (32) | 322.6 (32, plain) | +21% | 391.7 (32) | 303.9 (32) | +29% | 342.9 (32) | 273.3 (32) | +25% |
| Qwen3-0.6B | Graviton5, llama.cpp interleaved | 398.2 (16) | 338.4 (16, plain) | +18% | 372.2 (16) | 312.3 (16) | +19% | 328.7 (16) | 289.1 (16) | +14% |
| Qwen3-4B | Graviton2 | 56.5 (64) | 55.4 (32, plain) | +2% | 56.1 (64) | 51.1 (32) | +10% | 35.9 (64) | 34.9 (32) | +3% |
| Qwen3-4B | Graviton3 | 84.0 (64) | 77.2 (64, plain) | +9% | 82.7 (64) | 67.4 (64) | +23% | 54.7 (64) | 51.9 (64) | +6% |
| Qwen3-4B | Graviton4 | 117.7 (32) | 104.8 (64, plain) | +12% | 113.0 (32) | 101.3 (64) | +12% | 85.3 (32) | 78.6 (32) | +9% |
| Qwen3-4B | Graviton5, llama.cpp interleaved | 92.6 (16) | 90.0 (32, plain) | +3% | 88.7 (32) | 85.8 (32) | +3% | 53.4 (16) | 57.3 (16) | -7% |

Points where llama.cpp is ahead.

Graviton2 to Graviton4 (main sweep, 54 points per comparison: 3 models, 3 chips, 6 thread counts):

- Q4_K against Q4_K_M: none.
- Q4_0 against the better llama.cpp Q4_0 build: three, all on Graviton3 against the KleidiAI build. One thread with Qwen3-1.7B (19.0 against 20.0) and Qwen3-4B (8.2 against 9.0), 4 threads with Qwen3-4B (28.8 against 28.9).
- Q8_0: three, all on Qwen3-4B. Graviton3 at 4 threads (20.7 against 21.2) and 8 threads (31.6 against 34.1), Graviton4 at 8 threads (36.1 against 37.2).

Graviton5 with llama.cpp interleaved (12 points per comparison: 3 models, 4 thread counts):

- Q4_0: one. Qwen3-4B at 32 threads (86.7 against 90.0, the plain build).
- Q4_K against Q4_K_M: three. Qwen3-1.7B at 8 threads (97.4 against 99.7); Qwen3-4B at 8 threads (42.9 against 47.3) and 16 threads (71.7 against 75.5).
- Q8_0: all four thread counts of Qwen3-4B: 35.0 against 42.6 at 8 threads, 53.4 against 57.3 at 16, 53.0 against 56.6 at 32, 51.2 against 53.8 at 64. At its best thread count this engine's Qwen3-4B Q8_0 is 7% behind (53.4 against 57.3).
- Graviton5 at one thread was measured in the main sweep only: Q4_0 on Qwen3-4B is 10.8 against 10.9 for the KleidiAI build.

Other observations:

- KleidiAI makes llama.cpp's Q4_0 1.12 to 1.46 times as fast at one thread (four chips) and 0.84 to 0.99 times as fast at 16 threads and above on Graviton2 to Graviton4.
- At its best thread count this engine's Q4_K is 13% to 66% faster than its Q8_0 (Graviton5 from the interleaved sweep).

One thread, tok/s (main sweep; Graviton5 without interleaving):

| Model | Chip | Q4_0 | llama.cpp Q4_0 | llama.cpp Q4_0, KleidiAI | against the better build | Q4_K | llama.cpp Q4_K_M | lead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | Graviton2 | 11.9 | 9.1 | 11.3 | +5% | 10.0 | 7.5 | +33% |
| Qwen3-1.7B | Graviton3 | 19.0 | 14.4 | 20.0 | -5% | 16.8 | 10.4 | +62% |
| Qwen3-1.7B | Graviton4 | 20.9 | 15.6 | 19.1 | +9% | 19.3 | 13.2 | +46% |
| Qwen3-1.7B | Graviton5 | 26.5 | 19.2 | 25.4 | +4% | 22.6 | 16.4 | +38% |
| Qwen3-0.6B | Graviton2 | 32.4 | 22.6 | 30.3 | +7% | 27.5 | 19.5 | +41% |
| Qwen3-0.6B | Graviton3 | 50.4 | 34.5 | 50.3 | +0% | 45.1 | 26.8 | +69% |
| Qwen3-0.6B | Graviton4 | 53.9 | 38.8 | 49.5 | +9% | 50.6 | 34.6 | +46% |
| Qwen3-0.6B | Graviton5 | 67.0 | 48.8 | 63.6 | +5% | 59.2 | 43.3 | +37% |
| Qwen3-4B | Graviton2 | 5.3 | 4.2 | 4.9 | +7% | 4.3 | 3.5 | +24% |
| Qwen3-4B | Graviton3 | 8.2 | 7.4 | 9.0 | -8% | 7.2 | 4.9 | +46% |
| Qwen3-4B | Graviton4 | 9.1 | 7.4 | 8.3 | +10% | 8.2 | 6.3 | +31% |
| Qwen3-4B | Graviton5 | 10.8 | 9.1 | 10.9 | -1% | 9.2 | 7.5 | +24% |

Load and memory of this engine, an 8-token run at one thread: wall seconds on Graviton2 / 3 / 4 / 5, and peak RSS:

| Model | Format | File | Wall seconds | Peak RSS |
|---|---|---:|---:|---:|
| Qwen3-1.7B | Q8_0 | 1,838,448,832 B | 2.06 / 1.43 / 1.36 / 1.12 | 2127 MB |
| Qwen3-1.7B | Q4_0 | 1,133,805,760 B | 1.76 / 1.13 / 1.03 / 0.88 | 1455 MB |
| Qwen3-1.7B | Q4_K | 1,133,805,760 B | 2.14 / 1.27 / 1.12 / 0.96 | 1476 MB |
| Qwen3-0.6B | Q8_0 | 643,469,504 B | 0.76 / 0.58 / 0.52 / 0.42 | 828 MB |
| Qwen3-0.6B | Q4_0 | 423,268,544 B | 0.64 / 0.44 / 0.41 / 0.31 | 618 MB |
| Qwen3-0.6B | Q4_K | 423,268,544 B | 0.79 / 0.49 / 0.43 / 0.35 | 624 MB |
| Qwen3-4B | Q8_0 | 4,284,422,336 B | 5.15 / 3.46 / 3.07 / 2.64 | 4554 MB |
| Qwen3-4B | Q4_0 | 2,467,764,416 B | 4.13 / 2.65 / 2.37 / 2.02 | 2823 MB |
| Qwen3-4B | Q4_K | 2,467,764,416 B | 5.02 / 3.04 / 2.64 / 2.36 | 2877 MB |

The wall time covers process start, loading, the `q4il` weight copy and 8 generated tokens. Peak RSS is the largest value on the four chips.

## Apple M5, Qwen3-1.7B with Q4 weights

Real Qwen3-1.7B weights on an Apple M5 (Linux VM of Docker Desktop), 64 generated tokens, median of 3. llama.cpp runs GGUF files of the same model. Decode tok/s:

| | 1 thread | 4 | 8 | 12 | peak RSS |
|---|---:|---:|---:|---:|---:|
| this engine, Q8_0 | 39.6 | 107.2 | 119.6 | 132.5 | 2508.6 MB |
| this engine, Q4_0 | 45.2 | 129.1 | 172.2 | 189.3 | 1836.6 MB |
| this engine, Q4_K | 41.4 | 115.1 | 167.5 | 177.0 | 1857.6 MB |
| llama.cpp Q8_0 | 34.4 | 83.9 | 107.5 | 118.8 | - |
| llama.cpp Q4_0 | 33.0 | 101.8 | 141.8 | 157.3 | - |
| llama.cpp Q4_K_M | 29.1 | 86.8 | 126.0 | 144.2 | - |

The text is identical across Q4 kernels and thread counts. Q4_0 runs at 1.14x the Q8_0 speed at one thread and 1.43x at 12. One machine.

Per Q4 kernel, with the first version of the `q4il` inner loop:

| | 1 thread | 4 | 8 | 12 |
|---|---:|---:|---:|---:|
| Q8_0 | 37.8 | 105.3 | 120.6 | 131.3 |
| Q4_0, `q4il` | 40.2 | 117.3 | 166.8 | 170.2 |
| Q4_0, `q4r1` | 37.4 | 104.3 | 159.8 | 164.6 |
| Q4_K, `q4il` | 36.9 | 102.2 | 158.6 | 164.4 |
| Q4_K, `q4r1` | 28.8 | 86.3 | 138.9 | 156.3 |

Both exports are 1,133,805,760 bytes. `scripts/bench_q4.sh` (`make bench-q4-a64`) is the sweep: formats, Q4 kernels, thread counts, optional llama.cpp GGUF runs, load cost, kernel micro-benchmark.

## Other machines, Qwen3

This engine / llama.cpp:

| Machine | Model | 1 thread | 4 | 8 | 12 | 16 |
|---|---|---:|---:|---:|---:|---:|
| Apple M5 (Linux VM) | Qwen3-0.6B | 95.2 / 80.8 | 260.9 / 190.6 | 321.2 / 248.3 | 320.4 / 254.4 | |
| Apple M5 (Linux VM) | Qwen3-1.7B | 34.5 / 29.4 | 99.2 / 73.8 | 118.1 / 111.1 | 127.7 / 110.6 | |
| Apple M5 (Linux VM) | Qwen3-4B | 12.4 / 11.1 | 31.5 / 26.6 | 39.3 / 38.8 | 43.6 / 39.4 | |
| x86 c7a.4xlarge, EPYC 9R14 (x86 engine) | Qwen3-0.6B | 40.6 / 32.1 | 111.4 / 86.4 | 113.0 / 104.0 | | 103.4 / 104.3 |
| x86 c7a.4xlarge | Qwen3-1.7B | 14.2 / 11.4 | 37.8 / 34.7 | 39.4 / 39.7 | | 38.9 / 40.4 |
| x86 c7a.4xlarge | Qwen3-4B | 5.6 / 4.7 | 16.2 / 15.3 | 17.6 / 17.5 | | 17.6 / 17.7 |

Resident memory during these runs is in [MODELS.md](MODELS.md#memory).

### Neoverse N1 (Graviton2, Azure Ampere Altra), reading the prompt

Neoverse N1 has `sdot` but no `smmla`, so prompts used to go through `il16sdot`, which sums each 16-byte block across lanes. `il4sdot` keeps the four rows of a group in the four lanes (`sdot` by element on a 4-byte interleave, no reduction per block) and takes the whole prompt chunk at once. It is now the default on N1 at up to 16 threads. Output bytes are the same as `il16sdot` (logits of every position, 1 to 16 threads). Writing speed is unchanged. Other CPUs keep their kernels.

Prompt reading, tok/s, prompt of about 550 tokens (Mistral 596), 8-bit files, llama.cpp b12855 `llama-bench -p 512`, the faster of flash attention off and on:

| Machine | Model | Threads | Before (`il16sdot`) | Now (`il4sdot`) | llama.cpp | Now vs llama.cpp |
|---|---|---:|---:|---:|---:|---:|
| m6g.xlarge (Graviton2, 4 vCPU) | Mistral-7B | 4 | 14.5 | 20.3 | 20.6 | 0.99x |
| m6g.xlarge | Qwen3-1.7B | 4 | 73.3 | 92.0 | 95.5 | 0.96x |
| c6g.4xlarge (Graviton2, 16 vCPU) | Mistral-7B | 8 | 28.9 | 40.4 | 41.0 | 0.99x |
| c6g.4xlarge | Mistral-7B | 16 | 56.8 | 79.8 | 81.3 | 0.98x |
| c6g.4xlarge | Qwen3-1.7B | 8 | 144.2 | 180.8 | 189.0 | 0.96x |
| c6g.4xlarge | Qwen3-1.7B | 16 | 277.0 | 346.4 | 372.8 | 0.93x |
| c6g.4xlarge | Qwen3-0.6B | 16 | 695.3 | 801.2 | 935.7 | 0.86x |

Averages of 3 runs. The llama.cpp column on c6g.4xlarge comes from an earlier run of the same files on the same instance type. Azure's Standard_D4ps_v5 uses the same N1 cores; it has not been re-measured since this change.

### x86, decode with context in the cache

c7a.4xlarge (EPYC 9R14, 16 vCPU), Qwen3-0.6B Q8_0, the x86 engine before and after paired attention (attention reads each cached K and V row once for two query heads; output byte-identical, checked at every point), llama.cpp b12855 on the GGUF file, `llama-bench -p 0 -n 64 -d N`, the faster of flash attention off and on. 64 tokens generated after about N tokens of raw prompt; median of 3, tok/s.

| threads | context | before | after | llama.cpp |
|---:|---:|---:|---:|---:|
| 8 | 0 | 87 | 86 | 105 |
| 8 | 512 (ours: 551) | 91 | 91 | 85 |
| 8 | 2048 (ours: 2,151) | 58 | 63 | 63 |
| 8 | 3072 (ours: 3,226) | 47 | 52 | 53 |
| 16 | 0 | 102 | 98 | 105 |
| 16 | 512 | 80 | 84 | 89 |
| 16 | 2048 | 50 | 60 | 68 |
| 16 | 3072 | 40 | 45 | 59 |

Paired attention gains 9 to 20% from 2,000 tokens of context; the 0-context points differ by run-to-run noise. llama.cpp stays ahead on x86 at 16 threads with long contexts.

### x86, attention in chunks of 512 positions

Each head's positions are split into chunks of 512 that run as separate work items and are merged in a fixed order ([aarch64/DESIGN.md](../aarch64/DESIGN.md)); up to 512 positions nothing changes. c7i.4xlarge (Xeon Platinum 8488C, 16 vCPU) and c7a.4xlarge (EPYC 9R14, 16 cores), Qwen3-0.6B Q8_0, 64 tokens generated after about N tokens of raw prompt, threads not pinned, median of 5, tok/s. The logits of a 1,440-token prompt were byte-identical at 1, 4 and 16 threads, batched or one token at a time, and on both machines.

| machine | threads | context | before | after | llama.cpp |
|---|---:|---:|---:|---:|---:|
| c7i | 16 | 2048 | 30.2 | 43.5 | 71.5 |
| c7i | 16 | 3072 | 27.6 | 40.6 | 58.5 |
| c7i | 8 | 2048 | 50.7 | 57.6 | 63.8 |
| c7i | 8 | 3072 | 43.6 | 47.9 | 53.1 |
| c7a | 16 | 2048 | 50.7 | 53.1 | 66.1 |
| c7a | 16 | 3072 | 41.0 | 47.2 | 59.4 |

### ARM, attention in chunks of 512 positions

The ARM engine splits attention the same way, with the same merge order as x86. Apple M5 Max, Linux VM (Docker, 12 CPUs), fast build, Qwen3-0.6B Q8_0, 64 tokens generated after N tokens of prompt; before and after alternate in 12 pairs per point, median tok/s, with the 95% bootstrap interval of the after/before ratio. The other machine load was not controlled, so differences under about 5% are below what these runs can resolve.

| threads | context | before | after | after/before (95% interval) |
|---:|---:|---:|---:|---|
| 4 | 2000 | 77.9 | 83.2 | 1.06 (0.99 to 1.21) |
| 4 | 3000 | 58.8 | 61.7 | 1.08 (1.03 to 1.09) |
| 8 | 512 | 212.2 | 205.9 | 0.94 (0.90 to 0.97) |
| 8 | 2000 | 103.7 | 112.9 | 1.10 (1.05 to 1.16) |
| 8 | 3000 | 71.0 | 74.3 | 1.03 (0.94 to 1.11) |
| 12 | 2000 | 98.6 | 109.8 | 1.09 (1.03 to 1.18) |
| 12 | 3000 | 64.5 | 74.0 | 1.16 (1.05 to 1.29) |

Before and after generate the same tokens at every context. At 512 tokens the 4- and 12-thread points show no difference; the 8-thread drop there is not explained.

### ARM, prompts in chunks with every Q8 kernel

Each kernel now reads the prompt in chunks of 32 tokens, with the same output bytes as one token at a time ([USAGE.md](USAGE.md#prompts-in-chunks-batched-decode)). The same machine as above, Qwen3-0.6B Q8_0, prompt tok/s with chunks off (`--no-batch-prompt`) and on, 16 interleaved pairs per point, median, with the 95% bootstrap interval of the ratio. Other containers were running during the il16sdot points, so the ratios are the figures to use, not the absolute speeds.

| kernel | prompt | threads | off | on | on/off (95% interval) |
|---|---:|---:|---:|---:|---|
| exact build | 512 | 4 | 170.6 | 216.6 | 1.27 (1.26 to 1.29) |
| exact build | 512 | 8 | 262.6 | 403.8 | 1.54 (1.50 to 1.58) |
| exact build | 2000 | 4 | 106.9 | 145.0 | 1.38 (1.27 to 1.43) |
| exact build | 2000 | 8 | 126.0 | 214.8 | 1.61 (1.57 to 1.74) |
| il16sdot | 512 | 4 | 197.3 | 423.9 | 2.17 (2.01 to 2.40) |
| il16sdot | 512 | 8 | 174.7 | 527.0 | 3.08 (2.28 to 3.61) |
| il16sdot | 2000 | 4 | 108.0 | 208.1 | 1.92 (1.85 to 2.05) |
| il16sdot | 2000 | 8 | 170.0 | 427.0 | 2.65 (2.47 to 2.74) |

`r2pf512`, `r1legacy` and `r1none` were checked only on a loaded machine, where they went from 149 to 221, 88 to 197 and 118 to 277 tok/s.

On Graviton, quiet machines, the same comparison: c6g.4xlarge (Graviton2, no i8mm, default kernel `il16sdot`) and c7g.4xlarge (Graviton3), Qwen3-0.6B Q8_0, 5 interleaved rounds, median prompt tok/s, chunks off / on. Time to first response is about the prompt length divided by these figures ([TTFR](#time-to-first-response-ttfr)).

| machine | build or kernel | prompt | 4 threads | 8 threads | 16 threads |
|---|---|---:|---:|---:|---:|
| c6g | fast (`il16sdot`) | 512 | 98.9 / 191.4 | 161.5 / 373.4 | 192.8 / 642.8 |
| c6g | fast (`il16sdot`) | 2000 | 56.7 / 105.9 | 95.3 / 202.2 | 133.7 / 358.6 |
| c6g | exact | 512 | 55.3 / 67.3 | 101.5 / 133.3 | 154.6 / 260.5 |
| c6g | exact | 2000 | 38.4 / 53.0 | 69.6 / 105.0 | 113.0 / 201.4 |
| c7g | `il16sdot` (forced) | 512 | 136.0 / 281.8 | 221.7 / 502.6 | 235.8 / 879.7 |
| c7g | `il16sdot` (forced) | 2000 | 86.6 / 150.8 | 145.0 / 280.4 | 179.2 / 475.8 |
| c7g | exact | 512 | 87.5 / 116.5 | 148.1 / 212.6 | 213.7 / 391.7 |
| c7g | exact | 2000 | 64.0 / 86.2 | 109.5 / 159.5 | 162.3 / 283.6 |
| c7g | `il8mmla` (default) | 512 | 135.4 / 388.9 | 211.7 / 709.4 | 233.7 / 1014.7 |
| c7g | `il8mmla` (default) | 2000 | 86.1 / 172.9 | 140.9 / 339.3 | 178.7 / 508.7 |

On Graviton3 the default `il8mmla` already read prompts in chunks before this change; it stays ahead of `il16sdot` with chunks (10 to 40% on prompts, decode within about 3%), so the default kernel is unchanged. Decode speed is the same with chunks on or off on both machines.

### ARM, prompt chunks of 128 tokens

Prompts are now read up to 128 tokens at a time on ARM, as on the x86 Linux engine (was 32). Each weight matrix is streamed once per 128 prompt tokens instead of once per 32, and the attention of a chunk reads each block of the KV cache for more tokens at once. The output bytes are unchanged: logits after a 1,100-token prompt and 24 generated tokens are identical with chunks of 32, 64 and 128, exact and fast builds, all five models below, on all three machines. Writing speed is unchanged. With `--slots`, a slot reads its prompt 32 tokens at a time while another slot is busy, so the other slots' next tokens wait no longer than before.

Prompt tok/s, ARM fast build, prompts of repeated English prose, median of 3 interleaved rounds, chunks of 32 (before) / 128 (now), 16 vCPU instances:

| Machine | Model | Threads | 512-token prompt | 2,048-token prompt |
|---|---|---:|---:|---:|
| c6g.4xlarge (Graviton2) | Qwen3-0.6B | 8 | 435 / 468 | 225 / 273 |
| c6g.4xlarge | Qwen3-0.6B | 16 | 812 / 888 | 431 / 515 |
| c6g.4xlarge | Qwen3-1.7B | 16 | 348 / 371 | 255 / 286 |
| c6g.4xlarge | SmolLM2-1.7B | 16 | 295 / 308 | — |
| c7g.4xlarge (Graviton3) | Qwen3-0.6B | 16 | 1,242 / 1,389 | 604 / 760 |
| c7g.4xlarge | Qwen3-1.7B | 16 | 547 / 614 | 371 / 452 |
| c7g.4xlarge | Qwen3-1.7B Q4_K_M | 16 | 460 / 492 | 329 / 381 |
| c7g.4xlarge | SmolLM2-1.7B | 16 | 434 / 494 | 259 / 347 |
| c7g.4xlarge | Phi-4-mini | 16 | 237 / 276 | — |
| c8g.4xlarge (Graviton4) | Qwen3-0.6B | 16 | 1,391 / 1,593 | 681 / 842 |
| c8g.4xlarge | Qwen3-1.7B | 16 | 618 / 715 | 424 / 516 |
| c8g.4xlarge | Qwen3-1.7B Q4_K_M | 16 | 544 / 596 | 388 / 449 |
| c8g.4xlarge | SmolLM2-1.7B | 16 | 489 / 566 | 300 / 381 |
| c8g.4xlarge | Phi-4-mini | 16 | 282 / 321 | — |

At 8 threads the gains are similar: 1.01 to 1.21x on Graviton2, 1.06 to 1.21x on Graviton3, 1.09 to 1.31x on Graviton4. Against llama.cpp b12855 (`llama-bench -p 512,2048 -n 0`, the faster of flash attention off and on, earlier runs on the same instance types): Graviton2 now 0.86 to 1.01x (was 0.73 to 0.97x), the remaining gap at 2,048-token prompts; Graviton3 1.34 to 3.01x; Graviton4 1.37 to 2.78x.

Memory: the extra prompt-chunk buffers grow with the chunk. Peak RSS with `-c 32768` and a 2,048-token prompt, 16 threads: Qwen3-0.6B 1,124 MB before, 1,158 MB now; Qwen3-1.7B 2,294 MB before, 2,330 MB now (the same on all three machines).

### ARM, prompt attention in groups of 8 tokens

A prompt chunk's attention now walks the cached K and V once per 8 tokens instead of once per token, as the x86 engine's `ga_block` ([aarch64/DESIGN.md](../aarch64/DESIGN.md#prompt-chunk-attention-in-groups-of-tokens)). Each token's arithmetic is unchanged: logits after prompts of about 100, 520, 1,100, 2,100 and 4,000 tokens and 16 generated tokens are identical before and after, exact and fast builds, 3 and 16 threads, for Qwen3-0.6B, Qwen3-1.7B and Llama-3.2-1B (pairs of query heads) and SmolLM2-1.7B (single heads) on c7g.4xlarge, and after a 1,100-token prompt for those and Phi-4-mini (single heads) on c6g.4xlarge and c8g.4xlarge. Writing speed is unchanged.

Prompt tok/s, ARM fast build, prompts of repeated English prose, median of 3 interleaved rounds, before / now, 16 vCPU instances:

| Machine | Model | Threads | 512-token prompt | 2,048-token prompt |
|---|---|---:|---:|---:|
| c6g.4xlarge (Graviton2) | Qwen3-0.6B | 8 | 465 / 474 | 271 / 288 |
| c6g.4xlarge | Qwen3-0.6B | 16 | 879 / 896 | 507 / 558 |
| c6g.4xlarge | Qwen3-1.7B | 16 | 370 / 373 | 286 / 297 |
| c6g.4xlarge | SmolLM2-1.7B | 16 | 306 / 315 | 226 / 246 |
| c6g.4xlarge | Phi-4-mini | 16 | 166 / 169 | 123 / 135 |
| c8g.4xlarge (Graviton4) | Qwen3-0.6B | 16 | 1,575 / 1,606 | 839 / 909 |
| c8g.4xlarge | Qwen3-1.7B | 16 | 713 / 718 | 511 / 534 |
| c8g.4xlarge | SmolLM2-1.7B | 16 | 558 / 594 | 377 / 437 |
| c8g.4xlarge | Phi-4-mini | 16 | 319 / 332 | 221 / 251 |

Against llama.cpp b12855 on Graviton2 (`llama-bench -p 512,2048 -n 0`, the faster of flash attention off and on, an earlier run on the same instance type): Qwen3-0.6B 0.94 to 1.00x (was 0.86 to 0.99x), Qwen3-1.7B 0.98 to 1.02x, SmolLM2-1.7B 0.91 to 0.97x (was 0.84 to 0.95x). llama.cpp is still ahead on 2,048-token prompts with Qwen3-0.6B and SmolLM2.

Granite 3.1 and Phi-4-mini on c8g.4xlarge against llama.cpp b12855 on the same instance, interleaved, with the chunks of 128 tokens and before this change (commit a30c074), prompt tok/s at 8 and 16 threads, 512 and 2,048-token prompts: Granite 2B 1.60 to 1.98x, Granite 8B 1.45 to 1.75x, Phi-4-mini 1.50 to 1.78x. With this change Phi-4-mini on the same instance type is 1.54 to 1.98x (llama.cpp's figures from that run).

### ARM, prompt attention scores and values in register blocks

The scores and value steps of prompt-chunk attention now work on register blocks: four queries against two cached K rows per pass for the scores, and the same blocking for the V sums ([aarch64/DESIGN.md](../aarch64/DESIGN.md)). That is 0.75 memory loads per multiply-add, down from 1.5 (pairs of query heads) or 2.0 (single heads). Every value keeps its order of operations, so output is unchanged. Logits are identical before and after for Qwen3-0.6B, Qwen3-1.7B (4-bit), Llama-3.2-1B and Qwen2.5-0.5B after prompts of about 100, 1,100 and 2,100 tokens, in all three modes, at 3 and 16 threads (arm64 Linux on Apple silicon); for SmolLM2-1.7B and Phi-4-mini at four prompt lengths, exact and fast, 3 and 16 threads, on c7g; and for each model measured below on c6g, c7g and c8g. The ARM test suite gives the same results before and after. Writing speed is unchanged.

Prompt tok/s, median of 3 interleaved rounds, before / now, 16 vCPU instances:

| Machine | Model | Threads | 512-token prompt | 2,048-token prompt |
|---|---|---:|---:|---:|
| c6g.4xlarge (Graviton2) | Qwen3-0.6B | 8 | 470 / 490 | 286 / 315 |
| c6g.4xlarge | Qwen3-0.6B | 16 | 893 / 933 | 551 / 610 |
| c6g.4xlarge | Qwen3-1.7B | 8 | 189 / 193 | 149 / 158 |
| c6g.4xlarge | SmolLM2-1.7B | 8 | 164 / 169 | 127 / 139 |
| c6g.4xlarge | SmolLM2-1.7B | 16 | 313 / 324 | 246 / 267 |
| c7g.4xlarge (Graviton3) | Qwen3-0.6B | 16 | 1,430 / 1,458 | 817 / 868 |
| c7g.4xlarge | SmolLM2-1.7B | 16 | 519 / 524 | 387 / 420 |
| c7g.4xlarge | Phi-4-mini | 16 | 290 / 295 | 223 / 237 |
| c8g.4xlarge (Graviton4) | Qwen3-0.6B | 16 | 1,607 / 1,667 | 903 / 974 |
| c8g.4xlarge | Qwen3-1.7B | 16 | 717 / 731 | 530 / 561 |
| c8g.4xlarge | SmolLM2-1.7B | 16 | 590 / 610 | 434 / 474 |
| c8g.4xlarge | Phi-4-mini | 16 | 332 / 343 | 250 / 274 |
| c8g.4xlarge | Llama-3.2-1B | 16 | 1,041 / 1,060 | 779 / 812 |

Against llama.cpp b12855 on the same c6g.4xlarge (`llama-bench -p 512,2048 -n 0`, the faster of flash attention off and on, median of 3): Qwen3-0.6B 1.01 to 1.05x, Qwen3-1.7B 1.02 to 1.04x, SmolLM2-1.7B 0.99 to 1.00x. Graviton2 was the last place llama.cpp read these prompts faster.

### Graviton2, prompt attention over the 16-bit cache, each block widened once

The figures above are with the float32 cache. With the 16-bit cache, the default with `--fast` ([16-bit KV cache](#16-bit-kv-cache-december-2026)), the scores and value steps widened every cached row once per quad of queries, up to four times per row in an item. On Neoverse N1 those conversions take the same two FP pipes as the multiply-adds, and `--fast` read 2,000-token prompts 10 to 16% slower than `--exact` on c6g (Qwen3-0.6B at 16 threads: 535 against 634 tok/s; `--fast --kv f32` 633, `--exact --kv f16` 536), behind llama.cpp's 594. llama.cpp's tiled flash attention converts each 64-row K and V tile to float32 once for its up to 64 queries. On CPUs without i8mm (Graviton2, Ampere Altra) each block of 32 K or V rows (head_dim up to 128) is now widened once into a 16 KB buffer in the item's frame, and every quad's multiply-adds read it from there. The widening is exact and every product, sum and their order are unchanged: all-position logits and 8 generated tokens identical to the build before for Qwen3-0.6B, Qwen3-1.7B, Qwen2.5-0.5B, Llama-3.2-1B, SmolLM2-1.7B, Phi-4-mini and Granite 3.1 2B (Q8_0) at 501 and 2,001 tokens and 8 and 16 threads on c6g, and for Qwen3-0.6B at 5 threads; with the widening on for every CPU, the same on c7g and c8g, and on an arm64 Linux VM (Apple silicon) at 1, 5 and 8 threads up to 3,501 tokens; the ARM test suite passes on c6g and c7g. On Graviton3 and 4 the widening was neutral to 4% slower for items of one head (Qwen2.5, SmolLM2, Phi-4-mini), so CPUs with i8mm keep the old path (all-position logits identical to the build before on c7g and c8g).

c6g.4xlarge, `--fast`, prompt tok/s, before / after / llama.cpp b12855 (`llama-bench -p 512,2048 -n 0`, the faster of `-fa 0` and `-fa 1`, interleaved on the same instance), median of 3:

| model, Q8_0 | threads | 512-token prompt | 2,048-token prompt |
|---|---:|---:|---:|
| Qwen3-0.6B | 8 | 491 / 519 / 478 | 284 / 326 / 304 |
| Qwen3-0.6B | 16 | 940 / 996 / 939 | 533 / 612 / 595 |
| Qwen3-1.7B | 8 | 194 / 198 / 189 | 151 / 161 / 154 |
| Qwen3-1.7B | 16 | 380 / 388 / 374 | 292 / 314 / 304 |
| Qwen2.5-0.5B | 8 | 667 / 678 / 658 | 450 / 470 / 480 |
| Qwen2.5-0.5B | 16 | 1,305 / 1,326 / 1,216 | 888 / 919 / 865 |
| Llama-3.2-1B | 8 | 281 / 285 / 285 | 218 / 230 / 232 |
| Llama-3.2-1B | 16 | 554 / 563 / 556 | 432 / 455 / 451 |
| SmolLM2-1.7B | 8 | 171 / 172 / 170 | 135 / 139 / 141 |
| SmolLM2-1.7B | 16 | 337 / 339 / 332 | 267 / 275 / 273 |
| Phi-4-mini | 8 | 89 / 89 / 86 | 72 / 75 / 74 |
| Phi-4-mini | 16 | 175 / 176 / 170 | 141 / 146 / 145 |
| granite-3.1-2b | 8 | 112 / 113 / 111 | 85 / 90 / 91 |
| granite-3.1-2b | 16 | 221 / 224 / 217 | 169 / 178 / 176 |

Every 16-thread point and every 512-token point is now level with llama.cpp or ahead. Still behind at 8 threads and 2,048 tokens: Qwen2.5-0.5B (0.98x), SmolLM2-1.7B (0.99x), Llama-3.2-1B and Granite 3.1 2B (0.99x), models whose items carry one head or whose head_dim is 64, so a widened block serves fewer queries. With the widening off (Graviton3 and 4), the same diff on main 4bc1a37 against main, both orders interleaved, median of 6: c7g 1.002 to 1.038x, c8g 0.998 to 1.003x (two builds of the old path that differ only in loop alignment differ by up to 0.4% there, and up to 4% on c7g).

### ARM, exact Q4_K prompt chunks, eight tokens per weight load

In exact mode a prompt chunk against a Q4_K matrix went through the one-vector kernel (`q4i_range_k`) a token at a time, unpacking every super-block's codes again for each token. `q4ck_range` does the same arithmetic for 8 tokens per load of the weights: a row's four F chains do not depend on each other, so one pass per chain shares each code load and nibble split among 8 tokens ([aarch64/DESIGN.md](../aarch64/DESIGN.md)). Every value keeps its operations and their order, so output is unchanged: logits and text identical before and after for Qwen3-1.7B, Qwen3.5-2B and Mistral-7B Q4_K_M after prompts of about 300 and 1,100 tokens, `--exact` and `--fast`, at 3 and 16 threads, on c6g, c7g and c8g; for Qwen3-0.6B, Qwen3-1.7B and Qwen3.5-2B Q4_K_M after about 100 and 1,100 tokens in all three modes, and for Qwen3-1.7B Q4_K_M and Qwen3-0.6B Q4_K_S after prompts of 2 to 40 tokens at 1, 3, 5 and 7 threads (arm64 Linux on Apple silicon). The ARM test suite passes. Fast mode and writing are unchanged.

Exact-mode prompt tok/s, before / now / llama.cpp b12855 on the same instance (`llama-bench -p 512,2048 -n 0`, the faster of flash attention off and on), best of 3 interleaved rounds, 16 vCPU instances, run 20261204-r15:

| Machine | Model, Q4_K_M | Threads | 512-token prompt | 2,048-token prompt |
|---|---|---:|---:|---:|
| c6g.4xlarge (Graviton2) | Qwen3-1.7B | 8 | 107 / 158 / 130 | 96 / 136 / 113 |
| c6g.4xlarge | Qwen3-1.7B | 16 | 212 / 311 / 258 | 190 / 267 / 223 |
| c6g.4xlarge | Qwen3.5-2B | 8 | 118 / 166 / 126 | 115 / 162 / 122 |
| c6g.4xlarge | Qwen3.5-2B | 16 | 229 / 319 / 249 | 225 / 312 / 242 |
| c6g.4xlarge | Mistral-7B | 8 | 22 / 32 / 28 | 21 / 30 / 26 |
| c6g.4xlarge | Mistral-7B | 16 | 44 / 64 / 56 | 42 / 60 / 52 |
| c7g.4xlarge (Graviton3) | Qwen3-1.7B | 8 | 159 / 222 / 172 | 140 / 188 / 105 |
| c7g.4xlarge | Qwen3-1.7B | 16 | 300 / 415 / 313 | 264 / 353 / 195 |
| c7g.4xlarge | Qwen3.5-2B | 8 | 169 / 225 / 221 | 165 / 219 / 190 |
| c7g.4xlarge | Qwen3.5-2B | 16 | 315 / 414 / 401 | 309 / 405 / 347 |
| c7g.4xlarge | Mistral-7B | 8 | 33 / 46 / 46 | 31 / 42 / 33 |
| c7g.4xlarge | Mistral-7B | 16 | 62 / 87 / 83 | 58 / 79 / 61 |
| c8g.4xlarge (Graviton4) | Qwen3-1.7B | 8 | 194 / 282 / 190 | 170 / 234 / 122 |
| c8g.4xlarge | Qwen3-1.7B | 16 | 351 / 497 / 340 | 308 / 416 / 220 |
| c8g.4xlarge | Qwen3.5-2B | 8 | 206 / 281 / 238 | 201 / 273 / 210 |
| c8g.4xlarge | Qwen3.5-2B | 16 | 365 / 486 / 422 | 357 / 475 / 372 |
| c8g.4xlarge | Mistral-7B | 8 | 41 / 59 / 49 | 38 / 53 / 37 |
| c8g.4xlarge | Mistral-7B | 16 | 74 / 105 / 88 | 69 / 95 / 66 |

Now against before: 1.31 to 1.48x. Against llama.cpp, exact Q4_K prompts were behind in 28 of these 36 cells (0.72 to 0.96x); now they are 1.13 to 1.32x on Graviton2, 1.00 to 1.81x on Graviton3 and 1.15 to 1.92x on Graviton4. The closest is Mistral-7B on c7g at 8 threads and 512 tokens (45.8 / 45.6). `--fast` is unchanged by this kernel and 1.18 to 2.23x llama.cpp on these rows, with the Graviton2 kernel [below](#graviton2-q4_k-fast-prompt-chunks-four-pairs-per-weight-load); it is still ahead of exact on Graviton3 and 4: exact is about 0.8 of fast for Mistral-7B there.

### Graviton2, Q4_K fast prompt chunks, four pairs per weight load

Without i8mm (Neoverse N1, Graviton2), `--fast` Q4_K prompt chunks ran `q4kq_range`, one pair of tokens per pass over the weights. `q4kq8_range` keeps its arithmetic and takes 4 pairs per load of the weight codes: the 4 rows of a group sit in the lanes, one 16-byte load of the pair layout holds 8 columns of both tokens of a pair, and the 4 pairs share every code load and nibble split ([aarch64/DESIGN.md](../aarch64/DESIGN.md)). Output is unchanged, and still the same bytes as `smmla` on Graviton3 and later: logits and text identical before and after for Qwen3-1.7B, Qwen3.5-2B and Mistral-7B Q4_K_M after prompts of about 300 and 1,100 tokens, in all three modes, at 3 and 16 threads on c6g; and against the i8mm kernel for Qwen3-1.7B, Qwen3.5-2B and Qwen3-0.6B Q4_K_S after about 100 and 1,100 tokens and for prompts of 2 to 40 tokens (arm64 Linux on Apple silicon, i8mm switched off in a test build). The ARM test suite gives the same results with and without it on c6g and c7g. Exact mode, Graviton3 and later, and writing are unchanged.

`--fast` prompt tok/s on c6g.4xlarge (Graviton2, 16 vCPU), before / now / llama.cpp b12855 on the same instance, best of 3 interleaved rounds, run 20261204-r15:

| Model, Q4_K_M | Threads | 512-token prompt | 2,048-token prompt |
|---|---:|---:|---:|
| Qwen3-1.7B | 8 | 130 / 168 / 130 | 109 / 135 / 113 |
| Qwen3-1.7B | 16 | 256 / 328 / 258 | 215 / 265 / 222 |
| Qwen3.5-2B | 8 | 141 / 177 / 125 | 138 / 172 / 122 |
| Qwen3.5-2B | 16 | 274 / 340 / 249 | 269 / 333 / 242 |
| Mistral-7B | 8 | 27 / 36 / 28 | 25 / 32 / 26 |
| Mistral-7B | 16 | 54 / 72 / 56 | 50 / 64 / 52 |

### Graviton3 and 4: the 8-bit parts of Q4_K_M files in chunks, and exact Q4_K prompts with smmla

Two changes for 4-bit files on CPUs with i8mm ([aarch64/DESIGN.md](../aarch64/DESIGN.md), "Prompt chunks with Q4 matrices"). A Q4_K_M file's 6-bit tensors (half of `ffn_down` and `attn_v`) become Q8_0 at load, and in a model with Q4 matrices those Q8_0 copies read a chunk one token at a time before; they now run the batched `il8mmla` kernel, 4 rows x 4 tokens per tile, in both modes. And exact mode's Q4_K chunks (`q4ck_range`, sdot) now run on `smmla` (`q4cm_range`): the same tile shape as llama.cpp's `ggml_gemm_q4_K_8x8_q8_K`, keeping only what the exact bytes need, the per-32 activation scale and one float step per sub-block. Output is unchanged: logits and text identical before and after for Mistral-7B, Qwen3-1.7B and Qwen3.5-2B Q4_K_M after prompts of about 300 and 1,100 tokens, in all three modes, at 3 and 16 threads on c7g and c8g (36 of 36 each), and on arm64 Linux on Apple silicon for Qwen3-0.6B Q4_K_M and Q4_K_S too, and for Qwen3-1.7B prompts of 2 to 40 tokens. The ARM test suite gives the same results with and without the change on c6g and c7g. Graviton2 (no i8mm) and writing are unchanged.

Prompt tok/s on the same instance, before / now / llama.cpp b12855, best of 3 interleaved rounds, run 20261204-r15 (r23):

| Instance | Model, Q4_K_M | Threads | exact, 512 tokens | exact, 2,048 | `--fast`, 512 | `--fast`, 2,048 |
|---|---|---:|---:|---:|---:|---:|
| c7g.4xlarge | Mistral-7B | 8 | 46 / 61 / 46 | 42 / 54 / 33 | 58 / 68 / 46 | 52 / 59 / 33 |
| c7g.4xlarge | Mistral-7B | 16 | 87 / 115 / 83 | 80 / 103 / 60 | 106 / 122 / 83 | 95 / 108 / 60 |
| c7g.4xlarge | Qwen3-1.7B | 8 | 222 / 286 / 171 | 188 / 232 / 105 | 270 / 312 / 171 | 218 / 245 / 105 |
| c7g.4xlarge | Qwen3-1.7B | 16 | 416 / 536 / 313 | 353 / 436 / 195 | 491 / 562 / 313 | 399 / 445 / 195 |
| c7g.4xlarge | Qwen3.5-2B | 8 | 224 / 304 / 221 | 218 / 293 / 190 | 262 / 325 / 221 | 252 / 311 / 190 |
| c7g.4xlarge | Qwen3.5-2B | 16 | 412 / 555 / 399 | 403 / 538 / 345 | 471 / 578 / 399 | 458 / 559 / 345 |
| c8g.4xlarge | Mistral-7B | 8 | 60 / 77 / 49 | 54 / 68 / 37 | 74 / 87 / 49 | 66 / 76 / 37 |
| c8g.4xlarge | Mistral-7B | 16 | 106 / 139 / 88 | 97 / 123 / 67 | 130 / 154 / 88 | 116 / 135 / 67 |
| c8g.4xlarge | Qwen3-1.7B | 8 | 285 / 360 / 191 | 236 / 285 / 123 | 347 / 403 / 191 | 278 / 313 / 123 |
| c8g.4xlarge | Qwen3-1.7B | 16 | 502 / 641 / 341 | 420 / 513 / 220 | 598 / 699 / 341 | 482 / 546 / 220 |
| c8g.4xlarge | Qwen3.5-2B | 8 | 284 / 381 / 238 | 276 / 365 / 210 | 331 / 417 / 238 | 316 / 396 / 210 |
| c8g.4xlarge | Qwen3.5-2B | 16 | 493 / 664 / 421 | 481 / 643 / 371 | 564 / 715 / 421 | 544 / 682 / 371 |

Exact mode is 1.21 to 1.36x faster than before and `--fast` 1.11 to 1.27x. Against llama.cpp, exact Q4_K_M prompts are now 1.34 to 2.23x on Graviton3 (were 1.01 to 1.81x) and 1.55 to 2.33x on Graviton4 (1.17 to 1.92x); `--fast` 1.45 to 2.33x and 1.70 to 2.55x. Exact is 0.88 to 0.98 of `--fast` on these rows (was 0.80 to 0.89).

### x86, reading the prompt with AVX-512 VNNI

c7i.4xlarge (Xeon Platinum 8488C, Sapphire Rapids) and c7a.4xlarge (EPYC 9R14, Zen 4), 16 vCPU each, Qwen3 Q8_0 GGUF files, prompt tok/s: the x86 engine before the VNNI work / with it (the VNNI kernels, prompt attention blocked over tokens, 128-token chunks, chunked pool jobs) / llama.cpp b12855 (`-DGGML_NATIVE=ON`: AMX on the c7i), `scripts/load/ctxbench.sh`, median of 3. Output bytes are the same before and after.

| machine | model | threads | 512 tokens | 2,048 tokens | 3,072 tokens |
|---|---|---:|---:|---:|---:|
| c7i | 0.6B | 4 | 206 / 407 / 731 | 152 / 294 / 454 | 132 / 241 / 357 |
| c7i | 0.6B | 8 | 260 / 690 / 1,261 | 211 / 507 / 794 | 197 / 423 / 635 |
| c7i | 0.6B | 16 | 166 / 601 / 1,395 | 192 / 484 / 894 | 164 / 412 / 703 |
| c7i | 1.7B | 4 | 72 / 148 / 307 | 66 / 130 / 244 | 62 / 118 / 212 |
| c7i | 1.7B | 8 | 131 / 258 / 542 | 106 / 229 / 429 | 100 / 209 / 388 |
| c7i | 1.7B | 16 | 120 / 246 / 618 | 103 / 224 / 515 | 95 / 206 / 432 |
| c7a | 0.6B | 4 | 259 / 409 / 386 | 203 / 291 / 298 | 178 / 241 / 252 |
| c7a | 0.6B | 8 | 478 / 761 / 727 | 370 / 557 / 511 | 326 / 460 / 432 |
| c7a | 0.6B | 16 | 691 / 1,282 / 1,304 | 538 / 957 / 1,023 | 471 / 814 / 793 |
| c7a | 1.7B | 4 | 95 / 148 / 149 | 86 / 128 / 134 | 82 / 118 / 124 |
| c7a | 1.7B | 8 | 182 / 281 / 292 | 165 / 244 / 246 | 155 / 224 / 225 |
| c7a | 1.7B | 16 | 308 / 506 / 517 | 282 / 445 / 465 | 259 / 412 / 413 |

- On the c7a, prompt reading is level with llama.cpp: 0.94 to 1.09 of its speed.
- On the c7i llama.cpp reads prompts with AMX, which produces one integer per 32-weight block; the x86 engine's output bytes need the 8 partial sums per block of the AVX2 kernel, so it reads prompts at 0.40 to 0.68 of llama.cpp's speed there.
- Decode with the same build gained on the c7i (4 threads, Qwen3-0.6B, no context: 57 to 68 tok/s) and lost on the c7a at 4 threads (100 to 66), from the 1-token changes; the cause was the VNNI 1-token kernel on Zen 4, so the c7a now decodes with the AVX2 kernel (and every CPU with fixed row slices for 1-token matmuls). Decode, tok/s, median of 5 (empty context) or 3 (2048 tokens), main before these changes / this build / this build with `--kernel vnni`:

| | threads | c7a | c7i |
|---|---:|---|---|
| Qwen3-0.6B, empty context | 4 | 114.9 / 115.0 / 77.9 | 59.2 / 67.3 / 67.3 |
| | 8 | 117.0 / 116.7 / 112.0 | 109.4 / 123.5 / 123.4 |
| | 16 | 100.9 / 100.9 / 102.2 | 107.2 / 105.3 / 105.1 |
| Qwen3-0.6B, 2048 tokens | 4 | 54.1 / 51.4 / 42.2 | 34.4 / 34.8 / 34.7 |
| | 8 | 64.2 / 60.9 / 59.9 | 65.2 / 63.6 / 63.5 |
| | 16 | 59.7 / 60.7 / 60.0 | 41.7 / 63.8 / 63.9 |
| Qwen3-1.7B, empty context | 4 | 37.5 / 37.5 / 26.9 | 22.9 / 24.0 / 24.1 |
| | 8 | 40.3 / 40.3 / 39.3 | 42.9 / 44.9 / 44.8 |
| | 16 | 39.4 / 39.7 / 39.1 | 45.0 / 43.2 / 43.3 |

At 2048 tokens and 4 to 8 threads the c7a decodes about 5% slower than before these changes; not yet explained.

### x86, prompts in chunks with Q4 matrices

c7i.4xlarge and c7a.4xlarge, `Qwen3-1.7B-Q4_K_M.gguf`, prompt tok/s against llama.cpp b12855 (`-DGGML_NATIVE=ON`), median of 3. Before: one token at a time (no x86 prompt chunks with Q4 matrices). After: prompt chunks, the 1-token Q4 kernel per row tile and token, so the output bytes are the same as before.

| machine | threads | prompt | before | after | llama.cpp | after / llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| c7i | 4 | 512 | 33.3 | 92.0 | 277.5 | 0.33 |
| c7i | 4 | 2,048 | 28.9 | 85.2 | 221.4 | 0.38 |
| c7i | 8 | 512 | 61.6 | 168.9 | 513.2 | 0.33 |
| c7i | 8 | 2,048 | 53.1 | 157.7 | 406.4 | 0.39 |
| c7a | 4 | 512 | 50.8 | 111.9 | 187.1 | 0.60 |
| c7a | 4 | 2,048 | 43.0 | 101.2 | 155.3 | 0.65 |
| c7a | 8 | 512 | 58.8 | 218.0 | 358.5 | 0.61 |
| c7a | 8 | 2,048 | 51.3 | 197.3 | 295.6 | 0.67 |

Writing: c7i 1.06 to 1.15x llama.cpp, c7a 0.84 to 0.86x.

### x86, Q4_K prompt chunks on AVX-512 VNNI

The Q4_K prompt kernel now runs on AVX-512 VNNI (`vpdpbusd`, 16 rows per tile) and keeps the same arithmetic order as the 1-token kernel, so the output bytes are unchanged: logits and tokens identical to the previous build at `-t 1, 8, 16` on real Qwen3-0.6B and 1.7B Q4_K_M files, c7i and c7a; `make test-q4kv` checks the kernel byte for byte. AVX2-only CPUs keep the previous kernel.

c7i.4xlarge and c7a.4xlarge, Qwen3 Q4_K_M, prompt tok/s, median of 3, against llama.cpp b12855 (`-DGGML_NATIVE=ON`):

| machine | model | threads | prompt | before | after | llama.cpp | after / llama.cpp |
|---|---|---:|---:|---:|---:|---:|---:|
| c7i | 1.7B | 8 | 512 | 201.9 | 276.4 | 609.7 | 0.45 |
| c7i | 1.7B | 8 | 2,048 | 187.4 | 250.5 | 494.3 | 0.51 |
| c7i | 1.7B | 16 | 512 | 203.3 | 283.0 | 692.0 | 0.41 |
| c7i | 1.7B | 16 | 2,048 | 191.9 | 259.1 | 556.7 | 0.47 |
| c7i | 0.6B | 16 | 512 | 520.1 | 715.3 | 1,642.0 | 0.44 |
| c7a | 1.7B | 8 | 512 | 218.0 | 287.2 | 355.8 | 0.81 |
| c7a | 1.7B | 8 | 2,048 | 197.6 | 253.5 | 295.6 | 0.86 |
| c7a | 1.7B | 16 | 512 | 422.8 | 553.3 | 692.8 | 0.80 |
| c7a | 1.7B | 16 | 2,048 | 385.1 | 491.3 | 592.2 | 0.83 |
| c7a | 0.6B | 16 | 512 | 1,084.1 | 1,361.0 | 1,543.6 | 0.88 |

Writing speed is unchanged. Still behind llama.cpp: this kernel keeps exact-mode bytes, so activations stay float per 32 values; llama.cpp rounds them to 8 bits per 256 values (q8_K) and on c7i uses AMX. A `--fast-prompt` Q4_K kernel with that rounding is next.

### x86, Q4_K prompt chunks with --fast-prompt

With `--fast` or `--fast-prompt`, prompt chunks now read Q4_K matrices with a kernel of their own: the activations rounded to 8 bits with one scale per 256 values (llama.cpp's q8_K), the 4-bit codes multiplied against them in integers (`vpmaddubsw`, then `vpdpwssd` with the sub-block scales), one float step per super-block. The prompt's last token still goes through the exact kernel. The default (`--exact`) bytes are unchanged: logits and tokens identical to the previous build at `-t 1, 8, 16` on real Qwen3-0.6B and 1.7B Q4_K_M files, c7i and c7a. `--fast-prompt` output is the same at `-t 1, 8, 16`, with `--no-batch` and in `--chat`; `make test-q4kf` checks the kernel against an integer model of it. `--no-q4k-batch` gives the previous `--fast-prompt` bytes.

How close to exact, logits after a 751-token prompt (KL divergence from `--exact`, same top token in every case):

| model | previous `--fast-prompt` | now |
|---|---:|---:|
| Qwen3-0.6B Q4_K_M | 1.4e-3 | 1.0e-3 |
| Qwen3-1.7B Q4_K_M | 2.0e-3 | 3.3e-3 |

Prompt tok/s, `--fast-prompt`, median of 3, against llama.cpp b12855 (`-DGGML_NATIVE=ON`), same instance per row:

| machine | model | threads | prompt | before | after | llama.cpp | after / llama.cpp |
|---|---|---:|---:|---:|---:|---:|---:|
| c7i | 1.7B | 8 | 512 | 342.3 | 484.6 | 584.4 | 0.83 |
| c7i | 1.7B | 8 | 2,048 | 300.2 | 405.0 | 474.0 | 0.85 |
| c7i | 1.7B | 16 | 512 | 337.7 | 467.0 | 676.7 | 0.69 |
| c7i | 1.7B | 16 | 2,048 | 294.2 | 391.9 | 531.7 | 0.74 |
| c7i | 0.6B | 8 | 512 | 789.1 | 1,006.4 | 1,387.7 | 0.73 |
| c7i | 0.6B | 16 | 512 | 767.9 | 883.2 | 1,637.1 | 0.54 |
| c7a | 1.7B | 16 | 512 | 404.3 | 450.9 | 636.2 | 0.71 |
| c7a | 1.7B | 16 | 2,048 | 356.2 | 402.6 | 552.7 | 0.73 |
| c7a | 0.6B | 16 | 512 | 1,120.2 | 1,238.9 | 1,482.8 | 0.84 |

On c7i, `--fast-prompt` reads Q4_K prompts 1.3 to 2.0 times as fast as the default now (751 tokens, 1 to 16 threads; 1.7B at 8 threads: 264 to 480 tok/s). On c7a it is not faster than the default (491.8 against 457.1 tok/s for the same 751 tokens at 16 threads): the Q4_K matrices take 24% of the prompt time instead of 31%, but the files' Q6_K matrices go through the fast 8-bit kernel, which without AMX takes 36% where the exact one takes 27% (perf, Qwen3-0.6B, 1 thread). The server images turn `--fast-prompt` on only on CPUs with AMX-INT8, so AMD machines keep the default. Writing speed is unchanged. On c7i, 16 threads (two per core) read prompts slower than 8 here, while llama.cpp gains from them.

### x86, the --fast-prompt Q4_K kernel with one row per lane

The `--fast-prompt` Q4_K kernel now puts one matrix row in each 32-bit lane: 16 rows against 16 tokens, the rows' code bytes transposed once per 64 weights, so each `vpdpbusd` covers 16 rows and no sums run across lanes. The integers and the float steps per (row, token) are the same as before, so the output is too: `make test-q4kf` passes, and `--fast-prompt` output is byte for byte the previous build's on real Qwen3-0.6B and Mistral-7B Q4_K_M files at `-t 1, 8, 16` on c7i and c7a. The kernel alone runs 1.6 to 1.8 times as fast on both machines (`make bench-q4kf`). Default (`--exact`) output and writing speed are unchanged.

Prompt tok/s with `--fast-prompt` (on 35235a5, before Mistral's mixed groups became Q4_K rows), median of 3, against llama.cpp b12855 (`-DGGML_NATIVE=ON`), same instance per row:

| machine | model | threads | prompt | this engine | llama.cpp | ratio |
|---|---|---:|---:|---:|---:|---:|
| c7i | Mistral-7B | 8 | 512 | 135.9 | 116.3 | 1.17 |
| c7i | Mistral-7B | 8 | 2,048 | 118.9 | 103.9 | 1.14 |
| c7i | Mistral-7B | 16 | 512 | 132.6 | 134.2 | 0.99 |
| c7i | Mistral-7B | 16 | 2,048 | 115.8 | 118.7 | 0.98 |
| c7i | Qwen3-1.7B | 8 | 512 | 571.0 | 559.9 | 1.02 |
| c7i | Qwen3-1.7B | 8 | 2,048 | 462.2 | 452.5 | 1.02 |
| c7i | Qwen3-1.7B | 16 | 512 | 576.2 | 646.6 | 0.89 |
| c7i | Qwen3-1.7B | 16 | 2,048 | 470.2 | 512.9 | 0.92 |
| c7a | Mistral-7B | 8 | 512 | 64.5 | 79.4 | 0.81 |
| c7a | Mistral-7B | 8 | 2,048 | 59.4 | 71.7 | 0.83 |
| c7a | Mistral-7B | 16 | 512 | 108.4 | 143.7 | 0.75 |
| c7a | Mistral-7B | 16 | 2,048 | 100.6 | 130.8 | 0.77 |
| c7a | Qwen3-1.7B | 8 | 512 | 309.6 | 351.9 | 0.88 |
| c7a | Qwen3-1.7B | 8 | 2,048 | 270.2 | 310.4 | 0.87 |
| c7a | Qwen3-1.7B | 16 | 512 | 559.5 | 682.8 | 0.82 |
| c7a | Qwen3-1.7B | 16 | 2,048 | 493.5 | 559.1 | 0.88 |

Before this change the same `--fast-prompt` runs were at 0.69 to 0.84x on c7i and 0.67 to 0.73x on c7a for Mistral-7B, and 0.69 to 0.85x on c7i for Qwen3-1.7B. On a 434-token prompt (best of 3), Mistral-7B went from 92.5 to 131.3 tok/s on c7i at 16 threads, and from 93.5 to 113.4 on c7a, where the default reads 105.2: `--fast-prompt` is now faster than the default on c7a too (Qwen3-1.7B: 488.2 against 459.8 at 16 threads). The server images still turn it on only on CPUs with AMX-INT8.

### x86, the 8-bit fast prompt kernel without AMX, one row per lane

Without AMX (AMD, or `--kernel vnni`), `--fast` and `--fast-prompt` read Q8_0 matrices, and the 6-bit parts of Q4_K_M files that become 8-bit at load, with a new kernel: one matrix row per 32-bit lane, 16 rows against 16 tokens, the rows' bytes transposed once per 32-weight block so each `vpdpbusd` covers 16 rows. Each accumulator starts at the block's total of -128 times the token's codes (filled when the token is quantized), so the products stay the true signed ones. Per row and token it runs the same integer and float steps as before, so the output is the same: `make test-q8f` passes, `--fast-prompt` output is byte for byte the previous build's on Qwen3-1.7B Q8_0 and Mistral-7B Q4_K_M at `-t 1, 8, 16` and `--fast` on Qwen3-0.6B Q8_0 (c7a and c7i), and `make test-fast-prompt-x86` and `make test-fast-e2e-x86` pass on c7a (263 cases byte for byte with the ARM fast build). The kernel alone runs 2.9 to 3.3 times as fast on c7a (`make bench-q8f`). Machines with AMX keep the AMX kernel.

Prompt tok/s with `--fast-prompt` on c7a.4xlarge, median of 3, against llama.cpp b12855 (`-DGGML_NATIVE=ON`), same instance:

| model | threads | prompt | this engine | llama.cpp | ratio |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B Q8_0 | 8 | 512 | 491.6 | 271.5 | 1.81 |
| Qwen3-1.7B Q8_0 | 8 | 2,048 | 396.8 | 243.3 | 1.63 |
| Qwen3-1.7B Q8_0 | 16 | 512 | 874.7 | 474.6 | 1.84 |
| Qwen3-1.7B Q8_0 | 16 | 2,048 | 710.9 | 425.7 | 1.67 |
| Mistral-7B Q4_K_M | 8 | 512 | 110.5 | 84.0 | 1.32 |
| Mistral-7B Q4_K_M | 8 | 2,048 | 98.6 | 76.1 | 1.29 |
| Mistral-7B Q4_K_M | 16 | 512 | 200.4 | 154.4 | 1.30 |
| Mistral-7B Q4_K_M | 16 | 2,048 | 181.7 | 139.1 | 1.31 |

On a 434-token prompt (best of 3, 16 threads) Qwen3-1.7B Q8_0 went from 399.7 to 978.9 tok/s with `--fast-prompt`, where the default reads 535.6, and Mistral-7B Q4_K_M from 160.6 to 208.7 (default 117.3). The server images now use `--fast-prompt` on AMD too ([when the images use --fast-prompt](#x86-when-the-images-use---fast-prompt)). On c7i the images use AMX; `--kernel vnni` with this kernel reads Qwen3-1.7B Q8_0 prompts faster than AMX (641.5 against 591.4 tok/s at 8 threads) and Mistral-7B Q4_K_M slightly slower (140.6 against 143.9).

### x86, when the images use --fast-prompt

The server images start the engine with `--fast-prompt` on Intel CPUs with AMX-INT8 and on AMD CPUs with AVX-512 VNNI, because there it reads prompts faster than the default on every file measured. Prompt tok/s, the engine alone, 434-token prompt, 16 threads, best of 3, exact / `--fast-prompt`; c7a and c8a on 1d5ea60, c7i on 3341074:

| model | c7a.4xlarge (AMD Zen 4) | c8a.4xlarge (AMD Zen 5) | c7i.4xlarge (Intel Sapphire Rapids, AMX) |
|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 1,320 / 2,000 | 2,339 / 3,424 | 738 / 1,078 |
| Qwen3-1.7B Q8_0 | 529 / 977 | 891 / 1,511 | 266 / 507 |
| Qwen3-1.7B Q4_K_M | 530 / 948 | 865 / 1,650 | 242 / 533 |
| Mistral-7B Q8_0 | 117 / 200 | 159 / 321 | 56.4 / 133 |
| Mistral-7B Q4_K_M | 118 / 208 | 188 / 354 | 51.9 / 120 |

Across 434- and about 1,700-token prompts at 8 and 16 threads `--fast-prompt` is 1.3 to 2.0 times as fast as the default on the two AMD machines and 1.3 to 2.9 on the c7i. Before the 8-bit fast prompt kernel without AMX (above), Q8_0 files on AMD read prompts 0.6 to 0.9 times as fast with `--fast-prompt`, so the images kept the default there. `TIE_EXACT=1` keeps exact mode; Qwen3.5 models stay exact. What exact means: the same bytes on every machine and at every thread count.

### x86, prompts on the second thread of each core

On c7i.4xlarge (8 cores, 16 CPUs) a second thread per core adds little to prompt reading: the matmul kernels keep a core's vector units busy with one thread. The `--fast-prompt` Q4_K kernel alone on CPU 0 takes 1.25 ms for 2048 x 1024 x 128 tokens; run on CPUs 0 and 8 (the same core) at once, each copy takes 2.42 to 2.47 ms, and the exact Q4_K kernel goes from 4.40 to 8.58 ms. Reading Mistral-7B Q4_K_M with `--fast-prompt`, 16 threads run the same number of instructions as 8 (194.8 against 194.3 billion) in 200 instead of 120 billion cycles.

Prompt tok/s on a 434-token prompt, best of 3 (main at e051bff): 8 threads, 8 threads pinned one per core, 12, 16:

| model | mode | 8 | 8, one per core | 12 | 16 |
|---|---|---:|---:|---:|---:|
| Mistral-7B Q4_K_M | `--fast-prompt` | 160.4 | 160.5 | 162.5 | 160.2 |
| Mistral-7B Q4_K_M | default | 65.7 | 65.5 | 67.9 | 71.1 |
| Qwen3-1.7B Q4_K_M | `--fast-prompt` | 658.5 | 662.6 | 685.9 | 701.6 |
| Qwen3-1.7B Q4_K_M | default | 308.3 | 308.1 | 305.8 | 340.2 |

The parts outside the matmuls still gain from the second thread, so 16 threads (the default) read prompts as fast as 8 or up to 10% faster. llama.cpp gains more from them, but at 8 threads this engine already reads these files about as fast as llama.cpp does at 16 (its 16-thread, 512-token runs above: 134.2 tok/s for Mistral-7B, 646.6 for Qwen3-1.7B).

### x86, AMX where it wins, and exact Q4_K prompts with one row per lane

Two changes to prompt reading on x86, with the same output bytes as before. `--fast-prompt` and default (`--exact`) output is byte for byte the previous build's on Qwen3-0.6B Q8_0, Qwen3-1.7B Q4_K_M and Mistral-7B Q4_K_M at `-t 1, 8, 16`, on c7i and c7a. `make test-fast-prompt-x86` and `make test-fast-e2e-x86` pass on both, as do `make test-q4kv`, `test-q4kf` and `test-q8f`.

- **AMX only above K = 2,048.** On c7i the 8-bit fast prompt kernel without AMX (one row per lane) reads matrices with K up to 2,048 faster than AMX does, so AMX now takes only the larger ones. AMX also lost time to false sharing: its activation tables hold 16 tokens per cache line, while the jobs that quantize prompt tokens gave each thread about 4 of them. On Intel those jobs now claim whole groups of 16 tokens while such tables are written (AMX inputs, and the `--fast-prompt` Q4_K kernel's). On AMD the idle threads cost more than the shared lines, so it stays as it was.
- **Exact Q4_K prompt kernel with one row per lane (Intel).** The exact-mode Q4_K kernel must convert and add every 4-product lane in the 1-token kernel's order: 8 conversions and 8 fused multiply-adds per 32 weights per row and token, where llama.cpp's AMX path does 1 and 2 per 256. The new kernel runs 16 rows against 8 tokens. It decodes the rows' scales and transposes their codes once per pass instead of once per row and 4 tokens. It starts each lane total at the bits of 1.5 x 2^23 so that one subtraction gives its float, instead of a conversion that competes with the dot product for the same execution port. The kernel alone runs 1.37 times as fast on c7i (`make bench-q4kv`, 2048 x 2048 x 128 tokens: 8.18 to 5.96 ms). On Zen 4 it is 10% slower (it keeps its accumulators in memory, and Zen 4 stores 512 bits at half rate), so AMD keeps the previous kernel.

Prompt tok/s on c7i.4xlarge, 434-token prompt, best of 3, same instance per row:

| model | mode | threads | before | after |
|---|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | `--fast-prompt` | 8 | 1,256.4 | 1,751.5 |
| Qwen3-0.6B Q8_0 | `--fast-prompt` | 16 | 1,358.7 | 1,795.3 |
| Qwen3-1.7B Q8_0 | `--fast-prompt` | 8 | 662.3 | 756.3 |
| Qwen3-1.7B Q8_0 | `--fast-prompt` | 16 | 659.1 | 742.6 |
| Qwen3-1.7B Q4_K_M | default | 1 | 42.3 | 53.1 |
| Qwen3-1.7B Q4_K_M | default | 8 | 305.0 | 384.9 |
| Qwen3-1.7B Q4_K_M | default | 16 | 339.6 | 393.9 |
| Qwen3-1.7B Q4_K_M | `--fast-prompt` | 8 | 653.9 | 765.8 |
| Qwen3-1.7B Q4_K_M | `--fast-prompt` | 16 | 693.4 | 774.2 |

On c7a.4xlarge the same runs are unchanged within noise. An AMX version of the exact Q4_K kernel was tried in a microbenchmark and dropped under the previous exact definition, which needed a float step per 4-product lane; with one float step per block it now runs on AMX ([below](#x86-amx-for-every-prompt-matrix-q4_k-included)).

### x86, exact 8-bit prompts with one row per lane

The exact-mode 8-bit (Q8_0) prompt kernel on Intel now works the same way as the exact Q4_K one above: 16 rows against 8 tokens, each block's bytes transposed once per pass, each 4-product lane total started at the bits of 1.5 x 2^23 so that one subtraction gives its float. Output bytes are the previous build's on Qwen3-0.6B Q8_0, Qwen3-1.7B Q8_0 and Mistral-7B Q4_K_M at `-t 1, 8, 16`, default and `--fast-prompt`, on c7i and c7a; `make test-q8b`, `test-gguf-x86`, `test-long-prompt-x86`, `test-threads-x86` and `test-worker-x86` pass on both.

Exact prompt tok/s on c7i.4xlarge, 434-token prompt, best of 3, same instance:

| model | threads | before | after |
|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 1 | 107.3 | 116.0 |
| Qwen3-0.6B Q8_0 | 8 | 699.5 | 795.9 |
| Qwen3-0.6B Q8_0 | 16 | 717.9 | 781.3 |
| Qwen3-1.7B Q8_0 | 1 | 36.8 | 41.1 |
| Qwen3-1.7B Q8_0 | 8 | 250.6 | 287.4 |
| Qwen3-1.7B Q8_0 | 16 | 262.4 | 287.4 |

AMD keeps the previous kernel (unchanged within noise on c7a). Exact mode stays at about half of llama.cpp's prompt speed on c7i: its arithmetic converts and adds every 4-product lane separately (8 conversions and 8 fused multiply-adds per 32 weights per row and token), where llama.cpp does one float step per 32 weights.

### x86 against llama.cpp at 595cf18, fast mode on both chips

Prompt reading (prompts of about 600 and 2,300 tokens for Mistral-7B, 512 and 2,048 for Qwen3-1.7B) and writing (16 tokens after 512 and 2,048 of context), this engine against llama.cpp b12855 `llama-bench` on the same instance, the faster of its flash attention off and on, median of 3. `--fast-prompt` is what the images run on both machines; "exact" is the engine's default.

| machine | model | prompts, `--fast-prompt` | prompts, exact | writing |
|---|---|---|---|---|
| c7a.4xlarge | Qwen3-1.7B Q8_0 | 1.70 to 1.78x | 0.97 to 1.01x | 0.95 to 1.04x |
| c7a.4xlarge | Qwen3-1.7B Q4_K_M | 1.37 to 1.48x | 0.77 to 0.84x | 0.80 to 0.96x |
| c7a.4xlarge | Mistral-7B Q8_0 | 1.55 to 1.62x | 0.92 to 0.95x | 0.97 to 1.02x |
| c7a.4xlarge | Mistral-7B Q4_K_M | 1.30 to 1.31x | 0.72 to 0.76x | 0.90 to 0.95x |
| c7i.4xlarge | Mistral-7B Q8_0 | 1.16 to 1.23x (8 threads), 0.96 to 0.99x (16) | 0.40 to 0.49x | 1.06 to 1.10x |
| c7i.4xlarge | Mistral-7B Q4_K_M | 1.07 to 1.11x (8 threads), 0.97 to 0.99x (16) | 0.43 to 0.52x | 1.22 to 1.27x |

On c7i llama.cpp reads prompts 10 to 14% faster at 16 threads than at 8, and this engine does not. llama.cpp's AMX kernels (`amx/mmq.cpp`) alternate vector work (unpacking 4-bit codes, applying scales) with tile multiplies, and a core has one AMX unit, so the second thread of a core overlaps one with the other. This engine's fast VNNI kernels already keep the core's dot-product port busy from one thread. Giving the second thread of each core the AMX version of the 8-bit kernel while the first runs VNNI (same output bytes) gained 7% on Qwen3-1.7B Q8_0 at 16 threads and nothing on the other models, so it is not in.

### x86, AMX for every prompt matrix, Q4_K included

On Intel CPUs with AMX-INT8 (c7i: Sapphire Rapids) prompt chunks of 16 tokens or more now run on AMX for every Q8_0 matrix and for Q4_K matrices in both modes; AMD and other CPUs keep the VNNI kernels. Output bytes are the previous build's: Qwen3-1.7B Q4_K_M, Qwen3.5-2B Q4_K_M, Qwen3-0.6B Q8_0, Phi-4-mini Q8_0 and Mistral-7B Q4_K_M, `--exact` and `--fast-prompt`, at `-t 1, 8, 16` (Mistral 8 and 16), on c7i and c7a. `make test-q4kv`, `test-q4kf`, `test-q8b`, `test-q8f`, `test-fast-prompt-x86`, `test-fast-e2e-x86`, `test-gguf-x86`, `test-threads-x86`, `test-q35-worker-x86` and `test-arch-parity` pass on both, except that on c7a `test-fast-e2e-x86` reports 14 of its 263 cases for the thread count in the timing line (14 threads, the AMD pool's core per CCD left free, against 16 recorded); their output bytes match.

- **The 8-bit kernel's results.** The AMX Q8_0 kernel wrote each 16 x 16 tile of results one float at a time; it is now transposed in registers and written with one store per token. That made AMX faster than VNNI at every matrix size (1.5 to 1.6x, `make bench-q8f`, one thread), so the K > 2,048 limit is gone.
- **Exact Q4_K on AMX.** With one float step per 32-value block ([What exact means](VERIFICATION.md#what-exact-means)), each block's integer total can come from a tile multiply: the rows' 4-bit codes are unpacked to bytes, `tdpbssd` gives the totals of 16 rows x 16 tokens per sub-block, and each row runs exact mode's float steps on them.
- **Fast Q4_K on AMX.** `--fast-prompt`'s Q4_K arithmetic sums `sc_j * T_j` over a super-block in integers. With each weight multiplied by its sub-block scale (at most 945, split into a low and a high byte), that sum is one `tdpbsud` chain per super-block, so one tile store per 256 weights instead of 8.
- **Both hyperthreads of a core.** The two threads of a core share its 48 KB L1. Run on both at once, the exact Q4_K kernel took 2.3 to 2.9 times as long per call as on one thread alone (`make bench-q4kv` shapes), because its two 22 KB frames and the activation tables did not fit; in half super-blocks its frame is 15 KB and each thread takes 1.9 times as long, so the core gets 5 to 7% more done with two threads than with one. The 8-bit kernel's frame went from 23 to 14 KB the same way.

Prompt tok/s on one c7i.4xlarge, 16 threads, best of 3, against llama.cpp b12855 `llama-bench -fa 1` (its faster setting here) on the same instance:

| model | mode | 512 tokens: before / after / llama.cpp | 2,048 tokens: before / after / llama.cpp |
|---|---|---|---|
| Qwen3-1.7B Q4_K_M | exact | 643 / 842 / 768 | 517 / 632 / 636 |
| Qwen3-1.7B Q4_K_M | `--fast-prompt` | 745 / 1,029 / 768 | 582 / 724 / 636 |
| Qwen3.5-2B Q4_K_M | exact | 625 / 788 / 659 | 601 / 764 / 639 |
| Qwen3.5-2B Q4_K_M | `--fast-prompt` | 709 / 947 / 659 | 689 / 908 / 639 |
| Mistral-7B Q4_K_M | exact | 134 / 192 / 177 | 121 / 165 / 157 |
| Mistral-7B Q4_K_M | `--fast-prompt` | 163 / 226 / 177 | 142 / 190 / 157 |
| Qwen3-0.6B Q8_0 | exact | 1,650 / 1,942 / 1,847 | 985 / 1,089 / 1,121 |
| Qwen3-1.7B Q8_0 | exact | 717 / 914 / 776 | 563 / 671 / 616 |
| SmolLM2-1.7B Q8_0 | exact | 635 / 797 / 714 | 493 / 582 / 577 |
| Phi-4-mini Q8_0 | exact | 360 / 453 / 369 | 288 / 341 / 300 |
| Granite 3.1 2B Q8_0 | exact | 420 / 533 / 464 | 331 / 394 / 373 |
| Llama 3.2 1B Q8_0 | exact | 1,060 / 1,342 / 1,197 | 853 / 1,012 / 959 |

Q8_0 files read prompts at the same speed in both modes. At 8 threads the engine is 1.07 to 1.58x llama.cpp on every row (Qwen3-1.7B Q4_K_M exact 615 to 809 tok/s at 512 tokens, against 653), and at 16 threads 1.03x and up except at 2,048 tokens for Qwen3-0.6B (0.96 to 0.97x), SmolLM2 with `--fast-prompt` (0.95x) and Qwen3-1.7B Q4_K_M exact (0.99x). One thread: Qwen3-1.7B Q4_K_M exact 89 to 117 tok/s, `--fast-prompt` 104 to 147; Qwen3-0.6B 254 to 311. On c7a.4xlarge (no AMX) speeds are unchanged within noise.

### x86, exact Q4_K prompts: each block's scales decoded once

The exact Q4_K prompt kernel without AMX (q4ke: Zen 4, and Intel for chunks under 16 tokens) runs a block of 16 rows against 8 tokens per pass, and decoded the rows' super-block scales again on every pass. It now decodes them once per block into a table on the worker's stack (64 KB for K up to 16,384, larger matrices keep the per-pass decode; worker stacks are 256 KB). Same arithmetic, same bytes: logits, text and token ids are main's for Qwen3-1.7B and Mistral-7B Q4_K_M and Qwen3-0.6B Q4_0 and Q4_K `.asmbin` files, a short and a 2,001-token prompt, `--exact`, `--fast` and `--fast-prompt`, at `-t 1, 8` and every CPU, on c7a, c7i and c6a (the fast modes need AVX-512, so not on c6a; exact output is one set of bytes across all three). The `BARE_METAL` build (02-baremetal-os, 32 KB AP stacks) keeps the per-pass decode.

Exact prompt tok/s on c7a.4xlarge, all 16 CPUs, median of 5 interleaved rounds, before / after (a second copy of the old binary in the same rounds: within 1.3%):

| model | 501 tokens | 2,001 tokens |
|---|---:|---:|
| Qwen3-1.7B Q4_K_M | 990 / 1,078 (+8.9%) | 836 / 898 (+7.4%) |
| Mistral-7B Q4_K_M | 192 / 212 (+10.2%) | 179 / 195 (+8.7%) |
| Qwen3-14B Q4_K_M | 102 / 111 (+9.0%) | 95 / 104 (+8.9%) |

Decode (empty and after 2,000 tokens), `--fast-prompt`, and every cell on c7i and c6a (no AVX-512) are unchanged within the same rounds' noise; memory is the same to 1 MB.

### x86, where the threads run

The same machines, 8 threads, Qwen3-0.6B, 0 and about 2,000 tokens of context, median of 5, tok/s. "Packed" pins the threads to CPUs 0 to 7 (on the c7a one L3 domain, the first of its two CCDs); "spread" alternates the two domains. The engine now places its threads the "spread" way when it has fewer threads than CPUs ([USAGE.md](USAGE.md#thread-count-and-cpu-quotas)).

| machine | context | not pinned | packed | spread |
|---|---:|---:|---:|---:|
| c7a | 0 | 89.8 (67 to 100) | 58.8 | 102.1 |
| c7a | 2048 | 51.8 | 33.1 | 54.4 |
| c7i | 0 | 80.8 | 107.3 (one per core) | 103.5 |
| c7i | 2048 | 57.6 | 58.3 | 57.6 |

## Gemma 4 12B and 31B

llama.cpp at commit aa16847 (December 2026; a later tree than the b12855 of the sections above, since b12855 predates Gemma 4) built on the same machine (`-DGGML_NATIVE=ON`: AMX on Sapphire Rapids), `llama-bench -p 512 -n 64 -r 1`, flash attention off and on. The engine: a raw prompt of 841 tokens (898 on the runners) and 64 tokens written, its own prefill and decode lines. Rounds interleaved, median.

The engine's decode lines come after its prompt, llama-bench's `tg64` with an empty context, so the decode rows favour llama.cpp by the attention over the prompt. The "same depth" rows compare like with like: the engine after a 9-token prompt against `tg64`, and after its 841-token prompt against `tg64 -d 841`.

AWS, us-west-2, Spot, Ubuntu 24.04, 16 vCPU, 16 threads.

c7i.4xlarge (Intel Xeon, Sapphire Rapids: AVX-512, AMX), this build, 2 rounds:

| File | | `--exact` | `--fast-prompt` | `--fast-native` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---:|---:|---:|---:|---:|
| gemma-4-12B-it Q8_0 | prompt | 106.3 | 119.0 | 119.3 | 107.4 | 115.6 |
| | decode | 7.30 | 7.70 | 7.69 | 6.89 | 6.99 |
| gemma-4-12b-it Q4_K_M | prompt | 100.2 | 121.4 | 121.1 | 123.8 | 133.0 |
| | decode | 10.85 | 11.59 | 11.90 | 9.00 | 9.16 |

The table compares the engine's 841-token prompt with llama.cpp's 512, which takes less attention per token. At the same length (`llama-bench -p 841`; c7i.4xlarge, December 8, 2 rounds, `--fast-prompt`) the 4-bit file is level or ahead: 120.6 against 118.9 tok/s at 16 threads (llama.cpp flash attention on; 131.2 at 512), and 124.2 against 95.1 at 8 threads, one per core, the engine's best count. Qwen3-8B Q4_K_M on the same instance, 799 tokens: 248.6 against 199.5 tok/s at 16 threads (208.3 at 512), 1.25x; exact mode 209.5.

| File (c7i.4xlarge, December 8) | threads | `--exact` | `--fast-prompt` | llama.cpp fa 0, 512 / same length | llama.cpp fa 1, 512 / same length |
|---|---:|---:|---:|---:|---:|
| gemma-4-12b-it Q4_K_M (841 tokens) | 8 | 98.2 | 124.2 | 99.7 / 92.9 | 104.3 / 95.1 |
| | 16 | 98.0 | 120.6 | 122.7 / 114.6 | 131.2 / 118.9 |
| Qwen3-8B Q4_K_M (799 tokens) | 8 | 203.7 | 250.0 | 149.7 / 141.8 | 168.9 / 160.6 |
| | 16 | 209.5 | 248.6 | 183.0 / 173.3 | 208.3 / 199.5 |

m7i.4xlarge (Intel Xeon, Sapphire Rapids, 64 GB), gemma-4-31B-it Q8_0, the build before the last two prompt changes (prompt chunks' Q4_K matrices through `q4kf`, rows prepared on the pool), 3 rounds:

| File | | `--exact` | `--fast-prompt` | `--fast-native` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---:|---:|---:|---:|---:|
| gemma-4-31B-it Q8_0 | prompt | 40.1 | 47.2 | 47.8 | 42.5 | 45.0 |
| | decode | 2.81 | 2.96 | 2.97 | 2.68 | 2.71 |

c7a.4xlarge (AMD EPYC 9R14, Zen 4: AVX-512, no AMX), the same earlier build, 2 rounds (llama.cpp 3):

| File | | `--exact` | `--fast-prompt` | `--fast-native` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---:|---:|---:|---:|---:|
| gemma-4-12B-it Q8_0 | prompt | 101.9 | 106.1 | 105.4 | 75.6 | 77.6 |
| | decode | 5.76 | 5.93 | 5.91 | 5.78 | 5.84 |
| | decode, same depth: 9 / 841 tokens | 5.95 / 5.76 | 5.96 / 5.93 | 5.97 / 5.91 | 5.74 / 5.57 | 5.80 / 5.63 |
| gemma-4-12b-it Q4_K_M | prompt | 101.1 | 105.8 | 104.7 | 95.1 | 98.5 |
| | decode | 8.77 | 9.16 | 9.84 | 9.60 | 9.77 |
| | decode, same depth: 9 / 841 tokens | 9.57 / 8.77 | 9.60 / 9.16 | 10.35 / 9.84 | 9.44 / 9.02 | 9.62 / 9.07 |

m8g.4xlarge (Graviton4, Neoverse-V2, 64 GB), the same earlier build, 3 rounds (same depth: 1):

| File | | `--exact` | `--fast` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---:|---:|---:|---:|
| gemma-4-12B-it Q8_0 | prompt | 92.9 | 94.5 | 77.3 | 65.9 |
| | decode | 17.56 | 18.35 | 17.20 | 18.09 |
| gemma-4-12b-it Q4_K_M | prompt | 84.7 | 90.8 | 55.2 | 49.1 |
| | decode | 23.35 | 25.12 | 20.75 | 22.03 |
| gemma-4-31B-it Q8_0 | prompt | 34.9 | 35.5 | 28.8 | 25.0 |
| | decode | 7.08 | 7.33 | 7.20 | 7.57 |
| | decode, same depth: 9 / 841 tokens | 7.90 / 7.08 | 7.93 / 7.33 | 7.20 / 6.23 | 7.52 / 6.61 |

Apple M5 Max, Linux arm64 container, 12 threads, this build against the one before these changes, 3 rounds (a laptop with other work running, load 6 to 20: rounds swung by up to 20%). Prompt of 501 tokens / llama.cpp 512:

| File | | `--fast`, before | `--fast` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---:|---:|---:|---:|
| gemma-4-12B-it Q8_0 | prompt | 79.1 | 95.7 | 70.2 | 92.7 |
| | decode | 15.6 | 16.4 | 13.5 | 14.1 |

GitHub runners, 4 vCPU each, gemma-4-12b-it Q4_K_M, 3 rounds. Prompt of 898 tokens / llama.cpp 512. This build (run 48011056948) on an Intel Xeon Platinum 8573C and a Neoverse-N2; the AVX2-only AMD EPYC 7763 is in the next table:

| Runner | | `--exact` | `--fast` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---:|---:|---:|---:|
| ARM64 (Neoverse-N2) | prompt | 6.76 | 14.25 | 12.18 | 11.34 |
| | decode | 4.71 | 4.73 | 4.95 | 5.31 |
| | decode, same depth: 9 / 898 tokens | 5.27 / 4.71 | 5.29 / 4.73 | 4.95 / 4.37 | 5.31 / 4.44 |
| x86-64 (Intel Xeon Platinum 8573C) | prompt | 14.73 | – | 13.70 | 14.13 |
| | decode | 2.88 | – | 3.05 | 3.08 |
| | decode, same depth: 9 / 898 tokens | 3.28 / 2.88 | – | 3.05 / 2.92 | 3.08 / 2.70 |

Only exact mode ran on the Xeon runner. The N2 runner's `--fast` reads the file's rows as exact mode does when writing (no `--fast-native` copies); at an empty context the two engines write at the same speed there (5.29 against 5.31).

GitHub runner with AMD EPYC 7763 (Zen 3: AVX2, no AVX-512), 4 vCPU, 4 threads, run 48022972483, December 8: the AVX2 fast mode (`q4kf2` for Q4_K prompt chunks, `q6v2` for Q6_K rows) against main before it (87fd530, exact mode; it has no Gemma 4) and llama.cpp aa16847. Prompt of 898 tokens (Gemma) or 852 (Qwen3) / llama.cpp 512; decode: 64 tokens after the prompt / llama.cpp `tg64 -d` at the same depth. Best of 2 rounds (a noisy neighbour slowed one `--fast-native` Gemma round to 9.38 and 1.98):

| File | | main `--exact` | `--exact` | `--fast-prompt` | `--fast-native` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| gemma-4-12b-it Q4_K_M | prompt | – | 6.14 | 10.02 | 10.10 | 8.25 | 8.43 |
| | decode, same depth | – | 3.24 | 3.58 | 3.59 | 3.47 | 3.22 |
| Qwen3-8B Q4_K_M | prompt | 10.11 | 10.10 | 16.98 | 16.93 | 12.96 | 13.60 |
| | decode, same depth | 5.66 | 5.66 | 5.85 | 5.98 | 5.78 | 5.21 |
| Qwen3-14B Q4_K_M | prompt | 5.33 | 5.34 | 8.77 | 8.63 | 6.75 | 7.04 |
| | decode, same depth | 2.92 | 2.89 | 3.00 | 3.00 | 2.96 | 2.82 |

Exact mode's bytes and speed did not change (the same logits and tokens as main for both Qwen3 files). The AVX2 fast mode reads prompts at 1.19 to 1.25x llama.cpp's speed (with the longer prompt) and 1.6 to 1.7x exact mode's, and writes at 1.01 to 1.03x at the same depth. Most of the writing gain is the 16-bit KV cache at depth 852 to 898 (exact mode keeps 32 bits); reading the Q6_K matrices as 6-bit rows adds 0 to 2% on this runner. The earlier 0.85x for writing compared the engine after its prompt with llama.cpp's empty context; at the same depth exact mode was 0.93x.

## Gemma 4 E2B, E4B and 26B-A4B

ggml-org's Q8_0 files. llama.cpp b12855 (9a278b0) built on the same machine (`-DGGML_NATIVE=ON`), `llama-bench -p` with the engine's prompt length, `-n 64 -r 1`, flash attention off and on. The engine: `scripts/bench/prompt.txt` (497 tokens; 501 with 26B-A4B's template) and 64 tokens written after a short prompt, its own prefill and decode lines. Rounds interleaved, median of 3. AWS, us-west-2, Spot, Ubuntu 24.04, 16 vCPU.

m8g.4xlarge (Graviton4, Neoverse-V2), 16 threads; 26B-A4B on the build with the prompt-chunk fix of December 8 (the run before it read the experts of a chunk wrongly under il8mmla, and fast: its 273 tok/s are void):

| File | | `--exact` | `--fast` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---|---:|---:|---:|---:|
| gemma-4-E2B-it Q8_0 | prompt | 1237.2 | 1216.0 | 520.0 | 401.4 |
| | decode | 82.69 | 82.50 | 57.68 | 60.78 |
| gemma-4-E4B-it Q8_0 | prompt | 419.6 | 419.2 | 220.9 | 185.4 |
| | decode | 43.58 | 44.22 | 33.66 | 34.82 |
| gemma-4-26B-A4B-it Q8_0 | prompt | 149.6 | 149.3 | 136.5 | 106.1 |
| | decode | 51.57 | 52.11 | 40.40 | 43.70 |

m7i.4xlarge (Intel Xeon Platinum 8488C, Sapphire Rapids: AVX-512, AMX), 8 and 16 threads:

| File | threads | | `--exact` | `--fast-prompt` | llama.cpp fa 0 | llama.cpp fa 1 |
|---|---:|---|---:|---:|---:|---:|
| gemma-4-E2B-it Q8_0 | 8 | prompt | 1650.5 | 1731.0 | 1095.7 | 1153.2 |
| | | decode | 34.27 | 34.59 | 30.19 | 30.86 |
| | 16 | prompt | 1602.2 | 1707.6 | 1228.4 | 1336.2 |
| | | decode | 38.83 | 38.91 | 28.51 | 28.90 |
| gemma-4-E4B-it Q8_0 | 8 | prompt | 580.1 | 596.3 | 346.0 | 394.2 |
| | | decode | 18.43 | 18.49 | 15.80 | 16.10 |
| | 16 | prompt | 569.6 | 597.7 | 396.8 | 462.0 |
| | | decode | 19.35 | 19.33 | 15.43 | 15.49 |
| gemma-4-26B-A4B-it Q8_0 | 8 | prompt | 171.8 | 182.1 | 106.2 | 110.4 |
| | | decode | 21.11 | 21.22 | 16.54 | 16.89 |
| | 16 | prompt | 173.7 | 183.3 | 121.9 | 127.9 |
| | | decode | 22.53 | 22.82 | 18.05 | 18.53 |

The first x86 run (before the attention change below) read E2B's prompt at 1222 tok/s (`--fast-prompt`) and 1142 (`--exact`) against llama.cpp's 1364 at 16 threads: 0.90x and 0.84x; E4B 497.5 and 478.9 against 475.6, 26B-A4B 142.1 and 136.9 against 95.7 (llama.cpp's numbers there from that instance; the table's from a second m7i.4xlarge). The pool's job timings (a `-DTP_PROF` build) showed why: the matmuls took the same time at 8 and 16 threads, but the attention of a prompt chunk ran as one pool job per row and layer (7,460 for this prompt), each of E2B's 8 query heads one item, so at 16 threads half the pool waited at every join, and those jobs got slower with more threads (371 against 443 million cycles in all). llama.cpp's `flash_attn_ext_tiled` takes every row and head of the batch in one operation. The engine now runs the attention of a chunk's rows below position 512 (and inside the window) as one pool job over (row, head) items, each the item it ran before, so the bytes are unchanged (the same md5 on every file, both runs): E2B's prompt went from 1222 to 1708 tok/s at 16 threads and from 1322 to 1731 at 8.

## gpt-oss-20b

ggml-org's `gpt-oss-20b-MXFP4.gguf` (41e8a94), llama.cpp b12855 built on the same machine (`-DGGML_NATIVE=ON`), `llama-bench -p 550 -n 64 -r 1` with its default flash attention (auto: on for this model on CPU). The engine: `scripts/bench/prompt.txt` as the user message (550 tokens with the chat template, the same length), its own prefill line; decode: 64 tokens after an 81-token chat prompt, against `tg64` with an empty context. AWS, us-west-2, Spot, Ubuntu 24.04, 16 vCPU, December 8, 2 rounds interleaved, their mean. tok/s:

| Instance | threads | | `--exact` | `--fast` / `--fast-native` | llama.cpp | ratio (exact) |
|---|---:|---|---:|---:|---:|---:|
| m8g.4xlarge (Graviton4) | 16 | prompt | 122.0 | 122.0 | 111.8 | 1.09 |
| | | decode | 69.0 | 68.7 | 64.2 | 1.07 |
| | 8 | prompt | 79.6 | 79.5 | 61.2 | 1.30 |
| | | decode | 43.5 | 43.6 | 41.8 | 1.04 |
| m7i.4xlarge (Sapphire Rapids) | 16 | prompt | 103.0 | 103.3 | 94.7 | 1.09 |
| | | decode | 34.8 | 35.2 | 31.2 | 1.11 |
| | 8 | prompt | 103.3 | 103.2 | 93.0 | 1.11 |
| | | decode | 32.3 | 32.4 | 27.0 | 1.20 |

Every mode runs the same MXFP4 kernels; the fast modes differ only in the Q8_0 attention matrices and the cache, a percent or less here. The steps that got there, on the same instances (exact mode, 16 / 8 threads):

| Change | Graviton4 prompt | Sapphire Rapids prompt | Sapphire Rapids decode |
|---|---:|---:|---:|
| first build: prompt chunks run each token's rows one vector at a time (ARM) or decode each row's codes again for every token (x86) | 106.8 / 65.8 | 67.0 / 65.2 | 28.6 / 23.6 |
| a tile of rows decoded once per chunk (`mxf4_batch`, `mxf4_tile_range`; x86 with `vpdpbusd`) | 122.0 / 79.6 | 105.9 / 106.8 | – |
| one token on AVX-512 VNNI: codes copied once per call so a 64-byte load is four blocks (`mxf4_vrange`) | – | – | 29.6 / 24.8 |
| a thread's run of 8-row blocks in one call; a prefetch 6 KB ahead in the row stream | – | – | 34.8 / 32.3 |

Decode reads about 1.9 GB per token (1.27 GB of MXFP4 experts, 0.62 GB of Q8_0 LM head), so writing follows memory bandwidth: on the m7i, 34.8 tok/s is about 66 GB/s. Before the prefetch the engine's MXFP4 rows took 36 to 40% of decode time at 50 GB/s, the same share with or without the VNNI kernel; the prefetch distance is the gain (1,024 bytes: 33.7 / 27.6 tok/s; 3,072: 34.7 / 31.7; 6,144: 34.8 / 32.4). The decode figures favour llama.cpp by a few tokens of context.

## Method

- Both engines built on the machine they ran on.
- This engine: `asm-llm -m qwen3-<size>-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 64 -t N`. Greedy, fast mode. Decode tok/s from the engine's statistics line; the engine reports 25 prompt tokens.
- Kernels on the Gravitons: every kernel was run with `--kernel` in each round and the kernel table was set from those runs afterwards. The tables show the kernel that the shipped table selects for that CPU and thread count; the automatic choice was then run separately (see [VERIFICATION.md](VERIFICATION.md#same-output-on-every-machine-qwen3)).
- Kernel on the M5: forced to `il16sdot`, which the table selects for Apple.
- llama.cpp: built from master with `-DGGML_NATIVE=ON -DGGML_OPENMP=OFF` and the GCC of Amazon Linux 2023, run as `llama-bench -m Qwen3-<size>-Q8_0.gguf -ngl 0 -p 0 -n 64 -r 1 -t N`.
- The two engines alternate within each round; the tables show the median of 3 rounds.
- llama.cpp keeps its KV cache in 16-bit (f16, its default); this engine's is 32-bit, so at long context it reads about twice the attention bytes per token. Tables that say "the faster of flash attention off and on" took llama.cpp's better result of the two.
- `llama-bench` prompts are random token ids, with no tokenizer and no chat template.
- AWS: c6g, c7g, c8g and c9g `.16xlarge` (64 vCPU), us-west-2, Amazon Linux 2023, threads not pinned, nothing else running. x86: c7a.4xlarge (AMD EPYC 9R14, 16 vCPU).
- Apple M5: a MacBook running a Linux arm64 VM (Docker Desktop, 18 CPUs visible, container limited to 12), 3 rounds. llama.cpp built with `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm`.

To run TIE against llama.cpp on your own machine with one command (pinned llama.cpp release and GGUF files, an A/A control and output hashes): [REPRODUCE.md](REPRODUCE.md).

`make bench-a64` runs the same kind of interleaved sweep (see `scripts/bench_compare.sh`). Its default prompt differs from the one above; set `PROMPT=...` in the environment and `BENCH_ROUNDS=3` to match.

### x86, decode at 16 threads

Two changes to the x86 thread pool and decode attention:

- One thread per usable CPU (the automatic count since the thread count change) now keeps the pool spinning between jobs. Before, that count put the pool in the mode where each worker sleeps on a futex and is woken for every job, about a microsecond per job each way.
- Decode attention work items keep the query heads of one KV head together, so the thread that takes an item reads that head's cached K and V rows once for all its query heads. The split depends only on the head and chunk counts, not on the thread count.

c7i.4xlarge (Xeon Platinum 8488C, 8 cores, 16 vCPU, automatic count 15) and c7a.4xlarge (EPYC 9R14, 16 cores), x86 default build, before and after on the same instance, best of 3; 2048: after a prompt of about 2,150 tokens. llama.cpp b12855 `llama-bench -n 64 -d N -r 3`, the faster of flash attention off and on. tok/s, before / after / llama.cpp:

| machine | model | threads | context | before | after | llama.cpp |
|---|---|---:|---:|---:|---:|---:|
| c7i | Qwen3-0.6B | 15 | 0 | 133.1 | 133.2 | 110.7 |
| c7i | Qwen3-0.6B | 16 | 0 | 108.0 | 139.1 | 129.5 |
| c7i | Qwen3-0.6B | 16 | 2048 | 58.6 | 78.1 | 73.3 |
| c7i | Qwen3-1.7B | 16 | 0 | 43.2 | 49.0 | 47.8 |
| c7i | Phi-4-mini-instruct | 16 | 0 | 21.8 | 23.4 | 22.1 |
| c7i | Phi-4-mini-instruct | 8 | 2048 | 18.0 | 18.6 | 17.4 |
| c7i | Phi-4-mini-instruct | 16 | 2048 | 16.8 | 19.5 | 18.4 |
| c7i | granite-3.1-8b-instruct | 16 | 0 | 10.7 | 11.3 | 10.1 |
| c7i | granite-3.1-8b-instruct | 16 | 2048 | 9.4 | 9.8 | 8.8 |
| c7i | granite-3.1-2b-instruct | 16 | 0 | 29.9 | 33.4 | 32.3 |
| c7i | SmolLM2-1.7B-Instruct | 16 | 0 | 42.3 | 47.2 | 48.9 |
| c7a | Qwen3-0.6B | 16 | 0 | 98.5 | 98.3 | 102.6 |
| c7a | Qwen3-0.6B | 16 | 2048 | 51.3 | 63.3 | 65.4 |
| c7a | Qwen3-1.7B | 16 | 0 | 37.6 | 38.5 | 38.5 |
| c7a | Phi-4-mini-instruct | 16 | 0 | 17.8 | 18.1 | 18.0 |
| c7a | Phi-4-mini-instruct | 16 | 2048 | 13.4 | 15.1 | 15.9 |
| c7a | granite-3.1-8b-instruct | 16 | 0 | 8.5 | 8.6 | 8.6 |
| c7a | granite-3.1-8b-instruct | 16 | 2048 | 6.3 | 6.5 | 7.8 |
| c7a | SmolLM2-1.7B-Instruct | 16 | 0 | 37.0 | 37.8 | 39.4 |

At 8 threads nothing moves by more than 1% except Phi-4-mini with 2048 in the cache (+2 to 3%). Output is unchanged: `test-threads-x86` and `test-slots-x86` pass; the e2e cases match the build before the change except those the harness checks against the ARM engine's values (usage text, and on the c7i the automatic thread count); and Qwen3-0.6B, Phi-4-mini and Granite 8B answers to a 2,000-token prompt are byte-identical before and after at thread counts from 1 to 16 on both machines.

Still behind on the c7a: Qwen3-0.6B with an empty context at 16 threads (0.96x; at 8 threads 1.09x), SmolLM2 (0.95 to 0.96x), and Granite 8B with 2048 in the cache (0.83x). Granite 8B with an empty context reads its 8.7 GB of weights at 8.6 tok/s, about 74 GB/s, as llama.cpp does; on a c7a.4xlarge neither gets past that, and it stays under 10 tok/s.

### x86, decode shares by core and L3 domain

A 1-token matmul or attention job gave each thread an equal fixed share, and every thread waited for the last. On a c7i with more threads than cores, the threads that share a core run at about 0.6 of a thread alone on one, so the lone threads waited on the pairs: 9 threads ran Qwen3-0.6B at 0.7 of 8. On the c7a the 16 cores sit on two L3 domains (CCDs) with their own links to memory, and an odd thread count put more rows on one of them, so counts alternated up and down.

Now each thread's share is weighted: 3 parts for a thread that shares its core with another of the pool's threads, 5 for one alone, and each L3 domain gets an equal part of the rows whatever number of threads it holds. Attention on a pool whose threads share cores leaves the last quarter of its items to be claimed by whichever threads finish first. Rows and items are still independent and merged in a fixed order, so output is byte-identical at every thread count (`test-threads-x86`, `test-slots-x86` and `test-worker-x86` pass on both machines; Qwen3-0.6B logits and text after a 2,000-token prompt are identical to main at 1, 7, 9 and 16 threads).

c7i.4xlarge and c7a.4xlarge, main 6dff7aa before / after on the same instance, interleaved, best of 3; 2048: after a prompt of about 2,150 tokens. Decode tok/s:

| machine | model | context | 8 | 9 | 10 | 12 | 14 | 15 | 16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c7i | Qwen3-0.6B | 0 | 136 / 136 | 92 / 134 | 101 / 137 | 118 / 141 | 136 / 147 | 144 / 149 | 152 / 152 |
| c7i | Qwen3-0.6B | 2048 | 79 / 79 | 52 / 76 | 55 / 78 | 65 / 79 | 74 / 82 | 77 / 83 | 83.2 / 87.5 |
| c7i | Qwen3-1.7B | 0 | 49.2 / 49.1 | 31.3 / 46.2 | 34.5 / 47.2 | 40.7 / 49.2 | 47.3 / 51.1 | 50.1 / 52.2 | 52.6 / 52.4 |
| c7i | Qwen3-1.7B | 2048 | 39.0 / 38.9 | | | 31.7 / 38.7 | 36.6 / 40.3 | 38.4 / 40.8 | 40.9 / 42.0 |
| c7i | Mistral-7B Q4_K_M | 0 | 18.1 / 18.1 | | | 16.3 / 18.9 | 18.8 / 19.7 | 20.1 / 20.0 | 21.0 / 21.0 |
| c7a | Qwen3-0.6B | 0 | 111 / 111 | 104 / 111 | 111 / 111 | 110 / 110 | 106 / 106 | 102 / 105 | 97 / 105 |
| c7a | Qwen3-0.6B | 2048 | 63.2 / 63.1 | 60.1 / 62.8 | 61.7 / 61.6 | 62.6 / 62.6 | 62.1 / 62.0 | 59.9 / 61.7 | 64.3 / 63.6 |
| c7a | Qwen3-1.7B | 0 | 38.6 / 38.6 | 36.2 / 38.7 | 38.8 / 38.8 | 38.9 / 38.8 | 38.8 / 38.8 | 37.6 / 38.7 | 38.9 / 39.0 |
| c7a | Mistral-7B Q4_K_M | 0 | 15.0 / 15.1 | | | 15.3 / 15.3 | 15.2 / 15.2 | 14.8 / 15.2 | 15.2 / 15.3 |

Still not right after this change: on the c7i, 9 threads were 1 to 6% slower than 8 (Qwen3-1.7B 49.1 to 46.2), and no fixed weight for the paired threads fixed both 9 and 10 to 14 threads; see [x86, decode shares that follow measured speed](#x86-decode-shares-that-follow-measured-speed). On the c7a, Qwen3-0.6B with an empty context gives back about 5% from 12 to 16 threads. Raw output: `opt-x86-decode/20261204-0132` and `20261204-0153`.

### x86, decode shares that follow measured speed

The 3:5 weight for a thread that shares its core is a guess, and how much an SMT sibling slows a thread depends on the model and the thread count. On a pool whose threads share cores, every 16 one-token matmuls each thread's rows per cycle of its share now set its weight (a quarter of the way at a time, within 1/8 to 8 times the average). Attention keeps the fixed weights: it has few items, so a share is a coarse step and the measured rate is noisy (adapting it made 8 threads at 2k context 3% slower). Pools without SMT (the c7a, or 8 threads on the c7i) keep the fixed weights too. Rows are independent, so output is byte-identical at every thread count (Qwen3-0.6B logits and text after a 2,000-token prompt identical to main at 1, 7, 9 and 16 threads; `test-threads-x86`, `test-slots-x86`, `test-worker-x86` and `test-gguf-x86` pass on both machines).

c7i.4xlarge, main 5b2bf8a before / after on the same instance, interleaved, best of 3; 2048: after a prompt of about 2,150 tokens. Decode tok/s:

| model | context | 8 | 9 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 0 | 118.0 / 116.6 | 117.0 / 120.1 | 120.0 / 120.6 | 124.2 / 124.0 | 127.2 / 127.0 | 129.2 / 129.8 |
| Qwen3-0.6B | 2048 | 69.0 / 69.1 | 66.9 / 67.2 | 68.4 / 68.7 | 70.1 / 69.8 | 71.8 / 71.0 | 75.3 / 75.5 |
| Qwen3-1.7B | 0 | 43.4 / 43.2 | 41.4 / 43.8 | 42.2 / 44.1 | 43.7 / 44.9 | 44.6 / 45.5 | 45.7 / 45.7 |
| Qwen3-1.7B | 2048 | 33.9 / 33.9 | | | 34.1 / 34.9 | | 36.7 / 36.8 |
| Mistral-7B Q4_K_M | 0 | 15.4 / 15.4 | | | 16.1 / 16.2 | | 18.2 / 18.5 |

Qwen3-1.7B now gains with every thread from 8 to 16. Left: Qwen3-0.6B at 2k context, 9 threads 3% under 8 (the attention step). On the c7a, Qwen3-0.6B with an empty context still drops from about 112 tok/s at 8 threads to about 100 at 16, and that is not the pool: each thread takes about as long per job at 16 threads as at 9 with half the rows, so the small model is limited by memory bandwidth from about 8 threads, and more threads only add contention. Also tried and dropped: the job and the counter the threads spin on in one cache line, or the counter alone in its line (no gain; the c7a was 4 to 5% slower on Qwen3-1.7B at 2k context and 16 threads); running one-token matmuls on 8 of 16 threads on the c7a (+6% on Qwen3-0.6B, -4% on Mistral-7B). Raw output: `opt-x86-decode/20261204-0842`, `-0912`, `-0924`, `-0936` and `-1024`.

### x86, Intel decode at one thread per core

With the exact arithmetic of one float step per block, Intel decode ran on the AVX2 rows, which lost the old VNNI kernel's two rows per pass (one activation load for both) and its prefetch; 8 threads on the c7i fell 3 to 9% below the old exact build. That kernel (`q8v_range`) now runs the same sequence: `vpdpbusd` gives each block's exact integer total, the four totals of a 128-byte group are reduced in registers, then one fused multiply-add per block, so the bytes are the AVX2 rows' (Qwen3-0.6B, Qwen3-1.7B and Qwen3-8B Q8_0 logits and text identical at 1, 8, 12 and 16 threads, c7i and c7a; `test-threads-x86`, `test-worker-x86`, `test-q8b` pass). It runs on Intel with AVX-512 VNNI when no two of the pool's threads share a core; with SMT pairs the AVX2 rows are faster (16 threads on the c7i), so those pools keep them.

c7i.4xlarge, fork main c02df2b before / after on the same instance, best of 3; 2048: after a prompt of about 2,000 tokens. Decode tok/s:

| model | context | 8 | 12 | 16 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 0 | 109.8 / 125.7 | 121.3 / 121.3 | 138.1 / 138.0 |
| Qwen3-0.6B | 2048 | 74.9 / 81.0 | 77.2 / 76.7 | 83.8 / 83.8 |
| Qwen3-1.7B | 0 | 43.7 / 45.8 | 47.3 / 47.2 | 51.6 / 51.6 |
| Qwen3-1.7B | 2048 | 36.9 / 38.5 | 38.4 / 38.4 | 41.5 / 41.8 |
| Qwen3-8B (run d9, another c7i) | 0 | 11.8 / 12.7 | | |

Raw output: `opt-x86-decode/d9-20261204-1145` and `d9b-20261204-1209`.

Between 9 and 15 threads some of the c7i's cores ran two of the pool's threads and the rest one, and the whole pool fell back to the AVX2 rows: 9 threads ran at 0.88 of 8. The kernel is now chosen per thread: a thread alone on its core takes `q8v_range`, a thread that shares its core the AVX2 rows. Same bytes (Qwen3-0.6B and Qwen3-1.7B Q8_0 logits and text identical at 1, 8, 9, 12 and 16 threads on c7i and c7a; `make all`, `test-threads-x86`, `test-worker-x86`, `test-q8b` pass).

c7i.4xlarge, fork main 3e8b0ab before / after on the same instance, best of 3. Decode tok/s:

| model | context | 8 | 9 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 0 | 125.2 / 125.4 | 110.7 / 125.8 | 114.1 / 127.1 | 121.5 / 130.1 | 128.9 / 134.2 | 137.3 / 137.4 |
| Qwen3-0.6B | 2048 | 81.5 / 81.4 | 73.1 / 79.0 | 74.0 / 78.8 | 76.9 / 80.3 | 80.0 / 82.0 | 83.6 / 83.2 |
| Qwen3-1.7B | 0 | 45.5 / 45.5 | 44.2 / 45.8 | 45.0 / 46.3 | 47.0 / 47.6 | 48.9 / 49.1 | 50.8 / 50.8 |
| Qwen3-1.7B | 2048 | 38.1 / 38.0 | 36.5 / 37.6 | 37.0 / 37.8 | 38.3 / 38.8 | 39.7 / 39.8 | 40.8 / 41.0 |

The c7a (no SMT) is unchanged. Still below 8 threads: Qwen3-0.6B at 2048 tokens, 9 to 12 threads (attention; handing its tail out in smaller claims did not help). Raw output: `opt-x86-decode/ln1-20261204-1249`.

### x86, Q4_K_M files: Q4_K rows per layer

A Q4_K_M file keeps `attn_v` and `ffn_down` at 6 bits in some layers. The x86 loader used to make each such group 8-bit in every layer, so Mistral-7B read 5.6 GB per token where the file holds 4.4. Now a group that is Q4_K in some layers only keeps 4-bit rows in those layers and is 8-bit only where the file is not 4-bit ([MODELS.md](MODELS.md#on-the-x86-64-engine)). Resident size: Mistral-7B Q4_K_M 5.55 to 4.90 GB, Qwen3-1.7B Q4_K_M 1.42 to 1.28 GB.

c7a.4xlarge (EPYC 9R14) and c7i.4xlarge (Xeon Platinum 8488C), fork main 7a74b1f before and after, same instance, best of 3; 2048: after a prompt of about 2,150 tokens. bartowski's Mistral-7B-Instruct-v0.3 Q4_K_M, unsloth's Qwen3-1.7B Q4_K_M. llama.cpp b12855 `llama-bench -n 64 -d N -r 3`, the faster of flash attention off and on. Decode tok/s, before / after / llama.cpp:

| machine | model | threads | context | before | after | llama.cpp |
|---|---|---:|---:|---:|---:|---:|
| c7a | Mistral-7B | 8 | 0 | 13.5 | 15.4 | 16.8 |
| c7a | Mistral-7B | 16 | 0 | 13.8 | 15.7 | 16.9 |
| c7a | Mistral-7B | 16 | 2048 | 12.2 | 13.6 | 14.7 |
| c7a | Qwen3-1.7B | 16 | 0 | 50.2 | 55.7 | 59.4 |
| c7a | Qwen3-1.7B | 16 | 2048 | 38.2 | 41.7 | 45.3 |
| c7i | Mistral-7B | 8 | 0 | 14.7 | 15.9 | 12.9 |
| c7i | Mistral-7B | 16 | 0 | 17.1 | 19.2 | 15.3 |
| c7i | Mistral-7B | 16 | 2048 | 14.4 | 16.0 | 12.8 |
| c7i | Qwen3-1.7B | 16 | 0 | 61.8 | 67.6 | 54.2 |
| c7i | Qwen3-1.7B | 16 | 2048 | 45.5 | 48.7 | 40.5 |

Decode is 11 to 16% faster on the c7a and 7 to 13% on the c7i. On the c7a it is still 0.92 to 0.94 of llama.cpp's: the 6-bit layers and the 6-bit LM head are still 8-bit here. Prompts are 1 to 2% slower, and 7% slower on the c7i with `--fast-prompt` (Mistral, 16 threads: 115 to 106 tok/s at about 600 tokens, 106 to 99 at about 2,300), where the 4-bit layers now go through the VNNI kernel instead of the 8-bit AMX one.

Checks on both machines: `test-gguf-x86` (the image the loader builds equals `gguf_to_asmbin.py --widen`'s file byte for byte, with `GGUF_IMAGE=1` on the development host; the files whose types change by layer agree with `scripts/gguf_ref.py`), `test-threads-x86`; Mistral `test-arch-x86`: top token same, KL 4.1e-7 against `scripts/arch_ref.py`; Qwen3-1.7B against `gguf_ref.py`: top token same at every position, KL 0.0006 to 0.0013 (0.0011 to 0.0012 before); `test_gguf.py --real`: the GGUF and its `.asmbin` give the same output. The ARM64 engine reads such an `.asmbin` too, and makes the same weights from the GGUF file, so both engines give the same bytes for it in exact mode.

### x86, Q4_K decode rows on AVX-512 VNNI

One-token Q4_K rows now run on `q4k1v_body` (AVX-512 VNNI, four rows per pass, [aarch64/DESIGN.md](../aarch64/DESIGN.md#x86-q4_k-decode-rows-on-avx-512-vnni-q4k1v_body)) on Intel at every thread count and on AMD with up to 2 of the pool's threads per L3 domain; elsewhere, with `--kernel avx2` and on CPUs without AVX-512 VNNI, the AVX2 rows as before. Same bytes: logits and text of 32 written tokens identical to main's on unsloth's Qwen3-1.7B Q4_K_M and IBM's Granite 4.0-H micro Q4_K_M (Granite: the pending Granite 4.0-H x86 patches, before and after), `--exact`, `--fast` and `--fast-native` (m7a) or `--fast-prompt` (m7i), at `-t 1, 4, 16`, prompt in chunks and with `--no-batch`, and with `--kernel avx2`; exact logits are one hash on both machines (Granite: `681b7e62b7135d69`, the hash the ARM engine gives). `make test-q4kv`, `test-q8b`, `test-q8f`, `test-q4kf`, `test-fast-e2e-x86`, `test-fast-prompt-x86`, `test-fast-native-x86`, `test-threads-x86`, `test-worker-x86`, `test-q35-worker-x86`, `test-gguf-x86`, `test-gemma-x86` pass on the m7i.

m7a.4xlarge (EPYC 9R14, Zen 4) and m7i.4xlarge (Xeon Platinum 8488C), main before / after on the same instance, interleaved, median of 3; llama.cpp b12855 `llama-bench -n 64` through `scripts/bench/reproduce.sh` on the same instance. `--exact` (`--fast` within 1%). Decode tok/s, 64 tokens after a one-sentence prompt:

| machine | model | threads | before | after | llama.cpp |
|---|---|---:|---:|---:|---:|
| m7a | Qwen3-1.7B Q4_K_M | 1 | 15.0 | 17.3 | 21.6 |
| m7a | Qwen3-1.7B Q4_K_M | 2 | 28.9 | 33.4 | |
| m7a | Qwen3-1.7B Q4_K_M | 4 | 48.4 | 52.4 | |
| m7a | Qwen3-1.7B Q4_K_M | 8 | 55.3 | 55.3 | 58.2 |
| m7a | Qwen3-1.7B Q4_K_M | 16 | 56.7 | 56.5 | 59.0 |
| m7a | Granite 4.0-H micro Q4_K_M | 1 | 7.2 | 8.3 | 11.2 |
| m7a | Granite 4.0-H micro Q4_K_M | 2 | 13.9 | 15.8 | |
| m7a | Granite 4.0-H micro Q4_K_M | 4 | 25.6 | 27.4 | |
| m7a | Granite 4.0-H micro Q4_K_M | 8 | 32.1 | 32.2 | 30.6 |
| m7a | Granite 4.0-H micro Q4_K_M | 16 | 33.7 | 33.7 | 31.6 |
| m7i | Qwen3-1.7B Q4_K_M | 1 | 8.2 | 9.6 | 7.5 |
| m7i | Qwen3-1.7B Q4_K_M | 8 | 59.9 | 69.6 | 49.2 |
| m7i | Qwen3-1.7B Q4_K_M | 16 | 73.1 | 75.5 | 57.0 |
| m7i | Granite 4.0-H micro Q4_K_M | 1 | 4.6 | 5.6 | 4.1 |
| m7i | Granite 4.0-H micro Q4_K_M | 8 | 33.0 | 39.8 | 27.2 |
| m7i | Granite 4.0-H micro Q4_K_M | 16 | 40.8 | 42.4 | 31.1 |

Prompts do not use these rows and are unchanged. On the m7a at 8 and 16 threads (4 and 8 per CCD) the pool keeps the AVX2 rows: decode there is bound by memory, and the VNNI rows measured the same at 8 and 1 to 3% slower at 16. The m7a at 1 thread is still behind llama.cpp (0.80x Qwen3-1.7B, 0.74x Granite): in a perf profile of Qwen3-1.7B decode the Q4_K rows and the 8-bit rows made from the file's Q6_K tensors take about equal time, and the 8-bit rows are 30% more bytes than llama.cpp reads for those tensors. Since then: 0.95x and 0.89x ([below](#x86-zen-4-decode-at-one-to-four-threads)).

### x86, Zen 4 decode at one to four threads

Three changes for one-token decode on AMD, with the same bytes ([aarch64/DESIGN.md](../aarch64/DESIGN.md#x86-q8_0-decode-rows-on-avx-512-cpus-q8z_rows-huge-pages)): the Q4_K rows (`q4k1v_body`) gather their four rows' bytes with 256-bit inserts and one 512-bit insert instead of three 512-bit ones, which kept Zen 4's shuffle pipes busiest, and prefetch non-temporally; the 8-bit rows (the AVX2 ones, which AMD keeps for one token) prefetch 4 KB farther, non-temporally (`q8z_rows`); and the loader's image gets transparent huge pages (`MADV_HUGEPAGE`) on every CPU. Intel, AVX2-only CPUs and `--kernel avx2` keep the kernels' previous code: on Sapphire Rapids the non-temporal prefetch made decode about 30% slower. Exact logits and text of 24 written tokens are main's on Qwen3-1.7B Q4_K_M, Granite 4.0-H micro Q4_K_M and Qwen3-0.6B Q6_K, `--exact`, `--fast` and `--fast-native` (m7a) or `--fast-prompt` (m7i), at `-t 1, 4, 16`, also with `--kernel avx2` and `--kernel vnni`; exact logits are one hash per model on both machines (Granite `681b7e62b7135d69`, the ARM engine's). `make test-q8b`, `test-q4kv`, `test-q8f`, `test-q4kf`, `test-q4`, `test-math`, `test-threads-x86` pass on a Sapphire Rapids development host; the GitHub CI, Worker and Models workflows pass.

What did not help, measured on the m7a: the VNNI 1-token Q8_0 kernel (`q8v_range`, `--kernel vnni`) is much slower there than the AVX2 rows (Qwen3-1.7B at one thread 12.7 against 17.6 tok/s, also with huge pages), so AMD keeps the AVX2 rows; activation codes kept repeated in four lanes for the Q4_K rows, and masked broadcast loads in place of the inserts, measured slower or no better. Exact mode's 8-bit rows from Q6_K cannot be read from the 6-bit codes with the same bytes at less cost: each block's 8-bit codes are a rounding of the 6-bit ones with a scale of their own, so rebuilding them costs more per token than the bytes saved.

m7a.4xlarge (EPYC 9R14), main (a6bb5e2) / this, `--exact`, median of 3 interleaved rounds, decode tok/s, 64 tokens after a one-sentence prompt:

| model | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B Q4_K_M | 18.0 / 20.4 | 34.3 / 38.6 | 50.8 / 53.7 | 52.9 / 53.4 | 53.7 / 53.9 |
| Granite 4.0-H micro Q4_K_M | 9.2 / 10.1 | 16.3 / 18.7 | 27.4 / 29.3 | 30.6 / 31.3 | 31.9 / 30.9 |

A second set at 1, 4 and 16 threads with the final commits: Qwen3-1.7B 18.1 / 20.8, 51.1 / 53.8, 53.9 / 54.7; Granite 9.1 / 9.8, 27.1 / 29.1, 30.5 / 32.3 (the 16-thread Granite rows move by 3 to 5% from run to run here).

m7i.4xlarge (Xeon Platinum 8488C), main / this, the same way: Qwen3-1.7B 9.63 / 9.72, 18.98 / 19.13, 36.95 / 37.32, 69.31 / 69.39, 75.53 / 76.07; Granite 5.66 / 5.72, 11.12 / 11.24, 21.43 / 21.64, 39.67 / 40.08, 42.25 / 42.94 (1, 2, 4, 8, 16 threads): huge pages only, 0.1 to 1.6% faster.

Against llama.cpp b12855 on the same m7a, `scripts/bench/reproduce.sh` (prompt 513 tokens, decode 64), median of 3, TIE / llama.cpp:

| model | threads | prompt exact | decode exact | prompt fast | decode fast |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B Q4_K_M | 1 | 76.5 / 51.4 | 20.3 / 21.4 | 81.3 / 52.2 | 20.5 / 21.5 |
| Qwen3-1.7B Q4_K_M | 8 | 528 / 350 | 48.2 / 50.9 | 571 / 356 | 54.2 / 56.4 |
| Qwen3-1.7B Q4_K_M | 16 | 973 / 646 | 53.9 / 50.1 | 1092 / 661 | 49.9 / 56.9 |
| Granite 4.0-H micro Q4_K_M | 1 | 35.2 / 24.0 | 9.8 / 11.0 | 38.0 / 24.0 | 9.9 / 11.1 |
| Granite 4.0-H micro Q4_K_M | 8 | 248 / 160 | 27.9 / 29.7 | 273 / 162 | 31.2 / 29.9 |
| Granite 4.0-H micro Q4_K_M | 16 | 446 / 277 | 31.9 / 30.1 | 489 / 280 | 32.1 / 30.7 |

The A/A spread was 0.2 to 2.9% but on three rows: Granite 8 threads exact 9.8%, Granite 16 threads 6.8% / 5.4%, Qwen3-1.7B 16 threads fast 9.3%; this instance was noisier at 8 and 16 threads than the one above. TIE wrote the same text at every thread count and round. At one thread Zen 4 is now 0.95x llama.cpp on Qwen3-1.7B (0.80x before) and 0.89x on Granite micro (0.74x). What is left: exact mode reads the 6-bit tensors as 8-bit rows, 1,270 MB per Qwen3-1.7B token against llama.cpp's 1,101 MB; Granite micro's Q4_K rows, 1,489 MB of its 2,066, are still the slower kernel per byte (perf over a whole 128-token run at one thread: Q4_K rows 46% of the samples, 8-bit rows 19%, the Mamba-2 scan 6%, most of the rest loading). Not measured: llama.cpp on the m7i in this round (a Spot interruption ended that run); the Q4_K changes are off on Intel, so the earlier m7i rows above stand.

### x86, Q8_0 decode on AMD at 4 threads per CCD

Superseded: the pool now runs these matmuls on every thread ([below](#x86-every-cpu)).

On the c7a.4xlarge (two CCDs, no SMT) a read-bandwidth probe levels off at about 77 GB/s from 2 to 4 threads per CCD, and Qwen3-0.6B Q8_0 decoded slower at 16 threads than at 8. A pool spread over several L3 domains without SMT now runs 1-token Q8_0 matmuls on its first 4 threads of each domain; Q4_K rows, with more work per byte, and attention keep every thread. A pool of one thread per CPU there is now pinned, so the domains' threads are known. Same bytes (Qwen3-0.6B Q8_0, Qwen3-1.7B Q4_K_M and SmolLM2-1.7B Q8_0 logits and text identical at 1, 8, 9 and 16 threads, c7i and c7a); `test-threads-x86`, `test-worker-x86`, `test-gguf-x86` pass on both, `make all` and `test-q8b` on the c7i.

c7a.4xlarge, 16 threads, before / after on the same instance with llama.cpp b12855 interleaved per round, best of 3; 2048: after a prompt of about 2,000 tokens. At 8 threads nothing changes (the cap is 8). Decode tok/s:

| model | context | before | after | llama.cpp |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 0 | 109.6 | 114.5 | 102.7 |
| Qwen3-0.6B Q8_0 | 2048 | 66.0 | 65.8 | 66.7 |
| Qwen3-1.7B Q8_0 | 0 | 40.1 | 40.1 | 38.7 |
| SmolLM2-1.7B Q8_0 | 0 | 39.3 | 40.3 | 39.4 |
| Llama-3.2-1B Q8_0 | 0 | 56.6 | 56.9 | 54.6 |
| Granite-3.1-2B Q8_0 | 2048 | 23.5 | 22.8 | 22.4 |
| Mistral-7B Q4_K_M | 0 | 15.7 | 15.6 | 16.8 |
| Mistral-7B Q4_K_M | 2048 | 13.7 | 13.3 | 14.7 |
| Qwen3-1.7B Q4_K_M | 2048 | 41.1 | 41.8 | 46.6 |

Other points move by 1.5% or less. Raw output: `opt-x86-decode/bg3-20261204-1857`. The c7a still trails llama.cpp on Q4_K_M files: the loader makes their Q6_K tensors, and the Q4_K q and k beside a Q6_K v, 8-bit rows, about 15% more bytes per token than the file (Qwen3-1.7B Q4_K_M), on a machine where both engines decode at the memory ceiling. After 2,048 tokens the float32 KV cache adds twice llama.cpp's bytes.

### x86, Qwen3-14B and Qwen3-32B Q4_K_M

Qwen's own `Qwen3-14B-Q4_K_M.gguf` (9,001,752,960 bytes) and `Qwen3-32B-Q4_K_M.gguf` (19,762,149,024 bytes) keep `token_embd` in Q4_K, with an untied `output.weight`. The x86 loader refused them; the embedding now becomes Q8_0 rows, as on ARM64 (it is only looked up). `--exact` logits and text of both files on x86 (c7i) equal the ARM64 engine's (c7g). Resident size 10.75 GB (14B) and 22.3 GB (32B), load 25 and 48 s.

Decode tok/s, this engine / llama.cpp b12855 interleaved, best of 2, `-n 32 -c 4096`, after "Hi" and after about 2,000 tokens; llama.cpp the faster of flash attention off and on:

| model | instance | threads | empty | after 2,000 |
|---|---|---:|---:|---:|
| Qwen3-14B | c7i.4xlarge | 16 | 9.8 / 7.9 (1.24×) | 8.5 / 7.0 (1.23×) |
| Qwen3-14B | c7i.8xlarge | 16 | 15.5 / 11.9 (1.29×) | 13.9 / 10.8 (1.29×) |
| Qwen3-14B | c7i.8xlarge | 32 | 17.4 / 12.9 (1.35×) | 14.4 / 11.6 (1.24×) |
| Qwen3-14B | c7i.16xlarge | 32 | 21.4 / 16.5 (1.30×) | 19.2 / 14.9 (1.29×) |
| Qwen3-14B | c7i.16xlarge | 64 | 21.7 / 16.7 (1.30×) | 10.3 / 15.2 (0.68×) |
| Qwen3-14B | c7a.4xlarge | 16 | 7.8 / 8.6 (0.91×) | 7.2 / 8.0 (0.91×) |
| Qwen3-14B | c7a.16xlarge | 16 | 22.7 / 24.7 (0.92×) | 19.8 / 19.3 (1.03×) |
| Qwen3-14B | c7a.16xlarge | 32 | 26.6 / 27.5 (0.97×) | 23.7 / 22.9 (1.03×) |
| Qwen3-14B | c7a.16xlarge | 64 | 26.6 / 27.7 (0.96×) | 22.7 / 24.1 (0.94×) |
| Qwen3-32B | c7i.4xlarge | 16 | 4.4 / 3.6 (1.23×) | 4.0 / 3.1 (1.27×) |
| Qwen3-32B | c7i.8xlarge | 16 | 6.8 / 5.4 (1.27×) | 6.3 / 4.9 (1.28×) |
| Qwen3-32B | c7i.8xlarge | 32 | 7.2 / 5.9 (1.23×) | 6.8 / 5.3 (1.30×) |
| Qwen3-32B | c7i.16xlarge | 32 | 9.6 / 7.6 (1.26×) | 8.8 / 6.7 (1.30×) |
| Qwen3-32B | c7i.16xlarge | 64 | 9.7 / 7.8 (1.25×) | 8.4 / 6.8 (1.25×) |
| Qwen3-32B | c7a.4xlarge | 16 | 3.5 / 3.9 (0.90×) | 3.3 / 3.5 (0.93×) |
| Qwen3-32B | c7a.16xlarge | 32 | 12.1 / 12.7 (0.95×) | 11.2 / 10.4 (1.07×) |
| Qwen3-32B | c7a.16xlarge | 64 | 12.2 / 12.9 (0.95×) | 9.8 / 11.2 (0.88×) |

Decode of these files is bound by memory bandwidth: 17.4 tok/s on the c7i.8xlarge reads about 180 GB/s, the instance's measured ceiling (173 GB/s with a plain read probe). Qwen3-14B is usable (10 tok/s and up) from the c7i.8xlarge and good (20 and up) on the c7i.16xlarge at 32 threads and on the c7a.16xlarge; Qwen3-32B is usable on the c7a.16xlarge and just below 10 tok/s on the c7i.16xlarge. The 64-thread rows after 2,000 tokens were run before the thread-pool fix [below](#x86-the-thread-pool-after-a-long-prompt): on the c7i.16xlarge Qwen3-14B then ran at half the speed of 32 threads; after the fix it ran 17.5 to 17.8 tok/s there (19.1 at 32 threads, another instance). The automatic thread count on these machines was then 32; it is now 64. Raw output: `opt-x86-decode/bg2-20261204-1851` (c7i.4xlarge), `fin-20261204-1929` (c7i.4xlarge at 8 threads, c7i.8xlarge, c7a.4xlarge Qwen3-32B), `big-20261204-1950` (16xlarge), `bg3-20261204-1857` (c7a.4xlarge).

### x86, the thread pool after a long prompt

The pool's workers spin between jobs, and fall back to sleeping on a futex for every job (the contended mode) when another process holds their CPUs. The switch was made after 8 jobs in which a worker had not started by the time the caller's wait ran out, counted over the whole run, and it was never undone. A worker misses a job now and then on an idle machine too (a daemon on its CPU, a slow wake-up), so long runs latched it by chance: decode after a 2,000-token prompt on the c7i.16xlarge ran at 0.2 to 0.6 of its speed in some runs and not others, at any thread count. Now 8 misses must fall within 64 jobs, and a latched pool tries spinning again 16,384 jobs later (so a long-lived worker process can recover). Same bytes (Qwen3-0.6B Q8_0 logits and text identical at 1, 16 and 64 threads on both machines); `test-threads-x86`, `test-worker-x86`, `test-slots-x86` pass on both. With half the CPUs held by busy loops, the pool still moves to the contended mode (the same speed as before the change).

c7i.16xlarge (32 cores, 64 vCPU) and c7a.16xlarge (64 cores), fork main c09e4f0 before / after, Qwen3-0.6B Q8_0, decode after about 2,000 tokens, 4 rounds on the same instance (lowest to highest), tok/s:

| machine | threads | before | after |
|---|---:|---:|---:|
| c7i.16xlarge | 16 | 70.1 to 125.1 | 124.9 to 125.0 |
| c7i.16xlarge | 32 | 56.1 to 79.1 | 167.9 to 168.3 |
| c7i.16xlarge | 48 | 31.7 to 56.3 | 153.5 to 155.2 |
| c7i.16xlarge | 64 | 28.6 to 157.3 | 156.1 to 157.0 |
| c7a.16xlarge | 64 | 89.1 to 89.9 | 151.0 to 155.6 |

Qwen3-14B Q4_K_M after 2,000 tokens, 64 threads, c7i.16xlarge: 10.5 and 17.7 before, 17.5 and 17.8 after. Unchanged: decode with an empty context, the c7a.16xlarge at 16 to 48 threads and Qwen3-14B there. Raw output: `opt-x86-decode/lt-20261204-2034`.

### x86, AMD: a core per CCD left to the system

Superseded: the loss was the split of attention over the CCDs, not preemption, and every core is used again ([below](#x86-every-cpu)).

On the c7a.16xlarge (64 cores, 8 CCDs) decode after 2,000 tokens fell from 56 threads on: Qwen3-0.6B ran at 185 tok/s with 56, 175 with 60, 158 with 63 and 148 with 64. The loss tracks the number of CCDs with every core busy, not the thread count: with no idle core in a CCD, the scheduler, which looks for an idle CPU in the waking task's own L3 domain, runs the system's periodic tasks on the pool's cores, and a preempted thread holds up the job. Spin loops with `pause` pinned to the other CCDs barely slowed a pool on four CCDs (99 to 101 tok/s, 95 to 99 with them; loops without `pause` cost 18%); unpinned ones sharing its CCDs cost 25%. A pool of one thread per CPU on several L3 domains without SMT now has one thread less per domain (`-t 64` on the c7a.16xlarge runs 56 threads, the automatic count on the c7a.4xlarge 14 of 16), pinned 7 per CCD. Intel (SMT, one L3) and pools smaller than the CPU count are unchanged. Same bytes (Qwen3-0.6B Q8_0 and Qwen3-1.7B Q4_K_M logits and text identical at 1 thread, the automatic count and every CPU, c7a.4xlarge, c7a.16xlarge, c7i.4xlarge); `test-threads-x86`, `test-worker-x86`, `test-slots-x86`, `test-gguf-x86` pass on all three, `test-server-x86` on the c7a.4xlarge.

Fork main 6307814 before / after on the same instance, interleaved, best of 2 (c7a.4xlarge) or 3 (c7a.16xlarge); 2048: after a prompt of about 2,000 tokens. Decode tok/s:

| machine | threads | model | context | before | after |
|---|---|---|---:|---:|---:|
| c7a.16xlarge | `-t 64` | Qwen3-0.6B Q8_0 | 2048 | 161.3 | 202.1 |
| c7a.16xlarge | `-t 64` | Qwen3-1.7B Q4_K_M | 2048 | 109.8 | 128.4 |
| c7a.16xlarge | `-t 64` | Mistral-7B Q4_K_M | 2048 | 35.7 | 39.8 |
| c7a.4xlarge | automatic | Qwen3-0.6B Q8_0 | 2048 | 61.5 | 62.6 |
| c7a.4xlarge | automatic | Qwen3-1.7B Q4_K_M | 2048 | 39.7 | 40.1 |
| c7a.4xlarge | automatic | Mistral-7B Q4_K_M | 2048 | 13.0 | 13.2 |

With an empty context nothing moves by more than 1% (Mistral-7B on the c7a.4xlarge 15.1 to 15.0), and the c7i.4xlarge is unchanged. Raw output: `opt-x86-decode/lt2-20261204-2046`, `lt4-20261204-2104`, `lt5-20261204-2110`, `lt6-20261204-2123`.

### x86, every CPU

An engine runs in a container or a VM of its own, so the automatic thread count is now every usable CPU, up to 64, on both engines and in the server (it was at most 32, upstream's cap), and the x86 pool leaves no core idle: the core per CCD that a pool of every CPU left free on AMD ([above](#x86-amd-a-core-per-ccd-left-to-the-system)) and the cap of 4 threads per CCD on Q8_0 matmuls ([above](#x86-q8_0-decode-on-amd-at-4-threads-per-ccd)) are gone.

The loss they worked around was the split of attention. A decode attention job has few items (a pair of query heads and 512 positions each: 40 for Qwen3-0.6B after 2,000 tokens), and the pool gave thread t the items [ceil(P[t]M/W), ceil(P[t+1]M/W)), with the prefix sums P in thread order, while the placement put thread t on CCD t mod 8. At 64 threads the non-empty shares fell on threads 0, 1, 3, 4 and 6 mod 8: five CCDs read the whole cache and three none, and attention took 1.58 times its time at 48 threads (519 against 329 million cycles; the matmuls were level). On the c7a.4xlarge the 16 threads split the items 24 / 16 between the two CCDs.

The pool now:
- ranks the threads L3 domain by domain and core by core, and gives each a range of the job by weight in rank order, so each domain gets one contiguous part and a job with fewer items than threads has a thread per core before any core gets two;
- has each thread take its range in 4 chunks from a word in its own cache line (generation and next row), then what is left in the ranges of its own domain; on a pool over several domains 4 ranks share one range, so 4 cores of a CCD read one region of the weights (c7a.16xlarge, Qwen3-1.7B Q4_K_M: 184 against 176 tok/s empty, 135 against 128 after 2,000 tokens);
- ends a job when the rows the threads report add up to its rows, not when every thread has reported: a thread that is preempted, or has not seen the job, holds up at most the chunk it is running, and a caller still waiting after twice its own time takes what is left anywhere. After each claim a thread checks that the job descriptor is still its job's;
- pins a pool of one thread per CPU on SMT too, and on SMT runs an attention job with fewer items than threads on the first thread of each core: two items on the two threads of a core ran slower than one after the other (c7i.16xlarge, Qwen3-0.6B after 2,000 tokens: 170 against 153 tok/s), while with at least as many items as threads both threads gain (c7i.4xlarge: 83 against 76).

llama.cpp b12855, for comparison, gives each thread one equal slice of a decode matmul when there are fewer than 4 chunks of 64 rows per thread (most matrices of these models) and claims 64-row chunks from one counter otherwise; every thread walks the whole graph and meets the others at a counting barrier after each op. It is not pinned and does not know the CCDs.

Fork main 79764d4 before / after on the same instance, 3 interleaved rounds, median, decode tok/s; 2048: after a prompt of about 2,000 tokens; llama.cpp `llama-bench` at the same thread count, the faster of flash attention off and on. Main runs 56 threads for `-t 64` on the c7a.16xlarge and 14 automatically on the c7a.4xlarge; its automatic count on the 16xlarge machines is 32.

| machine | threads (after) | model | context | before | after | llama.cpp |
|---|---|---|---:|---:|---:|---:|
| c7a.16xlarge | `-t 64` (64) | Qwen3-0.6B Q8_0 | 0 | 344.2 | 378.3 | 227.6 |
| c7a.16xlarge | `-t 64` (64) | Qwen3-0.6B Q8_0 | 2048 | 193.7 | 212.8 | 159.9 |
| c7a.16xlarge | `-t 64` (64) | Qwen3-1.7B Q4_K_M | 0 | 174.1 | 184.1 | 142.8 |
| c7a.16xlarge | `-t 64` (64) | Qwen3-1.7B Q4_K_M | 2048 | 122.4 | 134.2 | 103.7 |
| c7a.16xlarge | `-t 64` (64) | Mistral-7B Q4_K_M | 0 | 50.0 | 52.1 | 51.2 |
| c7a.16xlarge | `-t 64` (64) | Mistral-7B Q4_K_M | 2048 | 39.2 | 44.8 | 43.3 |
| c7a.4xlarge | automatic (16) | Qwen3-0.6B Q8_0 | 0 | 112.5 | 108.3 | 102.0 |
| c7a.4xlarge | automatic (16) | Qwen3-0.6B Q8_0 | 2048 | 62.8 | 65.0 | 69.2 |
| c7a.4xlarge | automatic (16) | Qwen3-1.7B Q4_K_M | 0 | 54.8 | 55.5 | 58.8 |
| c7a.4xlarge | automatic (16) | Qwen3-1.7B Q4_K_M | 2048 | 40.3 | 41.5 | 45.1 |
| c7a.4xlarge | automatic (16) | Mistral-7B Q4_K_M | 0 | 15.1 | 15.3 | 16.6 |
| c7a.4xlarge | automatic (16) | Mistral-7B Q4_K_M | 2048 | 13.3 | 13.7 | 14.5 |
| c7i.16xlarge | automatic (64) | Qwen3-0.6B Q8_0 | 0 | 287.1 | 285.2 | 182.0 |
| c7i.16xlarge | automatic (64) | Qwen3-0.6B Q8_0 | 2048 | 166.9 | 169.2 | 138.2 |
| c7i.16xlarge | automatic (64) | Qwen3-1.7B Q4_K_M | 0 | 141.0 | 148.1 | 106.8 |
| c7i.16xlarge | automatic (64) | Qwen3-1.7B Q4_K_M | 2048 | 104.7 | 110.3 | 87.9 |
| c7i.16xlarge | automatic (64) | Mistral-7B Q4_K_M | 0 | 41.1 | 42.4 | 36.1 |
| c7i.16xlarge | automatic (64) | Mistral-7B Q4_K_M | 2048 | 33.2 | 35.3 | 31.7 |
| c7i.4xlarge | automatic (16) | Qwen3-0.6B Q8_0 | 0 | 140.0 | 142.5 | 130.4 |
| c7i.4xlarge | automatic (16) | Qwen3-0.6B Q8_0 | 2048 | 82.4 | 81.5 | 71.7 |
| c7i.4xlarge | automatic (16) | Qwen3-1.7B Q4_K_M | 0 | 68.7 | 68.7 | 55.7 |
| c7i.4xlarge | automatic (16) | Qwen3-1.7B Q4_K_M | 2048 | 51.0 | 50.9 | 41.2 |
| c7i.4xlarge | automatic (16) | Mistral-7B Q4_K_M | 0 | 19.3 | 19.2 | 15.8 |
| c7i.4xlarge | automatic (16) | Mistral-7B Q4_K_M | 2048 | 16.2 | 16.2 | 13.0 |

Every CPU is now the fastest count, or level, on the c7a.16xlarge (after, Qwen3-0.6B: 378.3 / 212.8 at 64, 370.5 / 213.2 at 48, 359.1 / 212.7 at 32; Qwen3-1.7B 184.1 / 134.2, 182.3 / 134.4, 179.7 / 134.1; Mistral-7B 52.1 / 44.8, 51.6 / 44.5, 49.8 / 42.2) and on the c7i machines except Qwen3-0.6B after 2,000 tokens on the c7i.16xlarge (169.2 at 64, 173.5 at 32). The exceptions are listed [below](#where-llamacpp-wins-or-ties-and-other-caveats). Same bytes: Qwen3-0.6B Q8_0, Qwen3-1.7B Q4_K_M and Mistral-7B Q4_K_M logits and text identical before and after at 1 thread, the automatic count, half and all CPUs but one and all CPUs, on all four machines; `test-threads-x86`, `test-worker-x86`, `test-slots-x86`, `test-gguf-x86` pass on all four, `test-server-x86` on the c7a.4xlarge. On Graviton (ARM code unchanged but for the default) Qwen3-0.6B and Qwen3-1.7B text and logits are identical at 1 thread, the automatic count and every CPU on a c8g.4xlarge and a c8g.12xlarge; `test-worker-a64`, `test-slots-a64`, `test-tp-stress-a64` and `test-cpus-a64` pass (`test-cpus-a64` with the 48-thread default on the c8g.12xlarge); `test-gguf-a64` has the same two failures on main. Raw output: `opt-x86-decode/fin2-20261205-0039`, `od1-20261204-2317` to `od7-20261205-0056`.

### ARM, decode ranges per thread

The ARM pool handed out a job's rows from one shared word: every thread, the caller too, took 16-row chunks with `casal` and added the rows it ran with `ldaddal` on the same cache line, which the caller polled. On a c8g.12xlarge (48 cores, now the automatic count) Qwen3-0.6B Q8_0 decoded at 332 tok/s with 48 threads against 372 with 32. One static slice per thread (llama.cpp's split for these matrices) ran at 487 with 32 threads but 331 with 48: a few threads come late and nobody takes their rows.

The pool now does what the x86 pool does ([x86, every CPU](#x86-every-cpu)), without the topology a Graviton does not have: each thread owns the slice `[ceil(tM/N), ceil((t+1)M/N))`, takes it in 4 chunks from a word in its own cache line, then what is left in the next 7 threads' slices, and the job ends when the rows the threads report add up to M. A matmul's slices and chunks are cut at multiples of 4 rows, the row group of the interleaved weight copies, whose kernels read a whole group for any of its rows. The workers wait for a job without `isb` in the poll (3 to 7% at 48 threads). Same bytes: Qwen3-0.6B Q8_0 and Qwen3-1.7B Q4_K_M logits and text identical to main at 1 thread, the automatic count, half and all CPUs on a c6g, c7g and c8g `.4xlarge` and a c8g.12xlarge; `test-tp-stress-a64-all`, `test-worker-a64`, `test-cpus-a64` and `test-slots-a64` pass on all four, `test-server` on the c7g.4xlarge and c8g.12xlarge; `test-gguf-a64` has the same two failures as main.

c8g.12xlarge, fork main 54719cc before / after on the same instance, 3 interleaved rounds, median, decode tok/s; 2048: after a prompt of about 2,000 tokens; llama.cpp b12855 `llama-bench` at the same thread count, the faster of flash attention off and on (Qwen3-32B: 2 rounds):

| model | context | before 32 | before 48 | after 24 | after 32 | after 40 | after 48 | llama.cpp 32 | llama.cpp 48 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 0 | 371.9 | 331.5 | 429.1 | 487.5 | 499.3 | 464.0 | 290.1 | 251.2 |
| Qwen3-0.6B Q8_0 | 2048 | 282.1 | 252.1 | 253.2 | 335.1 | 337.7 | 325.0 | 165.4 | 173.8 |
| Qwen3-0.6B Q4_K_M | 0 | 412.7 | 354.8 | 491.9 | 553.6 | 580.1 | 573.8 | 321.2 | 281.9 |
| Qwen3-0.6B Q4_K_M | 2048 | 295.2 | 273.9 | 273.9 | 364.4 | 374.9 | 377.3 | 175.4 | 190.1 |
| Qwen3-1.7B Q8_0 | 0 | 184.6 | 167.6 | 175.2 | 203.9 | 205.1 | 188.4 | 157.7 | 152.6 |
| Qwen3-1.7B Q8_0 | 2048 | 157.3 | 147.0 | 137.1 | 170.0 | 172.6 | 167.9 | 112.9 | 117.8 |
| Qwen3-1.7B Q4_K_M | 0 | 218.1 | 176.4 | 217.1 | 251.5 | 237.4 | 261.8 | 177.4 | 187.7 |
| Qwen3-1.7B Q4_K_M | 2048 | 176.3 | 164.4 | 159.9 | 201.8 | 207.0 | 209.1 | 122.1 | 140.6 |
| Qwen3-32B Q4_K_M | 0 | 13.6 to 17.3 | 14.8 to 15.2 | | 17.7 | | 18.2 | 15.8 | 17.6 |
| Qwen3-32B Q4_K_M | 2048 | 14.7 to 15.0 | 12.5 to 13.5 | | 11.7 to 13.4 | | 16.4 | 11.7 | 12.6 |

At the automatic count (16) on the `.4xlarge` machines, before / after, empty and 2048: c8g Qwen3-0.6B 303.9 / 336.9 and 195.9 / 210.4, Qwen3-1.7B Q4_K_M 154.0 / 160.9 and 120.0 / 125.5, Qwen3-1.7B Q8_0 127.0 / 129.5 and 103.2 / 105.2; c7g 251.0 / 255.3 and 168.0 / 169.7, 130.1 / 134.9 and 103.9 / 105.7, 100.9 / 100.9 and 83.2 / 84.0; c6g 194.3 / 205.2 and 129.0 / 131.7, 99.4 / 102.1 and 77.1 / 80.0, 79.3 / 79.3 and 65.2 / 65.0.

48 threads are now faster than 32 for Q4_K_M files and Qwen3-32B, and still 1 to 8% slower for the small Q8_0 files. That is not the pool: a 48-thread pool whose 1-token matmuls ran on its first 32 threads only (an experiment, not kept) decoded Qwen3-0.6B Q8_0 at 478 to 489 tok/s, the 32-thread speed, with all 48 threads still meeting at every job. 48 threads reading at once get less from memory than 32 here (a read probe peaks at 24 threads, 370 GB/s, and stays at 316 to 333 GB/s from 32 to 48), and the timing build (`A64_TP_PROF=1`) shows each thread taking as long per job at 48 as at 32 with two thirds of the rows. Also tried and dropped: pinned threads (level), groups of 2 to 4 threads sharing one slice (slower), 1, 2 and 8 chunks per slice, steal windows of 4 and 64. Raw output: `arm-pool/ap1-20261205-0705` to `ap7-20261205-0807`, `vf1-20261205-0812`.

## Where llama.cpp wins or ties, and other caveats

- Every model family against llama.cpp b12855 on main 77d39a0 (run `gapsweep/gs-20261205-1058`): Qwen3 0.6B / 1.7B / 8B (Q8_0 and Q4_K_M), Qwen3.5-2B (Q8_0 and Q4_K_M), Mistral-7B Q4_K_M, Phi-4-mini, SmolLM2-1.7B, Granite 3.1 2B and 8B, Llama 3.2 1B, Qwen2.5-0.5B; the images' mode and `--exact`; prompts of 512 and 2,048 tokens, decode empty and after 2,048; 8 and 16 threads; c7i, c7a, c8g, c7g and c6g .4xlarge; interleaved rounds, median of 3, llama.cpp the faster of `-fa 0` and `-fa 1` with its default 16-bit cache (built as it builds by default, with OpenMP). 70 of 1,248 points were behind. Since then: Graviton2 `--fast` prompts (19 points, 0.90 to 0.99x; the 15 measured again are 0.98 to 1.07x, [above](#graviton2-prompt-attention-over-the-16-bit-cache-each-block-widened-once)), and c7i Qwen3.5-2B Q8_0 decode (8 points, 0.90 to 0.997x) is 0.98 to 1.13x ([above](#x86-qwen35-decode-the-deltanet-step-on-the-thread-pool)). Still behind:
  - c7a decode of Q4_K_M files (Qwen3 0.6B, 1.7B and 8B, Mistral-7B, Qwen3.5-2B; 29 points): 0.87 to 0.996x, from the 8-bit rows the loader makes of their 5- and 6-bit tensors. At one thread on Zen 4 (m7a) the gap is wider, 0.95x for Qwen3-1.7B Q4_K_M and 0.89x for Granite 4.0-H micro Q4_K_M ([above](#x86-zen-4-decode-at-one-to-four-threads)).
  - `--exact` decode after 2,048 tokens (c7a Qwen3-0.6B, 1.7B and 8B, Phi-4-mini, SmolLM2-1.7B; c7i SmolLM2 at 8 threads): 0.97 to 0.999x. Exact mode keeps a float32 cache, twice llama.cpp's bytes per position.
  - Decode with an empty context at 8 threads, 0.97 to 0.995x: c7i Qwen3-0.6B (both modes), Qwen3-1.7B `--exact`, SmolLM2-1.7B; c8g SmolLM2-1.7B `--exact`; c7g Phi-4-mini and Qwen3-8B Q8_0 `--exact` (Qwen3-8B 19.4 against 20.0 tok/s; `--fast` 20.4). The engine's decode rows here are the average of 64 tokens after one, llama.cpp's of 32 from an empty cache.
  - Graviton2 `--fast` at 8 threads and 2,048 tokens: Qwen2.5-0.5B 0.98x, SmolLM2-1.7B, Llama-3.2-1B and Granite 3.1 2B 0.99x; Granite 3.1 8B and Qwen3-8B (0.97 to 0.99x before the widening) not measured again.
  - c7i Qwen3.5-2B Q8_0 at 8 threads after 2,048 tokens: 0.98 to 0.99x (its attention layers keep a float32 cache).
- In the Q4 sweeps: Qwen3-4B with Q8_0 on Graviton5 at every thread count from 8 up when llama.cpp is interleaved, and a few 4-bit points, all listed [above](#graviton5-with-llamacpp-interleaved).
- Two one-thread points on Graviton, about 1% (above). One-thread results differ by a few percent between instances of the same type, so treat one thread as a tie.
- Qwen3-32B writing on a 48-vCPU Graviton4 (c8g.12xlarge) from 44 threads: 0.95 to 0.99× with Q4_K_M, 0.99× with Q8_0 at 48; best thread count against best, 0.99× ([above](#qwen3-14b-and-32b-with-q4_k_m-and-qwen3-32b-on-48-vcpus)). The engine reads about 9% more bytes per token on that file.
- x86 from 8 threads up is a tie on all three models (the x86 engine is upstream's, with a worker mode added).
- AMD (c7a) decode of Q4_K_M files: Mistral-7B, Qwen3-1.7B and Qwen3-14B, mostly at 0.90 to 0.98 of llama.cpp, from the 8-bit rows the loader makes of their 6-bit tensors ([above](#x86-q8_0-decode-on-amd-at-4-threads-per-ccd)).
- The c7i.16xlarge with 64 threads (both hardware threads of every core, now the automatic count) decodes Qwen3-0.6B after 2,000 tokens at 0.98 of 32 threads (169.2 against 173.5 tok/s); Qwen3-1.7B Q4_K_M and Mistral-7B are faster at 64 ([above](#x86-every-cpu)).
- Qwen3-0.6B Q8_0 with an empty context on the c7a.4xlarge: 108.3 tok/s at 16 threads against 113.3 at 8. Decode there is bound by memory bandwidth (a read probe levels off at about 77 GB/s from 2 to 4 threads per CCD) and more streams only add contention; llama.cpp: 102.0 at 16.
- Graviton4 c8g.12xlarge (48 vCPU), where the automatic count is 48: Qwen3-0.6B and Qwen3-1.7B Q8_0 decode 1 to 8% slower at 48 than at 32 (Qwen3-0.6B 464 against 488 tok/s empty, 325 against 335 after 2,000 tokens) because 48 threads reading at once get less from memory than 32 there; Q4_K_M files and Qwen3-32B are faster at 48 ([above](#arm-decode-ranges-per-thread)).
- Gemma 4 ([above](#gemma-4-12b-and-31b)): on Sapphire Rapids llama.cpp's `pp512` is 1.09x the engine's 841-token prompt with the 4-bit 12B file (131.2 against 120.6 tok/s at 16 threads); at the same length the engine is level (120.6 against 118.9) and at 8 threads, its best count, 1.31x (124.2 against 95.1). llama.cpp's AMX kernel for Q4_K multiplies the raw 4-bit codes, one tile operation per 32 weights, and scales each sub-block's integer results afterwards; the engine's `q4kfa` multiplies scale times code split into a low and a high byte, two tile operations per 64 weights. Both give the same integers (each sub-block total is at most 32 x 15 x 127 = 60,960 in size and times its scale, at most 63, the super-block sum stays under 2^31), so the engine could take llama.cpp's scheme without changing a byte, but not run faster with it: a tile multiply costs the same at 32 and 64 bytes of depth (6.4 ns each on the development Sapphire Rapids), so both schemes take 8 per 256 weights per 16 x 16 block, and llama.cpp's then stores 8 result tiles and multiplies each lane by its scale per sub-block where `q4kfa` stores 2 and adds. On the AVX2-only runner (AMD EPYC 7763) the AVX2 fast mode (`q4kf2`, llama.cpp's `vpmaddubsw` scheme with the bytes of `q4kf`) reads prompts at 1.19 to 1.25x llama.cpp's speed and writes at 1.01 to 1.03x at the same depth ([above](#gemma-4-12b-and-31b)); exact mode stays at 0.73x and 0.93x there, since its Q4_K kernel rounds inputs per 32 values and scales each block in float to keep the ARM64 engine's bytes.
- The M5 numbers come from a Linux VM on a laptop with other work running. Treat them as indicative. Qwen3-4B there swung by up to 2x between rounds; its row is the median of 3.
- llama.cpp was built without OpenMP. It also degrades badly when given more threads than cores (0.13 tok/s with 12 threads on 8 cores); that case is not in the tables.
- llama.cpp built without SVE, and without SVE and i8mm, is as fast as its native build.
- One instance per type. Repeatability across days and across instances of the same type is not tested.

One-thread speed on ARM rests on the layout of the interleaved weight copy: it stores each block's scales right after its weights, so the kernel reads one memory stream. The layout and its measurements are in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Interleaved repack".
