# Reproducing the numbers

Two scripts let anyone check what we publish on their own machine: `scripts/bench/reproduce.sh` runs TIE and llama.cpp on the same box and the same file, and `scripts/econ/run.sh` measures what a million requests cost on a running TIE (or any OpenAI-compatible) endpoint. Neither starts cloud resources.

## TIE against llama.cpp

```bash
git clone https://github.com/jpr5/llm.asm && cd llm.asm
scripts/bench/reproduce.sh
```

Needs Linux on ARM64 (ARMv8.2-A with dotprod: Graviton2 or newer, Apple silicon in a Linux VM or container) or x86-64 with AVX2, FMA and F16C; `make`, a C and C++ compiler, `cmake`, `git` and `curl` (Debian/Ubuntu: `apt-get install build-essential cmake git curl`, plus `nasm` on x86-64); about 3 GB of disk. The machine should be otherwise idle.

What it does:

1. Fetches llama.cpp release b12855 (the tag is checked against its commit) and the GGUF files from Hugging Face at pinned commits, each checked against its sha256 ([scripts/bench/pins.tsv](../scripts/bench/pins.tsv)).
2. Builds TIE from the checkout (`make inference`) and llama.cpp's `llama-bench` and `llama-completion` with `-DGGML_NATIVE=ON -DGGML_OPENMP=OFF`, both for this CPU.
3. For each model, thread count and round: TIE, then llama.cpp, then TIE again, with the order reversed every other round. Both engines get the same `-t` and the same file.
   - Prompt: TIE reads [prompt.txt](../scripts/bench/prompt.txt) (about 500 tokens with the chat template); `llama-bench -p` reads the same number of tokens (random ids, as `llama-bench` does).
   - Decode: tok/s writing 64 tokens, TIE after a one-sentence request for a long answer, `llama-bench -n 64` from an empty context.
4. Prints the table in the format of [BENCHMARKS.md](BENCHMARKS.md): median of the rounds, TIE / llama.cpp.

Two controls come with every table:

- **A/A.** TIE's second run in each round is the same binary on the same input. How far its median is from the first run's says how much the machine itself moves; differences between the engines smaller than that are noise.
- **Output hashes.** The checksum of TIE's output text for every run. It must be the same at every thread count and in every round, or the script prints a WARNING and exits with status 1. The script also runs `llama-completion` greedily once per thread count and reports how many different texts llama.cpp wrote.

Settings (environment variables):

| Variable | Default | |
|---|---|---|
| `MODELS` | `qwen3-0.6b-q8_0 qwen3-1.7b-q8_0` | names from `pins.tsv`; `qwen3-1.7b-q4_k_m` is also pinned |
| `THREADS` | `1 N/2 N` | N = CPUs online |
| `ROUNDS` | 3 | |
| `NGEN` | 64 | tokens written |
| `MODE` | `server` | TIE's mode: what the server picks on this CPU (`--fast` on ARM64, `--fast-prompt` on Intel with AMX, `--fast-native` on AMD with AVX-512 VNNI, else exact), or `exact`, `fast`, `fast-prompt`, `fast-native` |
| `TIE_ARGS`, `LLAMA_ARGS` | | extra flags, e.g. `LLAMA_ARGS="-fa 1"` |
| `MACHINE` | the CPU model name | label in the table, e.g. `c7g.4xlarge` |
| `WORK`, `OUT` | `build/reproduce`, `WORK/out/<time>` | downloads and builds; results |

`reproduce.sh fetch`, `build` and `run` do one step each. Results go to `OUT/summary.md` (the table), `OUT/runs.csv` (every run) and `OUT/logs/`.

Things to know when comparing:

- llama.cpp runs with its defaults: a 16-bit KV cache (TIE's server modes use one too; `MODE=exact` keeps 32 bits) and its default flash attention setting. Some sections of [BENCHMARKS.md](BENCHMARKS.md) took the faster of `-fa 0` and `-fa 1`; run both with `LLAMA_ARGS` to do the same.
- TIE's prompt is real text through its tokenizer and chat template; `llama-bench`'s is random token ids of the same count. TIE's decode starts after a short prompt, `llama-bench`'s from an empty context.
- Medians of a few rounds on a shared or virtual machine move by more than the A/A column shows on a quiet one. The tables in [BENCHMARKS.md](BENCHMARKS.md) are from dedicated cloud instances.

The table it prints, one row per model and thread count (tok/s, TIE / llama.cpp):

| machine | model | threads | prompt | decode | A/A |
|---|---|---:|---:|---:|---:|
| MACHINE | Qwen3-0.6B Q8_0 | 1 | TIE / llama.cpp | TIE / llama.cpp | A/A % |
| MACHINE | Qwen3-0.6B Q8_0 | N | TIE / llama.cpp | TIE / llama.cpp | A/A % |

followed by one line per model on the output hashes. Run it on a quiet machine; results on a loaded laptop or shared VM are noise-dominated — check the A/A column.

## What a million requests cost

`scripts/econ/run.sh` replays a fixed workload against an endpoint that is already running and prints requests/s, p50 and p95 latency, and the cost of a million requests at the hourly price you give. It starts nothing itself.

```bash
docker run -d -p 8080:8080 -e API_KEY=secret ghcr.io/jpr5/tie:server-qwen3-0.6b-q8_0
TIE_URL=http://localhost:8080 TIE_TOKEN=secret scripts/econ/run.sh \
    --workload decide --concurrency 1,4,8 --price-per-hour 0.58
```

Workloads (a server holds one model, so point each at the endpoint with the right model):

| `--workload` | Request | Model |
|---|---|---|
| `decide` | ticket routing: `POST /v1/decide` with one ticket of about 300 tokens after a one-sentence system message naming its desk, and one question whose options are its desk's 5 to 8 queues | a chat model (Qwen3, Qwen3.5); container server only |
| `embed` | `POST /v1/embeddings`, one document chunk of about 512 tokens | Qwen3-Embedding-0.6B |
| `chat` | the same tickets as a chat completion: a system prompt listing the queues, temperature 0, at most 8 tokens | any OpenAI-compatible endpoint, the bare-metal image included |

The workload is versioned and committed: [scripts/econ/corpus/](../scripts/econ/corpus/), 500 synthetic tickets from four desks (support, IT, HR, an online store) with the queue each was written for, and 200 chunks of internal documents, generated from a fixed seed by `gen_corpus.py` (`gen_corpus.py --check` confirms the committed files). Every run sends the same requests in the same order.

The table it prints, one row per workload and concurrency:

```
workload  conc  ok/req  req/s  p50 ms  p95 ms  prompt tok  accuracy  $/M req
--------  ----  ------  -----  ------  ------  ----------  --------  -------
decide       1   OK/N    R/S      P50     P95      TOKENS       ACC%     COST
decide       4   OK/N    R/S      P50     P95      TOKENS       ACC%     COST
```

Output: a table, and with `--json FILE` the settings, the corpus checksums and every figure. Cost per million requests is the hourly price divided by requests per hour. Accuracy is the share of tickets sent to the queue they were written for; the tickets are synthetic, so it compares setups on the same input and does not measure a model on real tickets.

To compare with a hosted API, run `chat` against it with its list prices per million tokens; the script applies them to the token counts the API reports:

```bash
TIE_URL=https://api.example.com API_TOKEN=... scripts/econ/run.sh --workload chat \
    --token-env API_TOKEN --model MODEL --price-in USD_PER_M_INPUT --price-out USD_PER_M_OUTPUT --requests 100
```

Take the prices from the provider's page on the day you run it. Not counted on either side: engineering time, accuracy differences, network egress.

Options: `--concurrency` (clients, each sending its next request when the last one is answered), `--requests` (measured requests per workload and concurrency, default 200), `--warmup` (unmeasured requests first, default twice the concurrency), `--model`, `--max-tokens`, `--extra-body` (JSON merged into chat requests), `--timeout`, `--label` (free text kept in the JSON). `run.sh --help` lists them all. Python 3.8 or later, standard library only.
