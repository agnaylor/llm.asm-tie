#!/bin/sh
# run.sh -- what a million requests cost on a running endpoint.
#
# Replays a fixed, versioned workload (corpus/, from gen_corpus.py) against a
# TIE server (container, ECS task, or the bare-metal image) or any other
# OpenAI-compatible endpoint, at the chosen client concurrency, and prints
# requests/s, p50 and p95 latency, and cost per million requests for the
# hourly price given. It launches nothing: start the endpoint first.
#
#   TIE_URL=http://10.0.0.5:8080 TIE_TOKEN=... scripts/econ/run.sh \
#       --workload decide --concurrency 1,4,8 --price-per-hour 0.58
#
# Workloads (one model per server, so one workload per endpoint as a rule):
#   decide  ticket routing: POST /v1/decide, one ticket of about 300 tokens
#           after a one-sentence system message naming its desk, and one
#           question whose options are the desk's 5 to 8 queues.
#           Needs a chat model (Qwen3, Qwen3.5); TIE's container server only
#   embed   POST /v1/embeddings, one chunk of about 512 tokens a request.
#           Needs an embedding model (Qwen3-Embedding-0.6B)
#   chat    the same tickets as a chat completion (system prompt listing the
#           queues, temperature 0, --max-tokens 8): works on any
#           OpenAI-compatible endpoint and on the bare-metal image, so other
#           servers and hosted APIs can be compared on the same tickets
#
# Options (run.sh --help for all):
#   --url URL             base URL without /v1 (env TIE_URL)
#   --token-env NAME      env var with the bearer token (default TIE_TOKEN)
#   --concurrency 1,4,8   clients sending one request after another
#   --requests N          measured requests per workload and concurrency (200)
#   --price-per-hour USD  price of the machine; gives $/M req
#   --price-in, --price-out USD per million tokens: a hosted API's list price
#                         applied to the measured token counts (chat)
#   --model NAME          model field (hosted APIs need it)
#   --extra-body JSON     merged into chat requests, e.g. '{"think": false}'
#   --json FILE           also write the results as JSON ('-' for stdout)
#
# Output: a table, and the JSON with every setting, the corpus checksums and
# per-workload results. Accuracy is the share of tickets routed to the queue
# they were written for; the tickets are synthetic, so it compares setups on
# the same input rather than measuring a model's real-world quality.
# Exit status 1 if any request failed.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
command -v "$PY" >/dev/null 2>&1 || { echo "run.sh: needs python3 (3.8 or later)" >&2; exit 2; }
exec "$PY" "$HERE/econ.py" "$@"
