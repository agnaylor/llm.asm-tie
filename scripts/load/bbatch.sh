#!/bin/bash
# bbatch.sh -- batched decode on one arm64 machine: this engine's --batch B
# against llama.cpp's llama-batched-bench at the same batch sizes, same GGUF
# file, same prompt length and number of generated tokens.
#
#   WORK=, MODEL=, ENGINE=   as in run.sh (ENGINE: the fast build)
#   BATCHES=     "B ..." (default "1 2 4 8 16")
#   THREADS=     "T ..." (default "15 16")
#   NGEN=        tokens generated per sequence (default 64)
#   ROUNDS=      runs per point, the median is reported (default 3)
set -uo pipefail
: "${WORK:=/var/tmp/load}" "${BATCHES:=1 2 4 8 16}" "${THREADS:=15 16}" "${NGEN:=64}" "${ROUNDS:=3}"
: "${MODEL:?}" "${ENGINE:?}"
SRC=$(cd "$(dirname "$0")/../.." && pwd)
. "$SRC/scripts/quality/defaults.sh"
OUT=$WORK/out; mkdir -p "$OUT"
R=$OUT/results.md
md() { echo "$*" >> "$R"; }
PROMPT="Explain how a CPU cache works in 3 concise sentences."

dnf install -y gcc-c++ cmake git > /dev/null 2>&1
L=$WORK/llama.cpp
git clone --quiet --depth 1 --branch "$LLAMA_TAG" "$LLAMA_REPO" "$L"
cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF > "$OUT/llama-cmake.log" 2>&1
cmake --build "$L/build" --target llama-batched-bench -j "$(nproc)" > "$OUT/llama-build.log" 2>&1
LB=$L/build/bin/llama-batched-bench

# prompt length as the engine sees it (chat template), for llama.cpp's -npp
NPP=$("$ENGINE" -m "$MODEL" -p "$PROMPT" -n 1 --print-tokens 2>&1 >/dev/null | grep PROMPT_TOKENS | cut -d: -f2 | tr ',' '\n' | wc -l)

med() { sort -g | awk '{a[NR]=$1} END { print a[int((NR + 1) / 2)] }'; }
ours() { # T B -> decode tok/s, all sequences together
	local T=$1 B=$2 i
	for i in $(seq 1 "$ROUNDS"); do
		if [ "$B" = 1 ]; then
			"$ENGINE" -m "$MODEL" -p "$PROMPT" -n "$NGEN" -t "$T" -c 512 --kernel il8mmla 2>&1 >/dev/null |
				sed -n 's/.*decode : .*(\([0-9.]*\) tok\/s.*/\1/p'
		else
			"$ENGINE" -m "$MODEL" -p "$PROMPT" -n "$NGEN" -t "$T" -c 512 --kernel il8mmla --batch "$B" 2>&1 >/dev/null |
				sed -n 's/.*batch .*(\([0-9.]*\) tok\/s.*/\1/p'
		fi
	done | med
}
llama() { # T -> one line per B: "B S_TG"
	"$LB" -m "$MODEL" -c 4096 -b 2048 -ub 512 -npp "$NPP" -ntg "$NGEN" -npl "$(echo $BATCHES | tr ' ' ',')" -t "$T" 2>/dev/null | tee -a "$OUT/llama-raw-t$T.txt" |
		awk -F'|' '/^\|[ ]*[0-9]/ { gsub(/ /, ""); print $4, $9 }'
}

md "# Batched decode against llama.cpp"
md ""
md "- machine: $(uname -m), $(nproc) CPUs ${META:-}"
md "- model: $(basename "$MODEL"); prompt $NPP tokens, $NGEN generated per sequence; median of $ROUNDS runs"
md "- this engine: fast build, il8mmla, --batch B (B = 1: the ordinary single-sequence path); llama.cpp $LLAMA_TAG llama-batched-bench, S_TG column (generation throughput of all sequences)"
md ""
for T in $THREADS; do
	for i in $(seq 1 "$ROUNDS"); do llama "$T" > "$OUT/llama-t$T-r$i.txt"; done
done
md "| threads | B | this engine, tok/s | llama.cpp, tok/s | ratio |"
md "|---:|---:|---:|---:|---:|"
for T in $THREADS; do
	for B in $BATCHES; do
		o=$(ours "$T" "$B")
		l=$(cat "$OUT"/llama-t$T-r*.txt | awk -v b="$B" '$1 == b { print $2 }' | med)
		x=$(awk -v o="$o" -v l="$l" 'BEGIN { if (l > 0) printf "%.2f", o / l; else print "-" }')
		md "| $T | $B | $o | $l | $x |"
		echo "T=$T B=$B ours=$o llama=$l x=$x"
	done
done
md ""
md "Raw llama-batched-bench output: llama-raw-t*.txt"
