#!/bin/bash
# ctxbench.sh -- one request's decode speed against how much context is
# already in the KV cache: this engine (a prompt of about D tokens, then NGEN
# generated) against llama.cpp's llama-bench (-d D -n NGEN), same GGUF file.
#
#   WORK=, MODEL=, ENGINE=   as in run.sh (ENGINE: the fast build)
#   DEPTHS=      "D ..." (default "0 512 2048 3072")
#   THREADS=     "T ..." (default: the CPU count less one, and the CPU count)
#   NGEN=        tokens generated (default 64)
#   ROUNDS=      runs per point, the median is reported (default 3)
set -uo pipefail
: "${WORK:=/var/tmp/load}" "${DEPTHS:=0 512 2048 3072}" "${THREADS:=$(( $(nproc) - 1 )) $(nproc)}" "${NGEN:=64}" "${ROUNDS:=3}"
: "${MODEL:?}" "${ENGINE:?}"
SRC=$(cd "$(dirname "$0")/../.." && pwd)
. "$SRC/scripts/quality/defaults.sh"
OUT=$WORK/out; mkdir -p "$OUT"
R=$OUT/results.md
md() { echo "$*" >> "$R"; }

L=$WORK/llama.cpp
if [ ! -x "$L/build/bin/llama-bench" ]; then
	dnf install -y gcc-c++ cmake git > /dev/null 2>&1
	[ -d "$L" ] || git clone --quiet --depth 1 --branch "$LLAMA_TAG" "$LLAMA_REPO" "$L"
	cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF > "$OUT/llama-cmake.log" 2>&1
	cmake --build "$L/build" --target llama-bench -j "$(nproc)" > "$OUT/llama-build-bench.log" 2>&1
fi
LB=$L/build/bin/llama-bench

# prompts of about D tokens (raw text, no chat template)
SENT="The quick brown fox jumps over the lazy dog while the engineers measure how long each step of the work takes on the machine. "
prompt() { # D -> text
	local d=$1 n
	[ "$d" = 0 ] && { echo "Hello"; return; }
	n=$(( d / 24 + 1 ))
	for _ in $(seq 1 "$n"); do printf '%s' "$SENT"; done
}
med() { sort -g | awk '{a[NR]=$1} END { print a[int((NR + 1) / 2)] }'; }
ours() { # T D -> "prompt_tokens decode_tok/s"
	local T=$1 D=$2 i p ntok=0 tps
	p=$(prompt "$D")
	for i in $(seq 1 "$ROUNDS"); do
		"$ENGINE" -m "$MODEL" -p "$p" --raw -n "$NGEN" -t "$T" -c 8192 --kernel il8mmla 2> "$OUT/ours-t$T-d$D-r$i.txt" > /dev/null
	done
	ntok=$(sed -n 's/.*prefill: *\([0-9]*\) tok.*/\1/p' "$OUT/ours-t$T-d$D-r1.txt")
	tps=$(cat "$OUT"/ours-t$T-d$D-r*.txt | sed -n 's/.*decode : .*(\([0-9.]*\) tok\/s.*/\1/p' | med)
	echo "${ntok:-?} $tps"
}
pp() { # T D -> our prompt tok/s (prefill line), median over the runs ours() made
	cat "$OUT"/ours-t$1-d$2-r*.txt | sed -n 's/.*prefill: .*(\([0-9.]*\) tok\/s.*/\1/p' | med
}

md "# One request's decode speed against context length"
md ""
md "- machine: $(uname -m), $(nproc) CPUs ${META:-}"
md "- model: $(basename "$MODEL"); $NGEN tokens generated after about D tokens of context; median of $ROUNDS runs"
md "- this engine: fast build, il8mmla, a raw prompt of about D tokens; llama.cpp $LLAMA_TAG llama-bench -p 0 -n $NGEN -d D, the faster of flash attention off and on"
md ""
md "| threads | context | this engine, tok/s | llama.cpp, tok/s | ratio |"
md "|---:|---:|---:|---:|---:|"
for T in $THREADS; do
	"$LB" -m "$MODEL" -p 0 -n "$NGEN" -d "$(echo $DEPTHS | tr ' ' ',')" -fa 0,1 -t "$T" -r "$ROUNDS" -o csv 2>/dev/null > "$OUT/llama-bench-t$T.csv"
	for D in $DEPTHS; do
		read -r ntok o < <(ours "$T" "$D")
		l=$(python3 - "$OUT/llama-bench-t$T.csv" "$D" <<'EOF'
import csv, sys
v = [float(r["avg_ts"]) for r in csv.DictReader(open(sys.argv[1]))
     if r.get("n_depth") == sys.argv[2] and r.get("n_gen") not in (None, "0")]
print("%.2f" % max(v) if v else "")
EOF
)
		x=$(awk -v o="$o" -v l="$l" 'BEGIN { if (l > 0) printf "%.2f", o / l; else print "-" }')
		md "| $T | $D (ours: $ntok) | $o | $l | $x |"
		echo "T=$T D=$D ntok=$ntok ours=$o llama=$l x=$x"
	done
done
md ""
md "## Reading the prompt"
md ""
md "llama.cpp: llama-bench -p N -n 0, the faster of flash attention off and on. This engine: the prefill line of the runs above."
md ""
md "| threads | prompt tokens | this engine, tok/s | llama.cpp, tok/s | ratio |"
md "|---:|---:|---:|---:|---:|"
for T in $THREADS; do
	"$LB" -m "$MODEL" -p "$(echo $DEPTHS | tr ' ' '\n' | grep -v '^0$' | paste -sd,)" -n 0 -fa 0,1 -t "$T" -r "$ROUNDS" -o csv 2>/dev/null > "$OUT/llama-pp-t$T.csv"
	for D in $DEPTHS; do
		[ "$D" = 0 ] && continue
		o=$(pp "$T" "$D")
		l=$(python3 -c 'import csv, sys
v = [float(r["avg_ts"]) for r in csv.DictReader(open(sys.argv[1]))
     if r.get("n_prompt") == sys.argv[2] and r.get("n_gen") == "0"]
print("%.2f" % max(v) if v else "")' "$OUT/llama-pp-t$T.csv" "$D")
		x=$(awk -v o="$o" -v l="$l" 'BEGIN { if (l > 0) printf "%.2f", o / l; else print "-" }')
		md "| $T | $D | $o | $l | $x |"
		echo "pp T=$T D=$D ours=$o llama=$l x=$x"
	done
done
md ""
md "Raw llama-bench output: llama-bench-t*.csv, llama-pp-t*.csv; ours: ours-t*-d*-r*.txt"
