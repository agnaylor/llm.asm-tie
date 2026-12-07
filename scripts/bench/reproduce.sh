#!/bin/sh
# reproduce.sh -- TIE against llama.cpp on this Linux machine, the same GGUF
# file, one command. Documented in docs/REPRODUCE.md.
#
#   scripts/bench/reproduce.sh [all|fetch|build|run]     (default all)
#
# fetch  the pinned llama.cpp release (git tag checked against its commit) and
#        the pinned GGUF files (sha256 checked), from scripts/bench/pins.tsv
# build  TIE from this tree (make inference) and llama.cpp (llama-bench,
#        llama-completion; -DGGML_NATIVE=ON -DGGML_OPENMP=OFF)
# run    for each model, each thread count and each round: TIE, llama.cpp,
#        and TIE again (the A/A control: the same binary twice tells how
#        much the machine itself moves). Prompt reading on the prompt in
#        prompt.txt and llama-bench -p with the same token count; decode
#        writing NGEN tokens. Both engines run with the same -t.
#
# Settings (environment):
#   MODELS    names from pins.tsv (default "qwen3-0.6b-q8_0 qwen3-1.7b-q8_0")
#   THREADS   thread counts (default "1 N/2 N", N = CPUs online)
#   ROUNDS    rounds (default 3)          NGEN  tokens written (default 64)
#   MODE      TIE mode: server (default: what the server picks on this CPU:
#             --fast on ARM, --fast-prompt on Intel with AMX, --fast-native on
#             AMD with AVX-512 VNNI, else exact), exact, fast, fast-prompt,
#             fast-native
#   TIE_ARGS, LLAMA_ARGS  extra flags for asm-llm and llama-bench
#   MACHINE   label for the table (default: the CPU model name)
#   WORK      downloads and builds (default build/reproduce)
#   OUT       results (default WORK/out/<UTC time>)
#   JOBS      build jobs (default: CPUs online)
#
# Output: OUT/summary.md (the table, in the format of docs/BENCHMARKS.md),
# OUT/runs.csv (every run), OUT/logs/. Exit status 1 if a run failed or
# TIE's output text differed between thread counts or rounds.
set -u
# shellcheck disable=SC2046,SC2086  # pins and run results are split into words on purpose

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PINS=$HERE/pins.tsv
MODELS=${MODELS:-"qwen3-0.6b-q8_0 qwen3-1.7b-q8_0"}
NCPU=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
THREADS=${THREADS:-"1 $((NCPU / 2)) $NCPU"}
ROUNDS=${ROUNDS:-3}
NGEN=${NGEN:-64}
MODE=${MODE:-server}
TIE_ARGS=${TIE_ARGS:-}
LLAMA_ARGS=${LLAMA_ARGS:-}
WORK=${WORK:-$REPO/build/reproduce}
OUT=${OUT:-$WORK/out/$(date -u +%Y%m%dT%H%M%SZ)}
JOBS=${JOBS:-$NCPU}
HF=${HF_ENDPOINT:-https://huggingface.co}
DECODE_PROMPT="Write a detailed explanation of how a CPU cache works, with examples."   # long answer: no early end of text
TIE=$REPO/build/asm-llm
LLAMA=$WORK/llama.cpp
LBENCH=$LLAMA/build/bin/llama-bench
LCOMP=$LLAMA/build/bin/llama-completion

die() { echo "reproduce: $*" >&2; exit 1; }
say() { echo "[$(date +%H:%M:%S)] $*"; }
sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
    else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
pin() { awk -F'\t' -v n="$1" '$1 == n { print; exit }' "$PINS"; }
need() {
    miss=
    for t in "$@"; do command -v "$t" >/dev/null 2>&1 || miss="$miss $t"; done
    [ -z "$miss" ] || die "missing tools:$miss (Debian/Ubuntu: apt-get install build-essential cmake git curl$( [ "$(uname -m)" = x86_64 ] && echo ' nasm'))"
}
case $ROUNDS in ''|*[!0-9]*|0) die "ROUNDS must be a positive integer";; esac
case $NGEN in ''|*[!0-9]*|0) die "NGEN must be a positive integer";; esac
[ "$(uname -s)" = Linux ] || die "runs on Linux (the engine is a Linux binary); on a Mac use a Linux VM or container"

fetch() {
    need git curl
    set -- $(pin llama.cpp)
    tag=$2 commit=$3
    if [ ! -d "$LLAMA/.git" ]; then
        say "llama.cpp $tag"
        git -c advice.detachedHead=false clone -q --depth 1 --branch "$tag" https://github.com/ggml-org/llama.cpp "$LLAMA" || die "git clone failed"
    fi
    got=$(git -C "$LLAMA" rev-parse HEAD)
    [ "$got" = "$commit" ] || die "llama.cpp in $LLAMA is at $got, the pin is $tag = $commit (remove $LLAMA to fetch it again)"
    mkdir -p "$WORK/models"
    for m in $MODELS; do
        line=$(pin "$m"); [ -n "$line" ] || die "no model $m in $PINS"
        set -- $line
        repo=$2 rev=$3 file=$4 size=$5 sum=$6 dest=$WORK/models/$4
        if [ -f "$dest" ] && [ "$(wc -c < "$dest" | tr -d ' ')" = "$size" ] && [ "$(sha256_of "$dest")" = "$sum" ]; then
            say "$file: present, sha256 ok"; continue
        fi
        say "$file: downloading $(awk -v b="$size" 'BEGIN { printf "%.0f MB", b / 1e6 }') from $repo at ${rev%"${rev#????????}"}"
        curl -fL --retry 5 --retry-delay 5 -C - -o "$dest.part" "$HF/$repo/resolve/$rev/$file" || die "download of $file failed"
        got=$(sha256_of "$dest.part")
        [ "$got" = "$sum" ] || { rm -f "$dest.part"; die "$file: sha256 $got, expected $sum"; }
        mv "$dest.part" "$dest"
        say "$file: sha256 ok"
    done
}

build() {
    need make cmake cc c++ git
    [ "$(uname -m)" = x86_64 ] && need nasm
    say "TIE: make inference"
    (cd "$REPO" && make -j"$JOBS" inference > "$WORK/build-tie.log" 2>&1) || die "TIE build failed, see $WORK/build-tie.log"
    [ -d "$LLAMA/.git" ] || die "llama.cpp not fetched (run: $0 fetch)"
    say "llama.cpp: cmake (GGML_NATIVE=ON, GGML_OPENMP=OFF)"
    { cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF \
          -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF &&
      cmake --build "$LLAMA/build" -j"$JOBS" --target llama-bench llama-completion; } > "$WORK/build-llama.log" 2>&1 ||
        die "llama.cpp build failed, see $WORK/build-llama.log"
}

mode_flags() {
    case $MODE in
        exact|fast|fast-prompt|fast-native) echo "--$MODE"; return ;;
        server) ;;
        *) die "MODE must be server, exact, fast, fast-prompt or fast-native" ;;
    esac
    case $(uname -m) in
        aarch64|arm64) echo --fast; return ;;
    esac
    fl=$(awk -F': *' '/^flags/ { print " " $2 " "; exit }' /proc/cpuinfo)
    for f in avx512f avx512dq avx512bw avx512vl avx512_vnni; do
        case $fl in *" $f "*) ;; *) echo --exact; return ;; esac
    done
    case $fl in *" amx_int8 "*) case $fl in *" amx_tile "*) echo --fast-prompt; return ;; esac ;; esac
    grep -q AuthenticAMD /proc/cpuinfo && { echo --fast-native; return; }
    echo --exact
}

cpu_model() {
    m=$(awk -F': *' '/^(model name|Model name|Hardware)[ \t]*:/ { print $2; exit }' /proc/cpuinfo 2>/dev/null)
    [ -n "$m" ] || m=$(lscpu 2>/dev/null | awk -F': *' '/^Model name/ { print $2; exit }')
    echo "${m:-$(uname -m)}"
}

# TIE run -> "prompt_tps decode_tps prompt_tokens gen_tokens", stdout kept
tie_run() { # model threads prompt ngen logbase
    # shellcheck disable=SC2086
    "$TIE" -m "$1" $FLAGS $TIE_ARGS -p "$3" -n "$4" -t "$2" > "$5.out" 2> "$5.err"
    rc=$?
    awk -v rc="$rc" '
        /^\[asm-llm\] prefill: / { pn = $3; v = $8; sub(/^\(/, "", v); pt = v }
        /^\[asm-llm\] decode : / { gn = $4; v = $9; sub(/^\(/, "", v); dt = v }
        END { printf "%s %s %s %s %s\n", (pt == "" ? "NA" : pt), (dt == "" ? "NA" : dt), (pn == "" ? "NA" : pn), (gn == "" ? "NA" : gn), rc }' "$5.err"
}

# llama-bench -> "prompt_tps decode_tps rc"
llama_run() { # model threads ptok logbase
    # shellcheck disable=SC2086
    "$LBENCH" -m "$1" -ngl 0 -p "$3" -n "$NGEN" -r 1 -t "$2" -o csv $LLAMA_ARGS > "$4.csv" 2> "$4.err"
    rc=$?
    awk -v rc="$rc" '
        function parse(line,   n, i, c, q, f) {
            n = 0; f = ""; q = 0
            for (i = 1; i <= length(line); i++) {
                c = substr(line, i, 1)
                if (c == "\"") q = !q
                else if (c == "," && !q) { F[++n] = f; f = "" }
                else f = f c
            }
            F[++n] = f; return n
        }
        { sub(/\r$/, "") }
        !hdr { n = parse($0); for (i = 1; i <= n; i++) H[F[i]] = i; hdr = 1; next }
        { parse($0); if (F[H["n_gen"]] + 0 == 0) pp = F[H["avg_ts"]]; else if (F[H["n_prompt"]] + 0 == 0) tg = F[H["avg_ts"]] }
        END { printf "%s %s %s\n", (pp == "" ? "NA" : pp), (tg == "" ? "NA" : tg), rc }' "$4.csv"
}

run() {
    [ -x "$TIE" ] || die "no $TIE (run: $0 build)"
    [ -x "$LBENCH" ] && [ -x "$LCOMP" ] || die "no llama.cpp binaries in $LLAMA/build/bin (run: $0 build)"
    FLAGS=$(mode_flags)
    LONG=$(cat "$HERE/prompt.txt")
    SWEEP=
    for t in $THREADS; do
        case $t in ''|*[!0-9]*|0) continue ;; esac
        [ "$t" -le "$NCPU" ] || continue
        case " $SWEEP " in *" $t "*) ;; *) SWEEP="$SWEEP $t" ;; esac
    done
    SWEEP=${SWEEP# }
    [ -n "$SWEEP" ] || die "no usable thread count in THREADS=$THREADS ($NCPU CPUs)"
    mkdir -p "$OUT/logs"
    RUNS=$OUT/runs.csv
    echo "engine,model,threads,round,prompt_tps,decode_tps,prompt_tokens,gen_tokens,out_cksum,exit" > "$RUNS"
    MACH=${MACHINE:-$(cpu_model)}
    say "machine: $MACH, $NCPU CPUs; TIE flags: ${FLAGS} ${TIE_ARGS}; threads: $SWEEP; rounds: $ROUNDS"
    for m in $MODELS; do
        set -- $(pin "$m"); file=$WORK/models/$4
        [ -f "$file" ] || die "no $file (run: $0 fetch)"
        name=$(echo "${4%.gguf}" | sed 's/-\([^-]*\)$/ \1/')   # Qwen3-0.6B-Q8_0.gguf -> Qwen3-0.6B Q8_0
        set -- $(tie_run "$file" "$NCPU" "$LONG" 1 "$OUT/logs/$m-ptok")
        ptok=$3
        case $ptok in ''|*[!0-9]*) die "$m: no prompt token count from TIE (see $OUT/logs/$m-ptok.err)" ;; esac
        say "$m: prompt.txt is $ptok tokens; llama-bench reads $ptok random tokens"
        r=1
        while [ "$r" -le "$ROUNDS" ]; do
            for t in $SWEEP; do
                if [ $((r % 2)) -eq 1 ]; then order="tie llama tie-aa"; else order="tie-aa llama tie"; fi
                for e in $order; do
                    b=$OUT/logs/$m-$e-t$t-r$r
                    if [ "$e" = llama ]; then
                        set -- $(llama_run "$file" "$t" "$ptok" "$b")
                        echo "llama.cpp,$name,$t,$r,$1,$2,$ptok,$NGEN,,$3" >> "$RUNS"
                    else
                        set -- $(tie_run "$file" "$t" "$LONG" 1 "$b-p")
                        p=$1 prc=$5
                        set -- $(tie_run "$file" "$t" "$DECODE_PROMPT" "$NGEN" "$b-d")
                        ck=$(cksum < "$b-d.out" | cut -d' ' -f1)
                        rc=$5; [ "$prc" = 0 ] || rc=$prc
                        echo "$e,$name,$t,$r,$p,$2,$ptok,$4,$ck,$rc" >> "$RUNS"
                    fi
                    tail -n 1 "$RUNS" | awk -F, '{ printf "  round %s  t=%-3s %-10s prompt %8s  decode %8s tok/s\n", $4, $3, $1, $5, $6 }'
                done
            done
            r=$((r + 1))
        done
        # llama.cpp's own output text at each thread count, greedy
        for t in $SWEEP; do
            "$LCOMP" -m "$file" -p "$DECODE_PROMPT" -n "$NGEN" -t "$t" --temp 0 -no-cnv --no-display-prompt \
                > "$OUT/logs/$m-llama-text-t$t.out" 2> "$OUT/logs/$m-llama-text-t$t.err" < /dev/null
            rc=$?
            echo "llama-text,$name,$t,0,NA,NA,NA,$NGEN,$(cksum < "$OUT/logs/$m-llama-text-t$t.out" | cut -d' ' -f1),$rc" >> "$RUNS"
        done
    done
    summary "$MACH" > "$OUT/summary.md"
    cat "$OUT/summary.md"
    awk -F, 'NR > 1 && $1 != "llama-text" && ($10 != 0 || $6 == "NA") { bad = 1 } END { exit bad }' "$RUNS" || return 1
    grep -q '^WARNING' "$OUT/summary.md" && return 1
    return 0
}

summary() { # machine
    mach=$1
    tiec=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
    set -- $(pin llama.cpp)
    echo "# TIE against llama.cpp, $(date -u +%Y-%m-%d)"
    echo
    echo "Machine: $mach, $NCPU CPUs, $(uname -r). TIE $tiec ($FLAGS${TIE_ARGS:+ $TIE_ARGS}); llama.cpp $2 ($(echo "$3" | cut -c1-7)), \`llama-bench -ngl 0 -r 1${LLAMA_ARGS:+ $LLAMA_ARGS}\`."
    echo "Prompt: tok/s reading prompt.txt, $(awk -F, 'NR > 1 && $7 != "NA" { print $7; exit }' "$RUNS") tokens (TIE), and \`-p\` with the same number of tokens (llama-bench). Decode: tok/s writing $NGEN tokens (TIE after a one-sentence prompt, llama-bench \`-n $NGEN\`). Median of $ROUNDS interleaved rounds, TIE / llama.cpp. A/A: how far TIE's second run in each round (the same binary) is from its first, the larger of prompt and decode; differences smaller than that are noise."
    echo
    echo "| machine | model | threads | prompt | decode | A/A |"
    echo "|---|---|---:|---:|---:|---:|"
    awk -F, -v mach="$mach" '
        function med(key,   n, i, j, t, a) {
            n = split(V[key], a, " ")
            if (n == 0 || V[key] == "") return ""
            for (i = 2; i <= n; i++) { t = a[i] + 0; for (j = i - 1; j >= 1 && a[j] + 0 > t; j--) a[j + 1] = a[j]; a[j + 1] = t }
            return (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2
        }
        function f(x) { return x == "" ? "-" : (x >= 100 ? sprintf("%.0f", x) : sprintf("%.1f", x)) }
        function d(a, b) { return (a == "" || b == "" || a == 0) ? 0 : (a > b ? a - b : b - a) / a * 100 }
        NR > 1 && $1 != "llama-text" {
            if ($5 != "NA") V[$1 SUBSEP $2 SUBSEP $3 SUBSEP "p"] = V[$1 SUBSEP $2 SUBSEP $3 SUBSEP "p"] " " $5
            if ($6 != "NA") V[$1 SUBSEP $2 SUBSEP $3 SUBSEP "d"] = V[$1 SUBSEP $2 SUBSEP $3 SUBSEP "d"] " " $6
            if (!(($2 SUBSEP $3) in seen)) { seen[$2 SUBSEP $3] = 1; order[++n] = $2 SUBSEP $3 }
        }
        END {
            for (i = 1; i <= n; i++) {
                split(order[i], k, SUBSEP); m = k[1]; t = k[2]; name = m
                tp = med("tie" SUBSEP m SUBSEP t SUBSEP "p"); td = med("tie" SUBSEP m SUBSEP t SUBSEP "d")
                ap = med("tie-aa" SUBSEP m SUBSEP t SUBSEP "p"); ad = med("tie-aa" SUBSEP m SUBSEP t SUBSEP "d")
                lp = med("llama.cpp" SUBSEP m SUBSEP t SUBSEP "p"); ld = med("llama.cpp" SUBSEP m SUBSEP t SUBSEP "d")
                aa = d(tp, ap); if (d(td, ad) > aa) aa = d(td, ad)
                printf "| %s | %s | %s | %s / %s | %s / %s | %.1f%% |\n", mach, name, t, f(tp), f(lp), f(td), f(ld), aa
            }
        }' "$RUNS"
    echo
    awk -F, -v ngen="$NGEN" '
        NR > 1 && ($1 == "tie" || $1 == "tie-aa") && $8 != "NA" && $8 + 0 < ngen + 0 { short++ }
        END { if (short) printf "Note: %d TIE run(s) reached the end of the text before %d tokens; their decode tok/s covers fewer tokens.\n", short, ngen }' "$RUNS"
    awk -F, '
        NR > 1 && ($1 == "tie" || $1 == "tie-aa") && $10 == 0 { k = $2; if (!(k in c)) { c[k] = $9; ms[++n] = k } else if (c[k] != $9) bad[k] = 1 }
        NR > 1 && $1 == "llama-text" { L[$2] = L[$2] " " $9; if (!(($2 SUBSEP $9) in u)) { u[$2 SUBSEP $9] = 1; nl[$2]++ } ; lt[$2] = lt[$2] " " $3 }
        END {
            for (i = 1; i <= n; i++) {
                k = ms[i]
                if (k in bad) printf "WARNING: TIE output text differs between thread counts or rounds for %s\n", k
                else printf "Output, %s: TIE wrote the same text at every thread count and round (cksum %s); llama.cpp (llama-completion, greedy) wrote %s at threads%s.\n", k, c[k], (nl[k] == 1 ? "the same text" : nl[k] " different texts"), lt[k]
            }
        }' "$RUNS"
    echo
    echo "Files: runs.csv, logs/. Not representative unless the machine was otherwise idle."
}

STEP=${1:-all}
mkdir -p "$WORK"
case $STEP in
    fetch) fetch ;;
    build) build ;;
    run) run ;;
    all) fetch && build && run ;;
    *) die "usage: $0 [all|fetch|build|run]" ;;
esac
