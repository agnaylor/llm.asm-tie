#!/bin/sh
# test_a64_native.sh -- run every AArch64 test suite natively on an aarch64
# host from a golden tarball made on x86 (make golden-pack), without
# recording anything. Called by `make test-a64-native GOLDEN=<tarball>`.
#
#   scripts/test_a64_native.sh <tarball> [suite ...]
#
# Unpacks the tarball into build/golden-native/ (once per tarball checksum),
# then runs each suite as `make <target> A64_PREFIX= A64_RUN=` with the
# unpacked kernel goldens, e2e recordings and models (the q35-* suites: the
# Qwen3.5 recordings and .asmbin v3 models), and prints one line per
# suite: PASS, FAIL (log path) or SKIP (reason). Exit status 1 if any suite
# failed. Logs: build/native-logs/<suite>.log.
#
# The Q4 (.asmbin v3) kernels are covered by kernels (exact, golden vectors),
# e2e (exact, x86 recordings), fast (fast vs exact) and q4 (fast Q4 kernels
# against each other and the bound, --q4-kernel end to end, NUMA placement, RSS).
# v3-cross: files that mix the two version 3 layouts are one error line.
# gguf: the GGUF loader against scripts/gguf_to_asmbin.py; pretok: --pretok
# against the Python package `tokenizers` (the test prints SKIP without it).
# portable, portable-e2e: the ARMv8.0 build (A64_PORTABLE=1) on every kind of
# model against the default exact build, and its exact build against the x86
# recordings (Q4 models and Qwen3.5 Q4_0 slots included).
#
# Not run natively: anything that needs qemu (-strace traces of
# set_mempolicy, `-cpu neoverse-n1` to hide i8mm): those checks print SKIP
# inside their suites. On a CPU without i8mm (Graviton2) the il8mmla kernel
# and the smmla tunable builds cannot run and are left out (SKIP line).
set -u
MAKE=${MAKE:-make}
tarball=${1:?usage: test_a64_native.sh <golden tarball> [suite ...]}
shift
ALL="kernels cpus e2e fast dual rt q4 numa tune repack-e2e tp-stress worker batch slots rss server bigfile export q35-e2e q35-fast q35-rt q35-ref q35-worker q35-server v3-cross gguf pretok cli portable portable-e2e"
suites=${*:-$ALL}

if [ "$(uname -m)" != aarch64 ]; then
	echo "test-a64-native: aarch64 host only (this is $(uname -m))"; exit 2
fi
[ -f "$tarball" ] || { echo "test-a64-native: no such tarball: $tarball"; exit 2; }

root=$(pwd)
# Without HOME (cloud-init) go has no build cache directory.
if [ -z "${HOME:-}" ] && [ -z "${GOCACHE:-}" ]; then
	GOCACHE=$root/build/gocache; export GOCACHE
fi
dest=$root/build/golden-native
logs=$root/build/native-logs
sum=$(cksum < "$tarball" | tr ' ' -)
if [ "$(cat "$dest/.tarball" 2>/dev/null)" != "$sum" ]; then
	rm -rf "$dest"; mkdir -p "$dest"
	tar xzf "$tarball" -C "$dest" || { echo "test-a64-native: cannot unpack $tarball"; exit 2; }
	echo "$sum" > "$dest/.tarball"
fi
for d in golden golden-e2e golden-rss; do
	[ -d "$dest/$d" ] || { echo "test-a64-native: $tarball has no $d/ (make golden-pack on x86)"; exit 2; }
done
mkdir -p "$logs"

vars="A64_PREFIX= A64_RUN= GOLDEN=$dest/golden GOLDEN_E2E=$dest/golden-e2e GOLDEN_RSS=$dest/golden-rss GOLDEN_Q35=$dest/golden-q35"
noi8mm=""
if ! grep -qw i8mm /proc/cpuinfo 2>/dev/null; then
	noi8mm=1
	echo "SKIP  il8mmla kernel and smmla tunables (CPU without i8mm)"
	vars="$vars RT_KERNELS=r1legacy\ r1none\ r2pf512\ il16sdot"
fi

fails=0
for s in $suites; do
	case $s in
	kernels)    t=test-kernels-a64 ;;
	cpus)       t=test-cpus-a64 ;;
	e2e)        t=test-e2e-a64 ;;
	fast)       t=test-fast-a64 ;;
	dual)       t=test-dual-a64 ;;
	rt)         t=test-rt-a64 ;;
	q4)         t=test-q4-a64
	            if [ ! -f "$dest/golden-e2e/models/synth-q1-q4k.asmbin" ] || [ ! -f "$dest/golden-rss/synth-rss-q4k.asmbin" ]; then
	                echo "FAIL  q4 (the tarball has no Q4 models: make golden-pack again on x86)"; fails=$((fails + 1)); continue
	            fi ;;
	numa)       t=test-numa-a64 ;;
	tune)       t=test-tune-a64 ;;
	repack-e2e) t=test-repack-e2e-a64 ;;
	tp-stress)  t=test-tp-stress-a64-all ;;
	worker)     t=test-worker-a64 ;;
	batch)      t=test-batch-a64 ;;
	slots)      t=test-slots-a64 ;;
	rss)        t=test-rss-a64 ;;
	bigfile)    t=test-bigfile ;;
	cli)        t=test-cli-a64 ;;
	portable)   t=test-portable-a64 ;;             # the ARMv8.0 build (A64_PORTABLE=1), build/portable
	portable-e2e) t="test-portable-kernels-a64 test-portable-e2e-a64"
	            [ -d "$dest/golden-q35" ] && t="$t test-portable-q35-e2e-a64" ;;
	gguf|pretok) # GGUF files are generated here (python3 + numpy); nothing of the tarball is used
	            if ! python3 -c 'import numpy' >/dev/null 2>&1; then
	                echo "SKIP  $s (no numpy)"; continue
	            fi
	            t=test-$s-a64 ;;
	export)     t=test-export
	            if ! git -C "$root" rev-parse --git-dir >/dev/null 2>&1; then
	                echo "SKIP  export (not a git checkout: the reference exporter comes from git)"; continue
	            fi ;;
	server)     t=test-server
	            if ! command -v "${GO:-go}" >/dev/null 2>&1; then
	                echo "SKIP  server (no Go toolchain)"; continue
	            fi ;;
	v3-cross)   t=test-v3-cross
	            if [ ! -d "$dest/golden-q35" ] || [ ! -f "$dest/golden-e2e/models/bad_q4_layer_table.asmbin" ]; then
	                echo "SKIP  v3-cross (the tarball has no golden-q35/ or no Q4 models: make golden-pack again on x86)"; continue
	            fi ;;
	q35-*)      # Qwen3.5 (.asmbin v3) suites: recordings and models in golden-q35/
	            if [ ! -d "$dest/golden-q35" ]; then
	                echo "SKIP  $s (the tarball has no golden-q35/: make golden-pack again on x86)"; continue
	            fi
	            case $s in
	            q35-e2e)    t=test-q35-e2e-a64 ;;
	            q35-fast)   t=test-q35-fast-a64 ;;
	            q35-rt)     t=test-q35-rt-a64 ;;
	            q35-worker) t=test-q35-worker-a64 ;;
	            q35-ref)    t=test-q35-ref
	                        if ! python3 -c 'import numpy' >/dev/null 2>&1; then
	                            echo "SKIP  q35-ref (python3 numpy not installed)"; continue
	                        fi ;;
	            q35-server) t=test-q35-server
	                        if ! command -v "${GO:-go}" >/dev/null 2>&1; then
	                            echo "SKIP  q35-server (no Go toolchain)"; continue
	                        fi ;;
	            *) echo "FAIL  $s (unknown suite; one of: $ALL)"; fails=$((fails + 1)); continue ;;
	            esac ;;
	*) echo "FAIL  $s (unknown suite; one of: $ALL)"; fails=$((fails + 1)); continue ;;
	esac
	extra=""
	if [ -n "$noi8mm" ]; then
		case $s in
		tune)       extra="TUNE_TESTS=\"$(${MAKE} -s print-TUNE_TESTS | tr ' ' '\n' | grep -v mmla | tr '\n' ' ')\"" ;;
		repack-e2e) extra="REPACK_E2E=\"$(${MAKE} -s print-REPACK_E2E | tr ' ' '\n' | grep -v mmla | tr '\n' ' ')\"" ;;
		esac
	fi
	start=$(date +%s)
	if eval "$MAKE --no-print-directory $t $vars $extra" > "$logs/$s.log" 2>&1; then
		r=PASS
	else
		r=FAIL; fails=$((fails + 1))
	fi
	n=$(grep -c '^SKIP' "$logs/$s.log")
	note=""; [ "$n" -gt 0 ] && note=" ($n SKIP lines)"
	[ $r = FAIL ] && note="$note log: $logs/$s.log"
	printf '%s  %-11s %5ss%s\n' $r "$s" $(( $(date +%s) - start )) "$note"
done
[ $fails -eq 0 ] && { echo "test-a64-native: all suites passed"; exit 0; }
echo "test-a64-native: $fails suite(s) failed"; exit 1
