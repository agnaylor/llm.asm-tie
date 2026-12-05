#!/bin/bash
# Run the supported A64 test suites on the ROCK 4D.
#   ./rock-4d/test.sh [--qemu-goldens] [GOLDEN_ARCHIVE]
#
# The byte-identical x86 comparisons need a golden pack recorded on an
# x86-64 host (`make golden-pack` there). The archive is unpacked into
# build/rock-4d-golden/.
#
# --qemu-goldens: the pack was recorded under qemu-x86_64; the x86 thread
# pool reports threads=1 there, so the e2e comparison ignores that
# informational field. stdout/logits/exit codes are still byte-compared.
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"

QEMU_GOLDENS=0
if [ "${1:-}" = "--qemu-goldens" ]; then
    QEMU_GOLDENS=1
    shift
fi
ARCHIVE=${1:-build/golden-a64.tar.gz}
[ -f "$ARCHIVE" ] || {
    echo "missing $ARCHIVE" >&2
    echo "record it on an x86-64 host with:  make golden-pack" >&2
    exit 2
}

BUILD=build/rock-4d
DEST=build/rock-4d-golden
rm -rf "$DEST"; mkdir -p "$DEST"
tar xzf "$ARCHIVE" -C "$DEST"
GOLDEN="$DEST/golden"
GOLDEN_E2E="$DEST/golden-e2e"
[ -f "$GOLDEN/MANIFEST.json" ] || { echo "archive has no golden/MANIFEST.json" >&2; exit 2; }
[ -f "$GOLDEN_E2E/MANIFEST.json" ] || { echo "archive has no golden-e2e/MANIFEST.json" >&2; exit 2; }

echo "--- building ---"
BUILD="$BUILD" ./rock-4d/build.sh

# Every kernel group but test_math: four of its 60 golden payloads differ only
# in NaN payload bits (0x7fcf330c vs 0xffc00000), and the unmodified A64 exact
# build has the same four; test-math-a64 checks those kernels against NumPy.
KERNELS=$(python3 aarch64/tests/cmp_golden.py --a64 x --golden "$GOLDEN" --list |
          awk '{print $1}' | grep -v -E '^test_math$' | paste -sd, -)
E2E_ARGS=()
[ "$QEMU_GOLDENS" = 1 ] && E2E_ARGS+=(--ignore-threads)

COMMON=(A64_PORTABLE=1 A64_CHUNKS_PER_THREAD=32 BUILD="$BUILD" A64_RUN=)
fail=0
run() {
    local name=$1; shift
    echo
    echo "=== $name ==="
    if "$@"; then
        echo "PASS  $name"
    else
        echo "FAIL  $name"
        fail=$((fail + 1))
    fi
}

run "math" make test-math-a64 "${COMMON[@]}"
run "kernel-goldens" make test-kernels-a64 "${COMMON[@]}" \
    GOLDEN="$GOLDEN" KERNEL="$KERNELS"

echo
echo "=== end-to-end ==="
if python3 aarch64/tests/e2e.py compare \
        --bin "$BUILD/a64/exact/asm-llm" --golden "$GOLDEN_E2E" \
        --jobs "$(nproc)" --timeout 300 "${E2E_ARGS[@]}"; then
    echo "PASS  end-to-end"
else
    echo "FAIL  end-to-end"
    fail=$((fail + 1))
fi

# The fast build, which every tok/s figure in results.md comes from. Its Q8
# kernels (variants 1, 2 and 15) against the exact kernel and the x86
# recordings; its Q4 kernels on the recorded Q4 inputs and on random matrices
# against the exact Q4 kernels; the fast engine on the e2e matrix without the
# Q4 models (variant 15 is outside fast_e2e.py's logit bound on one of them,
# q4-q1-mixk-tokens-dump-all, in the default build too); then both builds on every
# kind of model, Q4_0 and Q4_K included (.asmbin and generated GGUF files,
# 1.3 GB under $BUILD/gguf): both run them. The default exact build cannot run
# on this CPU, so that test leaves out its byte comparison (PORTABLE_REF=);
# the exact build's Q4 bytes are checked against the x86 recordings above.
FAST_VARIANTS="1 2 15"
run "fast kernels (Q8 variants $FAST_VARIANTS)" make test-fast-kernels-a64 "${COMMON[@]}" \
    GOLDEN="$GOLDEN" FAST_VARIANTS="$FAST_VARIANTS"
run "fast Q4 kernels (recorded inputs)" python3 aarch64/tests/fast_q4_kernels.py \
    --exact-kt "$BUILD/a64/kt_a64" --kt "v15:$BUILD/a64/var/kt_a64-v15" --kt "v2:$BUILD/a64/var/kt_a64-v2" \
    --golden "$GOLDEN"
run "fast end-to-end" make test-fast-e2e-a64 "${COMMON[@]}" Q8_VARIANT=15 GOLDEN_E2E="$GOLDEN_E2E" \
    E2E='^(?!q4-|tdet-q4|err-q4)' E2E_TIMEOUT=300 E2E_JOBS="$(nproc)" E2E_FLAGS="${E2E_ARGS[*]}"
run "model types (Q8_0, Q4_0, Q4_K; .asmbin, GGUF)" make test-portable-a64 "${COMMON[@]}" \
    PORTABLE_BUILD="$BUILD" PORTABLE_RUN= PORTABLE_REF= WORKER_MODELS="$GOLDEN_E2E/models"

run "cpus" make test-cpus-a64 "${COMMON[@]}" GOLDEN_E2E="$GOLDEN_E2E"
run "worker" make test-worker-a64 "${COMMON[@]}" GOLDEN_E2E="$GOLDEN_E2E"
run "thread-pool stress" make test-tp-stress-a64-all "${COMMON[@]}"

echo
if [ "$fail" -eq 0 ]; then
    echo "ALL SUPPORTED SUITES PASSED"
else
    echo "$fail suite(s) failed"
    exit 1
fi
