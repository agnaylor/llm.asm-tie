#!/bin/bash
# Build the AArch64 engine for this board (ARMv8.0: no dotprod, no LSE).
# Outputs:
#   build/rock-4d/a64/exact/asm-llm   exact Q8 + Q4, byte-identical to x86
#   build/rock-4d/a64/fast/asm-llm    fast Q8 + Q4, no sdot/LSE instructions
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"

JOBS=${JOBS:-$(nproc)}
BUILD=${BUILD:-build/rock-4d}
COMMON=(A64_PORTABLE=1 A64_CHUNKS_PER_THREAD=32 BUILD="$BUILD")

echo "--- exact (Q8 + Q4_0/Q4_K, bit-identical to x86) ---"
make inference-a64-exact "${COMMON[@]}" -j"$JOBS"

echo "--- fast (Q8 + Q4_0/Q4_K) ---"
make inference-a64-fast Q8_VARIANT=15 "${COMMON[@]}" -j"$JOBS"

echo "--- math unit tests ---"
make test-math-a64 "${COMMON[@]}"

echo
echo "binaries:"
ls -l "$BUILD/a64/exact/asm-llm" "$BUILD/a64/fast/asm-llm"
echo
echo "run (after exporting the weights, see rock-4d/models.md):"
echo "  ./$BUILD/a64/fast/asm-llm -m models/qwen3-0.6b-q4_0-embed.asmbin \\"
echo "    -p 'Explain how a CPU cache works in 3 concise sentences.' -n 128 -t 7"
