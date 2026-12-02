#!/bin/bash
# speed.sh -- bbatch.sh, then ctxbench.sh, into one results.md
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
THREADS=${BB_THREADS:-16} bash "$D/bbatch.sh"
echo >> "${WORK:-/var/tmp/load}/out/results.md"
THREADS=${CTX_THREADS:-$(nproc)} bash "$D/ctxbench.sh"
