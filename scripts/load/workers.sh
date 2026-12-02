#!/bin/bash
# workers.sh -- the server with 1 to N engine workers on one arm64 machine:
# total throughput and per-request latency for each WORKERS value. The
# server and its engines get SERVER_CPUS, the load generator LG_CPUS.
#
#   WORK=, MODEL=, SERVER_NEW=, LOADGEN=, ENGINE=  as in run.sh
#   SERVER_CPUS=   default 0-11; LG_CPUS= default 12-15
#   WORKER_SETS=   "WORKERS[:THREADS] ..." (default "1 2 3 4 6 12")
#   STEP=          seconds per measurement (default 60)
set -uo pipefail
: "${WORK:=/var/tmp/load}" "${STEP:=60}" "${SERVER_CPUS:=0-11}" "${LG_CPUS:=12-15}" "${WORKER_SETS:=1 2 3 4 6 12}"
: "${MODEL:?}" "${SERVER_NEW:?}" "${LOADGEN:?}" "${ENGINE:?}"
OUT=$WORK/out; mkdir -p "$OUT"
R=$OUT/results.md
say() { echo "== $(date +%H:%M:%S) $*"; }
md() { echo "$*" >> "$R"; }
SPID=""
start_server() { # rest: env assignments
	if curl -s -o /dev/null 127.0.0.1:8080/healthz 2>/dev/null; then
		echo "port 8080 still answers: refusing to start a second server" >&2; exit 1
	fi
	env "$@" LISTEN=127.0.0.1:8080 ENGINE_PATH="$ENGINE" MODEL_PATH="$MODEL" LOG_FORMAT=json QUEUE_SIZE=64 \
		taskset -c "$SERVER_CPUS" "$SERVER_NEW" > "$OUT/server-$TAG.log" 2>&1 &
	SPID=$!
	for i in $(seq 1 900); do
		if [ "$W" = 1 ]; then
			curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:8080/readyz 2>/dev/null | grep -q 200 && break
		else
			curl -s 127.0.0.1:8080/metrics 2>/dev/null | grep -q "^asmllm_workers_up $W\$" && break
		fi
		kill -0 "$SPID" 2>/dev/null || { echo "server exited; log:" >&2; tail -5 "$OUT/server-$TAG.log" >&2; exit 1; }
		sleep 0.2
	done
}
stop_server() { kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; while kill -0 "$SPID" 2>/dev/null; do sleep 0.2; done; sleep 1; }
lg() { taskset -c "$LG_CPUS" "$LOADGEN" -url http://127.0.0.1:8080 "$@"; }

md "# Engine workers"
md ""
md "- machine: $(uname -m), $(nproc) CPUs ${META:-}"
md "- model: $(basename "$MODEL")"
md "- server and engines on CPUs $SERVER_CPUS, load generator on $LG_CPUS; chat, 64-token answers, queue 64"
md ""
md '```'
for set in $WORKER_SETS; do
	W=${set%%:*}; T=""; [ "$set" != "$W" ] && T=${set#*:}
	TAG="w$W${T:+t$T}"
	say "workers $W ${T:+threads $T}"
	if [ -n "$T" ]; then start_server WORKERS=$W THREADS=$T; else start_server WORKERS=$W; fi
	grep -h '"msg":"worker"' "$OUT/server-$TAG.log" | sed 's/^/# /' >> "$R"
	for c in $(printf '%s\n' 1 $W $((2 * W)) | sort -un); do
		line=$(lg -mode chat -c $c -d ${STEP}s -max-tokens 64 -probe 0 | tail -1)
		echo "workers=$W${T:+ threads=$T} $line" | tee -a "$R"
	done
	stop_server
done
md '```'
say "done"
