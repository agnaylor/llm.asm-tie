#!/bin/bash
# run.sh -- the Go server under load, on one arm64 Linux machine with at
# least 8 CPUs. The server and its engine get CPUs 0-3, the load generator
# the rest. Writes $WORK/out/results.md plus the raw loadgen output (JSON,
# per-second CSV) and resource samples.
#
#   WORK=          working directory (default /var/tmp/load)
#   MODEL=         model file the engine loads (GGUF or .asmbin)
#   SERVER_NEW=    server binary under test; SERVER_OLD= the previous one (optional, A/B of slowread)
#   LOADGEN=       loadgen binary; ENGINE= engine binary
#   STEP=          seconds per concurrency step (default 60); SOAK= seconds of the soak (default 1200)
set -uo pipefail
: "${WORK:=/var/tmp/load}" "${STEP:=60}" "${SOAK:=1200}"
: "${MODEL:?}" "${SERVER_NEW:?}" "${LOADGEN:?}" "${ENGINE:?}"
OUT=$WORK/out; mkdir -p "$OUT"
R=$OUT/results.md
say() { echo "== $(date +%H:%M:%S) $*"; }
md() { echo "$*" >> "$R"; }
LG=( "$LOADGEN" -url http://127.0.0.1:8080 )
SPID=""

# start_server sets SPID (so never call it in a subshell) and READY_S (seconds to /readyz 200).
# It refuses to start on a port that is still taken, so a test never talks to a leftover server.
start_server() { # $1 binary, $2 cpus, $3 port, rest: env assignments
	local bin=$1 cpus=$2 port=$3; shift 3
	if curl -s -o /dev/null 127.0.0.1:$port/healthz 2>/dev/null; then
		echo "port $port still answers: refusing to start a second server" >&2; exit 1
	fi
	env "$@" LISTEN=127.0.0.1:$port ENGINE_PATH="$ENGINE" MODEL_PATH="$MODEL" LOG_FORMAT=json \
		taskset -c "$cpus" "$bin" > "$OUT/server-$port.log" 2>&1 &
	SPID=$!
	local t0=$(date +%s.%N)
	for i in $(seq 1 600); do
		curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:$port/readyz 2>/dev/null | grep -q 200 && break
		kill -0 "$SPID" 2>/dev/null || { echo "server on port $port exited; log:" >&2; tail -5 "$OUT/server-$port.log" >&2; exit 1; }
		sleep 0.2
	done
	READY_S=$(awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN{printf "%.1f", a-b}')
}
stop_server() { # $1: pid (default SPID); waits until it is gone
	local p=${1:-$SPID}
	kill "$p" 2>/dev/null; wait "$p" 2>/dev/null
	while kill -0 "$p" 2>/dev/null; do sleep 0.2; done
	sleep 1
}
lg() { taskset -c 4-7 "${LG[@]}" "$@"; }
sample() { # $1 file, $2 seconds: RSS (KiB) and thread count of the server and its engine every 5 s
	local end=$(( $(date +%s) + $2 ))
	echo "t,server_rss_kib,server_threads,engine_rss_kib" > "$1"
	while [ "$(date +%s)" -lt "$end" ]; do
		local e=$(pgrep -P "$SPID" | head -1)
		echo "$(date +%s),$(ps -o rss= -p "$SPID" | tr -d ' '),$(ps -o nlwp= -p "$SPID" | tr -d ' '),$(ps -o rss= -p "${e:-0}" 2>/dev/null | tr -d ' ')" >> "$1"
		sleep 5
	done
}

md "# Go server under load"
md ""
md "- machine: $(uname -m), $(nproc) CPUs, $(grep -m1 'model name\|CPU part' /proc/cpuinfo | sed 's/.*: //') ${META:-}"
md "- model: $(basename "$MODEL")"
md "- server and engine on CPUs 0-3 (engine threads automatic), load generator on 4-7"
md ""

say "cold start"
start_server "$SERVER_NEW" 0-3 8080
md "## Cold start"
md ""
md "- server start to /readyz 200: ${READY_S} s (engine pid $(pgrep -P "$SPID" | head -1))"
for i in 1 2 3; do
	t0=$(date +%s.%N)
	curl -s -o /dev/null -H 'Content-Type: application/json' 127.0.0.1:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Say hi."}],"max_tokens":8}'
	md "- request $i after ready: $(awk -v a="$(date +%s.%N)" -v b="$t0" 'BEGIN{printf "%.2f", a-b}') s"
done
md ""

for mode in chat stream; do
	say "steps $mode"
	md "## Steps: $mode, max_tokens 64, queue 4 (default)"
	md ""
	md '```'
	lg -mode $mode -c 1,2,4,8,16,32,64 -d ${STEP}s -max-tokens 64 -json $OUT/steps-$mode.json -timeline $OUT/steps-$mode.csv | tee -a "$R"
	md '```'
	md ""
done
say "steps decide"
md "## Steps: decide"
md ""
md '```'
lg -mode decide -c 1,4,16 -d ${STEP}s -json $OUT/steps-decide.json | tee -a "$R"
md '```'
md ""

say "abort"
md "## Client hangs up mid-stream (20 rounds)"
md ""
md '```'
lg -scenario abort -n 20 | tail -1 | tee -a "$R"
md '```'
md ""

say "slowread new"
md "## Client stops reading (stream, 2048 tokens with 20 alternatives each)"
md ""
md '```'
echo "new server: $(lg -scenario slowread -max-tokens 2048 -hold 120s | tail -1)" | tee -a "$R"
md '```'
md ""

say "engine killed under load"
md "## Engine killed under load (c=4, kill -9 at 20 s)"
md ""
E0=$(pgrep -P "$SPID" | head -1)
( sleep 20; kill -9 "$E0"; echo "killed engine $E0 at $(date +%s)" > $OUT/kill.txt ) &
md '```'
lg -mode chat -c 4 -d 60s -max-tokens 64 -timeline $OUT/kill.csv -json $OUT/kill.json | tee -a "$R"
md '```'
E1=$(pgrep -P "$SPID" | head -1)
md "- engine pid before $E0, after $E1; $(cat $OUT/kill.txt 2>/dev/null)"
md "- restarts counter: $(curl -s 127.0.0.1:8080/metrics | grep -m1 restarts)"
md "- outcomes per second around the kill (unix, concurrency, outcome, count):"
md '```'
awk -F, -v k="$(awk '{print $NF}' $OUT/kill.txt 2>/dev/null)" 'NR > 1 && $1 >= k - 2 && $1 <= k + 15' $OUT/kill.csv | sort -n >> "$R"
md '```'
md ""

say "soak"
md "## Soak: mix of chat, stream and decide, c=8, ${SOAK} s"
md ""
sample $OUT/soak-resources.csv $SOAK &
SP=$!
md '```'
lg -mode mix -c 8 -d ${SOAK}s -max-tokens 64 -json $OUT/soak.json | tee -a "$R"
md '```'
wait $SP
md "- server RSS KiB first/last: $(sed -n 2p $OUT/soak-resources.csv | cut -d, -f2) / $(tail -1 $OUT/soak-resources.csv | cut -d, -f2); threads first/last: $(sed -n 2p $OUT/soak-resources.csv | cut -d, -f3) / $(tail -1 $OUT/soak-resources.csv | cut -d, -f3); engine RSS KiB first/last: $(sed -n 2p $OUT/soak-resources.csv | cut -d, -f4) / $(tail -1 $OUT/soak-resources.csv | cut -d, -f4)"
md ""
stop_server

say "queue 64"
start_server "$SERVER_NEW" 0-3 8080 QUEUE_SIZE=64
md "## Queue 64 instead of 4"
md ""
md '```'
lg -mode chat -c 16,64 -d ${STEP}s -max-tokens 64 -json $OUT/queue64.json | tee -a "$R"
md '```'
md ""
stop_server

say "two engines"
md "## Two engines with 2 CPUs each instead of one with 4 (chat, max_tokens 64)"
md ""
start_server "$SERVER_NEW" 0-1 8080 THREADS=2; P1=$SPID
start_server "$SERVER_NEW" 2-3 8081 THREADS=2; P2=$SPID
md '```'
for c in 1 2 4 8 16; do
	h=$(( (c + 1) / 2 )); [ $c -eq 1 ] && h=1
	taskset -c 4-5 "$LOADGEN" -url http://127.0.0.1:8080 -mode chat -c $h -d ${STEP}s -max-tokens 64 -probe 0 > $OUT/two-a-$c.txt &
	A=$!
	if [ $c -gt 1 ]; then taskset -c 6-7 "$LOADGEN" -url http://127.0.0.1:8081 -mode chat -c $h -d ${STEP}s -max-tokens 64 -probe 0 > $OUT/two-b-$c.txt; fi
	wait $A
	echo "c=$c  A: $(cat $OUT/two-a-$c.txt)" | tee -a "$R"
	[ $c -gt 1 ] && echo "      B: $(cat $OUT/two-b-$c.txt)" | tee -a "$R"
done
md '```'
md ""
stop_server $P1; stop_server $P2

if [ -n "${SERVER_OLD:-}" ]; then
	say "slowread old"
	start_server "$SERVER_OLD" 0-3 8080
	md "## Client stops reading, previous server (for comparison)"
	md ""
	md '```'
	echo "old server: $(lg -scenario slowread -max-tokens 2048 -hold 120s | tail -1)" | tee -a "$R"
	md '```'
	stop_server
fi
say "done"
