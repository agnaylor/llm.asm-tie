#!/bin/sh
# 1-run.sh [TYPE] -- the Go server under load on one EC2 instance (default
# c7g.2xlarge): cross-builds the server and loadgen for arm64 (and the
# previous server from PREV, if set, for comparison), uploads them with the
# checked-out tree, launches the instance with userdata.sh, waits, fetches
# out/<run>/ and terminates the instance. Run on the workstation; needs Go.
# What is measured: run.sh.
#
#   MODEL=       GGUF file under s3://$BUCKET/$MODEL_PREFIX/ (default Qwen3-0.6B-Q8_0.gguf)
#   PREV=        git revision of the previous server, for the slow-reader comparison
#   BIN_DIR=     take prebuilt linux/arm64 server, loadgen (and server-old) from here instead of building
#   STEP= SOAK=  seconds per step and of the soak (60, 1200)
#   SCRIPT=      the script to run on the instance: run.sh (default) or workers.sh
#   WORKER_SETS= passed to workers.sh
#   KEEP=1       leave the instance running (2-cleanup.sh terminates it)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
if [ -f "$HERE/config.local.sh" ]; then . "$HERE/config.local.sh"
elif [ -f "$HERE/../quality/config.local.sh" ]; then . "$HERE/../quality/config.local.sh"
elif [ -f "$HERE/../baremetal/config.local.sh" ]; then . "$HERE/../baremetal/config.local.sh"; fi
: "${AWS_PROFILE:=default}" "${AWS_REGION:=us-west-2}"
: "${BUCKET:?set BUCKET (environment or config.local.sh)}" "${LAUNCH:?set LAUNCH: LAUNCH <type> <arm64|x86_64> <userdata file>}"
: "${LPREFIX:=load}" "${MODEL_PREFIX:=in}" "${MODEL:=Qwen3-0.6B-Q8_0.gguf}" "${MAX_HOURS:=3}" "${STEP:=60}" "${SOAK:=1200}"
export AWS_PROFILE AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"
TYPE=${1:-c7g.2xlarge}
STATE="$HERE/.state"; OUT="$HERE/out"; mkdir -p "$STATE" "$OUT"
[ ! -s "$STATE/instance" ] || { echo "an instance of an earlier run is recorded ($(cat "$STATE/instance")): run 2-cleanup.sh first" >&2; exit 1; }
RUN=$(date -u +%Y%m%d-%H%M%S); D="$OUT/$RUN"; mkdir -p "$D/bin"
S3="s3://$BUCKET/$LPREFIX/$RUN"
aws s3 ls "s3://$BUCKET/$MODEL_PREFIX/$MODEL" >/dev/null || { echo "not in s3://$BUCKET/$MODEL_PREFIX/: $MODEL" >&2; exit 1; }

if [ -n "${BIN_DIR:-}" ]; then # prebuilt linux/arm64 server, loadgen (and server-old)
	cp "$BIN_DIR"/server "$BIN_DIR"/loadgen "$D/bin/"
	[ ! -f "$BIN_DIR/server-old" ] || cp "$BIN_DIR/server-old" "$D/bin/"
else
(cd "$REPO/server" && CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -o "$D/bin/server" . && \
 CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -o "$D/bin/loadgen" ./cmd/loadgen)
fi
if [ -n "${PREV:-}" ] && [ -z "${BIN_DIR:-}" ]; then
	T=$(mktemp -d); git -C "$REPO" archive "$PREV" server | tar -x -C "$T"
	(cd "$T/server" && CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -o "$D/bin/server-old" .)
	rm -rf "$T"
fi
git -C "$REPO" archive --format=tar.gz HEAD > "$D/src.tgz"
aws s3 cp --only-show-errors "$D/src.tgz" "$S3/src.tgz"
aws s3 cp --only-show-errors --recursive "$D/bin" "$S3/bin"
sed -e "s|@RUN@|$RUN|g" -e "s|@BUCKET@|$BUCKET|g" -e "s|@LPREFIX@|$LPREFIX|g" -e "s|@MODEL_PREFIX@|$MODEL_PREFIX|g" \
    -e "s|@MODEL@|$MODEL|g" -e "s|@MAX_HOURS@|$MAX_HOURS|g" -e "s|@STEP@|$STEP|g" -e "s|@SOAK@|$SOAK|g" -e "s|@TYPE@|$TYPE|g" -e "s|@SCRIPT@|${SCRIPT:-run.sh}|g" -e "s|@WORKER_SETS@|${WORKER_SETS:-1 2 3 4 6 12}|g" \
    "$HERE/userdata.sh" > "$D/userdata.sh"
"$LAUNCH" "$TYPE" arm64 "$D/userdata.sh" | tee "$D/launch.txt"
ID=$(grep -o 'i-[0-9a-f]\{8,\}' "$D/launch.txt" | head -1)
[ -n "$ID" ] || { echo "no instance id in the launch script's output" >&2; exit 1; }
echo "$ID" > "$STATE/instance"; date -u +%s > "$STATE/instance-started"
echo "run $RUN: $TYPE $ID, source $(git -C "$REPO" rev-parse --short HEAD), results at $S3/"
stop() {
	if [ "${KEEP:-0}" = 1 ]; then echo "kept $ID (2-cleanup.sh terminates it)"; return; fi
	aws ec2 terminate-instances --instance-ids "$ID" >/dev/null && rm -f "$STATE/instance"
	echo "terminated $ID after about $(( ($(date -u +%s) - $(cat "$STATE/instance-started")) / 60 + 1 )) minutes"
}
trap stop EXIT
trap 'exit 1' INT TERM
WAIT_MIN=$(( (17 * STEP + 2 * 60 + 60 + SOAK + 300) / 60 + 30 ))
i=0; SEEN=0
while :; do
	ST=$(aws s3 cp "$S3/status" - 2>/dev/null || true)
	if aws s3 cp --only-show-errors "$S3/instance.log" "$D/instance.log" 2>/dev/null; then
		N=$(grep -c '^== ' "$D/instance.log" || true)
		[ "$N" -le "$SEEN" ] || { grep '^== ' "$D/instance.log" | tail -n $((N - SEEN)); SEEN=$N; }
	fi
	[ -z "$ST" ] || break
	i=$((i + 1)); [ $i -le $WAIT_MIN ] || { echo "no result after $WAIT_MIN minutes" >&2; break; }
	sleep 60
done
aws s3 cp --only-show-errors --recursive "$S3/out" "$D/out" || true
echo "status: ${ST:-none}"
[ -f "$D/out/results.md" ] && cat "$D/out/results.md"
