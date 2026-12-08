# config.sh -- settings shared by the Google Cloud bare-metal test scripts
# (sourced). Override any of these in the environment. Nothing here talks to
# Google Cloud.
#
# Order of use (docs/BAREMETAL.md, "Google Cloud scripts"):
#   0-check.sh   1-prebuilt.sh DISK.img   3-launch.sh TYPE   4-console.sh
#   5-http-test.sh   7-stop.sh   6-cleanup.sh
# or, where instances may have external addresses, the image built in the
# cloud: 1-upload-source.sh   2-make-image.sh   in place of 1-prebuilt.sh.
# 8-facts.sh TYPE: what an Arm Linux instance shows of its hardware.
# ARCH=x86_64 for the x86-64 image: an X86_64 image without the gVNIC
# feature, on machine types whose card is virtio-net (N1, N2, N2D, E2, C2).
set -eu

# Account settings (CLOUDSDK_CONFIG, PROJECT) come from the environment or
# from config.local.sh beside this file, which is not in the repository.
[ -f "$(dirname "$0")/config.local.sh" ] && . "$(dirname "$0")/config.local.sh"
: "${CLOUDSDK_CONFIG:=$HOME/.config/gcloud}"    # gcloud's own default
: "${PROJECT:?set PROJECT: the Google Cloud project id (environment or config.local.sh)}"
: "${ZONE:=us-central1-a}"
: "${BUCKET:=llm-asm-bm-$PROJECT}"            # created by the rig if it does not exist
: "${PREFIX:=baremetal}"                        # what a run writes goes under gs://$BUCKET/$PREFIX/<run>/
: "${ENGINE:=asmllm}"                           # 1-prebuilt.sh building itself: asmllm (needs MODEL=file.asmbin) or echo
: "${MODEL:=}"                                  # the .asmbin on this machine
: "${DOCKER_IMAGE:=debian:bookworm-slim}"       # for BUILD=docker in 1-prebuilt.sh
: "${NETWORK:=default}"
: "${HELPER_TYPE:=c4a-standard-2}"
: "${HELPER_IMAGE_FAMILY:=debian-12-arm64}"
: "${HELPER_IMAGE_PROJECT:=debian-cloud}"
: "${MAX_RUN:=7200s}"                           # every instance of the rig is deleted by Compute Engine after this; empty: no limit
: "${HTTP_PORT:=8080}"
: "${PROMPT:=Explain how a CPU cache works in 3 concise sentences.}"
: "${MAX_TOKENS:=48}"
: "${GVNIC:=}"                                  # gqi-qpl | gqi-rda | dqo-qpl | dqo-rda: gvnic= in LLM.CFG
: "${ARCH:=arm64}"                              # arm64 (gVNIC) or x86_64 (virtio-net)
case $ARCH in
arm64)  GCP_ARCH=ARM64; GCP_FEATURES=UEFI_COMPATIBLE,GVNIC; NIC_TYPE=GVNIC ;;
x86_64) GCP_ARCH=X86_64; GCP_FEATURES=UEFI_COMPATIBLE; NIC_TYPE=VIRTIO_NET ;;
*)      echo "ARCH is arm64 or x86_64" >&2; exit 1 ;;
esac
: "${EXTERNAL_IP:=}"                            # 1: give the test instance an external address (off: reached through IAP)
: "${TUNNEL_PORT:=18080}"                       # local end of the IAP tunnel
IAP_RANGE=35.235.240.0/20                       # where IAP TCP forwarding connects from
REGION=${ZONE%-*}
export CLOUDSDK_CONFIG CLOUDSDK_CORE_PROJECT="$PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
STATE="$HERE/.state"                            # names of what was created, one file each
OUT="$HERE/out"
mkdir -p "$STATE" "$OUT"

put() { printf '%s\n' "$2" > "${STATE:?}/${1:?}"; }
get() { cat "${STATE:?}/${1:?}" 2>/dev/null || true; }
del() { rm -f "${STATE:?}/${1:?}"; }
need() { [ -n "$(get "$1")" ] || { echo "missing $STATE/$1: run $2 first" >&2; exit 1; }; }

# one run id from 1-upload-source.sh until 6-cleanup.sh; every name derives from it
RUN=$(get run)
GS="gs://$BUCKET/$PREFIX/$RUN"
NAME="llm-asm-bm-$RUN"                          # image, firewall rule, network tag; instances add a suffix
LABELS="rig=llm-asm-baremetal,run=$RUN"

# boot disk type a machine series takes: C4A and N4A have Hyperdisk only; T2A,
# and the x86 series with virtio-net, Persistent Disk
disk_type() {
	case "$1" in
	t2a-*|n1-*|n2-*|n2d-*|e2-*|c2-*|c2d-*) echo "${BOOT_DISK_TYPE:-pd-balanced}" ;;
	*) echo "${BOOT_DISK_TYPE:-hyperdisk-balanced}" ;;
	esac
}
# exists KIND NAME [flags]: does the resource exist?
exists() {
	_kind=$1; shift
	case "$_kind" in
	instance) gcloud compute instances describe "$@" --zone "$ZONE" --format='value(name)' >/dev/null 2>&1 ;;
	image) gcloud compute images describe "$@" --format='value(name)' >/dev/null 2>&1 ;;
	firewall) gcloud compute firewall-rules describe "$@" --format='value(name)' >/dev/null 2>&1 ;;
	bucket) gcloud storage buckets describe "gs://$1" --format='value(name)' >/dev/null 2>&1 ;;
	object) gcloud storage objects describe "$1" --format='value(name)' >/dev/null 2>&1 ;;
	esac
}
# limit flags for an instance: Compute Engine deletes it after $MAX_RUN whatever this machine does
limit_flags() {
	[ -n "$MAX_RUN" ] && printf '%s\n' "--max-run-duration=$MAX_RUN" "--instance-termination-action=DELETE"
	return 0
}

# make_image URI: the UEFI image of the run from an image.tar.gz (arm64 with
# the gVNIC feature, or x86_64 without it)
make_image() {
	put image "$NAME"
	exists image "$NAME" || gcloud compute images create "$NAME" --source-uri "$1" --architecture "$GCP_ARCH" \
		--guest-os-features "$GCP_FEATURES" --storage-location "$REGION" --labels "$LABELS"
}
# ensure_bucket: create the bucket if it does not exist, and remember that
ensure_bucket() {
	exists bucket "$BUCKET" && return 0
	gcloud storage buckets create "gs://$BUCKET" --location "$REGION" --uniform-bucket-level-access \
		--public-access-prevention
	put bucket-created "$BUCKET"
}
# tunnel_open: set URL to where the instance's HTTP port is reached. With an
# external address that is the address; without, an IAP tunnel to
# localhost:$TUNNEL_PORT, opened here and closed by tunnel_close. gcloud tries
# a connection to the instance before it listens, so an open tunnel means the
# port answers. IAP does not know a new instance at once (error 4047) and
# refuses while the guest is not listening (4003): both are tried again for
# TUNNEL_WAIT seconds (default 120). Returns 1 (reason printed) otherwise.
tunnel_open() {
	_ip=$(get ip)
	if [ -n "$_ip" ]; then URL="http://$_ip:$HTTP_PORT"; return 0; fi
	URL="http://localhost:$TUNNEL_PORT"
	_end=$(( $(date +%s) + ${TUNNEL_WAIT:-120} ))
	while :; do
		tunnel_close
		gcloud compute start-iap-tunnel "$(get instance)" "$HTTP_PORT" --local-host-port "localhost:$TUNNEL_PORT" \
			--zone "$ZONE" > "$OUT/tunnel.log" 2>&1 &
		put tunnel-pid $!
		_i=0
		while [ "$_i" -lt 30 ] && kill -0 "$(get tunnel-pid)" 2>/dev/null; do
			if python3 -c "import socket; socket.create_connection(('localhost', $TUNNEL_PORT), 2).close()" 2>/dev/null; then
				return 0
			fi
			_i=$((_i + 1))
			sleep 1
		done
		grep -qE '4047|4003|Failed to lookup instance|failed to connect to backend' "$OUT/tunnel.log" || break
		[ "$(date +%s)" -lt "$_end" ] || break
		sleep 5
	done
	echo "no IAP tunnel to $(get instance):$HTTP_PORT; gcloud said:" >&2
	sed 's/^/   /' "$OUT/tunnel.log" >&2
	echo "   needs: the firewall rule of 3-launch.sh (from $IAP_RANGE), the IAP API (iap.googleapis.com)," >&2
	echo "   and iap.tunnelInstances.accessViaIAP for this account (in roles/iap.tunnelResourceAccessor and Owner);" >&2
	echo "   4003 to the end means the instance never listened: see the console" >&2
	tunnel_close
	return 1
}
tunnel_close() {
	_pid=$(get tunnel-pid)
	if [ -n "$_pid" ]; then
		kill "$_pid" 2>/dev/null || true
		wait "$_pid" 2>/dev/null || true
	fi
	del tunnel-pid
	return 0
}
