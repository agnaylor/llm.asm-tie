#!/bin/sh
# test.sh -- the distribution scripts against stand-ins for cosign, docker,
# make, aws and sleep: no registry, no cloud, no build. Run: make test-dist
#   verify.sh      waiting while a registry says "not there yet", and failing
#                  at once on a signature or attestation that does not verify
#   build-push.sh  a version tag that exists: taken up when it is this
#                  release's own image, refused otherwise
#   publish-aws.sh the plan, the gate, block public access for AMIs, EBS
#                  encryption by default, the checks of LLM.CFG, AMI_ID
#   raw-image.sh   build, pack, sign and upload as the release workflow runs
#                  them: what is attached, drafts and published releases, the
#                  refusal of an image with a token
#   fetch-weights.sh  the Kev recipe from a pin file, against a stand-in curl
#                  and exporter; gguf and fetch rows from their pin files
#   public-amis.sh the order and the quota, arm64 and amd64 AMIs
#   prune-amis.sh  the newest two versions kept per row and architecture,
#                  the release being published, the newest public AMI,
#                  what is never touched
#   smoke.sh       what is asked of each kind of row, and the retries
#   images.sh      the site's image list from a stand-in tag list
#   site-images.sh the list committed to a local stand-in of gh-pages
# The scripts run from a copy in a repository of its own under $TMPDIR, so
# build/ of this tree is not touched. publish-aws.sh and raw-image.sh need
# mtools, dosfstools and gdisk for a small raw image; without them those
# parts are skipped.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/dist-test.XXXXXX")
trap 'rm -rf "${T:?}"' EXIT
unset GITHUB_RUN_ID GITHUB_REPOSITORY GITHUB_SERVER_URL ACTIONS_ID_TOKEN_REQUEST_URL \
	CERT_IDENTITY_REGEXP CERT_ISSUER COSIGN_PUBKEY COSIGN_KEY VERIFY_WAIT VERIFY_BACKOFF \
	DIGEST FORCE_TAG OCI_OUT DRY_RUN PUBLISH IMG SNAPSHOT_ID AMI_ID UNBLOCK_PUBLIC_AMIS \
	PUBLISH_REGIONS AWS_REGION VISIBILITY STEPS WEIGHTS BAKE_TOKEN TOKEN_FILE EXTRA_CFG \
	GH_REPO GH_TOKEN GITHUB_ENV MODEL_REVISION EXTRA_REVISION HF_TOKEN HF_ENDPOINT \
	RAW_ARCH TOKEN WAIT GITHUB_STEP_SUMMARY KEEP AMI_REGIONS 2>/dev/null || true

R="$T/repo"
mkdir -p "$R/scripts" "$R/aarch64/baremetal"
cp -R "$HERE" "$R/scripts/dist"
rm -f "$R/scripts/dist/config.local.sh"
cp -R "$SRC/licenses" "$R/licenses"
cp "$SRC/aarch64/baremetal/mkimage.sh" "$R/aarch64/baremetal/"
mkdir -p "$R/scripts/baremetal/azure" "$R/scripts/baremetal/gcp"
cp "$SRC/scripts/baremetal/azure/vhd.py" "$R/scripts/baremetal/azure/"
cp "$SRC/scripts/baremetal/gcp/pack.py" "$R/scripts/baremetal/gcp/"
mkdir -p "$R/scripts/site/families"
cp "$SRC/scripts/site/families/release.yml" "$R/scripts/site/families/"
git -C "$R" init -q
git -C "$R" add -A
git -C "$R" -c user.name=test -c user.email=test@example.invalid -c commit.gpgsign=false commit -qm test
D="$R/scripts/dist"
REV=$(git -C "$R" rev-parse HEAD)

export PROJECT=tie OWNER=jpr5 VERSION=0.5.0 SOURCE_URL=https://github.com/jpr5/llm.asm
export COPYRIGHT_NOTICE='Copyright (c) 2026 Test' MIRRORS=public.ecr.aws/alias/tie
export STUB="$T/stub"
mkdir -p "$STUB" "$T/bin"
PATH="$T/bin:$PATH"; export PATH

# --- stand-ins -------------------------------------------------------------
# cosign: verify / verify-attestation answer from $STUB/cosign.verify and
# $STUB/cosign.att, one line per call ("ok" or cosign's error text), the
# last line again once they run out.
cat > "$T/bin/cosign" <<'EOF'
#!/bin/sh
echo "cosign $*" >> "$STUB/calls"
if [ "$1" = sign-blob ]; then
	prev=""; for a in "$@"; do [ "$prev" = --bundle ] && echo '{"stub":"bundle"}' > "$a"; prev=$a; done
	exit 0
fi
case $1 in verify) f=$STUB/cosign.verify ;; verify-attestation) f=$STUB/cosign.att ;; *) exit 0 ;; esac
n=$(cat "$f.n" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$f.n"
total=$(wc -l < "$f"); [ "$n" -le "$total" ] || n=$total
line=$(sed -n "${n}p" "$f")
if [ "$line" = ok ]; then
	if [ "$1" = verify-attestation ]; then
		p=$(printf '{"predicate":{"Data":"{\\"row\\":\\"stub\\"}","Timestamp":"x"}}' | base64 | tr -d '\n')
		printf '{"payloadType":"application/vnd.in-toto+json","payload":"%s"}\n' "$p"
	else
		echo '[{"critical":{}}]'
	fi
	exit 0
fi
printf 'Error: %s\nmain.go:74: error during command execution: %s\n' "$line" "$line" >&2
exit 1
EOF
# docker: imagetools inspect answers from $STUB/docker.digest and
# $STUB/docker.image.json; no $STUB/docker.digest: the tag does not exist
cat > "$T/bin/docker" <<'EOF'
#!/bin/sh
echo "docker $*" >> "$STUB/calls"
[ "$1 $2 $3" = "buildx imagetools inspect" ] || exit 0
[ -f "$STUB/docker.digest" ] || { echo "ERROR: $4: not found" >&2; exit 1; }
case "$*" in
*".Manifest.Digest"*) cat "$STUB/docker.digest" ;;
*"json .Image"*) cat "$STUB/docker.image.json" ;;
*) echo "Name: $4" ;;
esac
EOF
# make: the build; writes the digest into the --metadata-file of DOCKER_FLAGS
cat > "$T/bin/make" <<'EOF'
#!/bin/sh
echo "make $*" >> "$STUB/calls"
flags=""; dir=.; prev=""
for a in "$@"; do
	case $a in DOCKER_FLAGS=*) flags=${a#DOCKER_FLAGS=} ;; esac
	[ "$prev" = -C ] && dir=$a; prev=$a
done
case " $* " in
*" baremetal-a64 "*)
	mkdir -p "$dir/build/a64/bm/asmllm-dual"
	head -c 4096 /dev/zero > "$dir/build/a64/bm/asmllm-dual/BOOTAA64.EFI" ;;
*" baremetal-x86 "*)
	mkdir -p "$dir/build/x86/bm/asmllm"
	head -c 4096 /dev/zero > "$dir/build/x86/bm/asmllm/BOOTX64.EFI" ;;
esac
eval "set -- $flags"
while [ $# -gt 0 ]; do
	case $1 in --metadata-file) printf '{"containerimage.digest":"sha256:%064d"}\n' 7 > "$2" ;; --label) echo "label $2" >> "$STUB/labels" ;; esac
	shift
done
EOF
cat > "$T/bin/sleep" <<'EOF'
#!/bin/sh
echo "$1" >> "$STUB/sleeps"
EOF
# aws: canned answers; block public access per region in $STUB/bpa.REGION
cat > "$T/bin/aws" <<'EOF'
#!/bin/sh
echo "aws $*" >> "$STUB/calls"
region=us-west-2; prev=""
for a in "$@"; do [ "$prev" = --region ] && region=$a; prev=$a; done
case "$1 $2" in
"ec2 get-ebs-encryption-by-default") cat "$STUB/ebd.$region" 2>/dev/null || echo False ;;
"ec2 get-image-block-public-access-state")
	s=$(cat "$STUB/bpa.$region" 2>/dev/null || echo unblocked)
	case $s in pending*) n=${s#pending}; if [ "$n" -ge 1 ]; then echo "pending$((n - 1))" > "$STUB/bpa.$region"; echo block-new-sharing; else echo unblocked > "$STUB/bpa.$region"; echo unblocked; fi ;;
	*) echo "$s" ;; esac ;;
"ec2 disable-image-block-public-access") echo pending2 > "$STUB/bpa.$region"; echo '{"ImageBlockPublicAccessState":"unblocked"}' ;;
"ec2 import-snapshot") echo import-snap-1 ;;
"ec2 describe-import-snapshot-tasks") printf 'completed\tsnap-1\n' ;;
"ec2 describe-snapshots") case "$*" in
	*"--owner-ids self"*) s=$(printf '%s\n' "$*" | sed -n 's/.*--snapshot-ids \([^ ]*\).*/\1/p'); grep -qx "$s" "$STUB/foreign" 2>/dev/null || echo "$s" ;;
	*) cat "$STUB/encrypted" 2>/dev/null || echo False ;; esac ;;
"sts get-caller-identity") echo 111122223333 ;;
"ec2 deregister-image") [ ! -f "$STUB/fail" ] || ! printf '%s\n' "$*" | grep -qFf "$STUB/fail" || exit 254 ;;
"ec2 register-image") echo ami-home ;;
"ec2 copy-image") echo "ami-$region" ;;
"ec2 describe-images") case "$*" in
	*"[Name,ImageId,State"*) cat "$STUB/amis.$region" 2>/dev/null ;;
	*"block-device-mapping.snapshot-id"*) s=$(printf '%s\n' "$*" | sed -n 's/.*snapshot-id,Values=\([^ ]*\).*/\1/p'); cat "$STUB/used.$s" 2>/dev/null ;;
	*"[ImageId,Public"*) n=$(printf '%s\n' "$*" | sed -n 's/.*Name=name,Values=\([^ ]*\).*/\1/p'); cat "$STUB/img.$region.$n" 2>/dev/null || echo None ;;
	*OwnerId*) echo 111122223333 ;; *"length(Images)"*) cat "$STUB/public.$region" 2>/dev/null || echo 0 ;; *) echo available ;; esac ;;
"service-quotas get-service-quota") q=$(cat "$STUB/quota.$region" 2>/dev/null || echo 5.0); [ "$q" != FAIL ] || exit 254; echo "$q" ;;
"iam get-role") echo '{}' ;;
esac
exit 0
EOF
# az, gcloud: every call recorded; a storage key, a gallery's public name
cat > "$T/bin/az" <<'EOF'
#!/bin/sh
echo "az $*" >> "$STUB/calls"
case "$1 $2" in "storage account") case "$3" in keys) echo key ;; esac ;; "sig show") echo pub-name ;; esac
exit 0
EOF
cat > "$T/bin/gcloud" <<'EOF'
#!/bin/sh
echo "gcloud $*" >> "$STUB/calls"
exit 0
EOF
# gh: release view answers from $STUB/gh.release (first line isDraft, then
# the asset names); no such file: there is no release
cat > "$T/bin/gh" <<'EOF'
#!/bin/sh
echo "gh $*" >> "$STUB/calls"
case "$1 $2" in
"release view") [ -f "$STUB/gh.release" ] || { echo "release not found" >&2; exit 1; }; cat "$STUB/gh.release" ;;
esac
exit 0
EOF
# curl: writes the URL and a newline as the file's content, or
# $STUB/curl.json if there is one; fails while $STUB/curl.fail counts down
cat > "$T/bin/curl" <<'EOF'
#!/bin/sh
echo "curl $*" >> "$STUB/calls"
out=""; prev=""; url=""
for a in "$@"; do [ "$prev" = -o ] && out=$a; case $a in http*) url=$a ;; esac; prev=$a; done
if [ -s "$STUB/curl.fail" ]; then
	n=$(cat "$STUB/curl.fail"); if [ "$n" -gt 0 ]; then echo $((n - 1)) > "$STUB/curl.fail"; exit 7; fi
fi
if [ -f "$STUB/curl.json" ]; then cat "$STUB/curl.json" > "$out"; else printf '%s\n' "$url" > "$out"; fi
EOF
chmod +x "$T/bin/"*

# --- helpers ---------------------------------------------------------------
PASS=0; FAILED=0
reset() { rm -rf "$STUB"; mkdir -p "$STUB"; : > "$STUB/calls"; rm -rf "$R/build"; }
check() {  # check NAME CONDITION...
	_n=$1; shift
	if "$@"; then PASS=$((PASS + 1)); else FAILED=$((FAILED + 1)); echo "FAIL: $_n" >&2; sed 's/^/    /' "$T/out" >&2; fi
}
runs() { _rc=0; "$@" > "$T/out" 2>&1 || _rc=$?; }      # sets _rc, output in $T/out
rc_is() { [ "$_rc" -eq "$1" ]; }
rc_not0() { [ "$_rc" -ne 0 ]; }
out_has() { grep -q -- "$1" "$T/out"; }
calls_have() { grep -qF -- "$1" "$STUB/calls"; }
calls_re() { grep -q -- "$1" "$STUB/calls"; }
calls_lack() { ! grep -qF -- "$1" "$STUB/calls"; }
count() { grep -cF -- "$1" "$STUB/calls" || true; }
sleeps() { [ -f "$STUB/sleeps" ] || return 0; tr '\n' ' ' < "$STUB/sleeps" | sed 's/ $//'; }
seq_file() { printf '%s\n' "$@" > "$STUB/$F"; }

REF=public.ecr.aws/alias/tie@sha256:45c7646a
NOSIG='no signatures found'
NOATT='no matching attestations: '
HARDSIG='no matching signatures: none of the expected identities matched what was in the certificate, got subjects [https://github.com/other/repo/.github/workflows/x.yml@refs/heads/main] with issuer https://token.actions.githubusercontent.com'
HARDATT='no matching attestations: none of the expected identities matched what was in the certificate'

# --- verify.sh -------------------------------------------------------------
reset; F=cosign.verify seq_file "$NOSIG" "$NOSIG" ok; F=cosign.att seq_file ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: signature late, found on the third try" rc_is 0
check "verify: waited 5 then 10 s" [ "$(sleeps)" = "5 10" ]
check "verify: says it is waiting" out_has "not there yet"

reset; F=cosign.verify seq_file ok; F=cosign.att seq_file "$NOATT" "$NOATT" "$NOATT" ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: attestation late (the 0.5.0 case), found" rc_is 0
check "verify: waited 5 10 20 s for it" [ "$(sleeps)" = "5 10 20" ]
check "verify: printed the predicate" out_has '"row": "stub"'

reset; F=cosign.verify seq_file ok; F=cosign.att seq_file "$NOATT"
runs env VERIFY_WAIT=60 sh "$D/verify.sh" "$REF"
check "verify: attestation never comes: fails" rc_not0
check "verify: spent exactly VERIFY_WAIT=60 s waiting" [ "$(sleeps)" = "5 10 20 25" ]
check "verify: says how long it waited" out_has "after waiting 60 s"

reset; F=cosign.verify seq_file "$HARDSIG"; F=cosign.att seq_file ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: another signer fails at once" rc_not0
check "verify: no wait for another signer" [ -z "$(sleeps)" ]
check "verify: no attestation check after a bad signature" calls_lack verify-attestation

reset; F=cosign.verify seq_file ok; F=cosign.att seq_file "$HARDATT"
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: attestation by another signer fails at once" rc_not0
check "verify: no wait for it" [ -z "$(sleeps)" ]

reset; F=cosign.verify seq_file ok; F=cosign.att seq_file 'none of the attestations matched the predicate type: https://github.com/jpr5/llm.asm/attestations/model/v1, found: https://slsa.dev/provenance/v1'
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: another predicate type fails at once" rc_not0
check "verify: no wait for another predicate type" [ -z "$(sleeps)" ]

reset; F=cosign.verify seq_file 'GET https://public.ecr.aws/v2/alias/tie/manifests/sha256-45c7646a.sig: unexpected status code 503 Service Unavailable' ok; F=cosign.att seq_file ok
runs env VERIFY_WAIT=30 sh "$D/verify.sh" "$REF"
check "verify: HTTP 503 is waited out" rc_is 0

reset; F=cosign.verify seq_file "$NOSIG" ok; F=cosign.att seq_file ok
runs sh "$D/verify.sh" "$REF"
check "verify: without VERIFY_WAIT nothing is waited for" rc_not0
check "verify: no sleep without VERIFY_WAIT" [ -z "$(sleeps)" ]

reset
runs env VERIFY_WAIT=300 sh "$D/verify.sh" --dry-run "$REF"
check "verify --dry-run" rc_is 0
check "verify --dry-run: no cosign call" calls_lack "cosign"
check "verify --dry-run: says it would wait" out_has "tried again for up to 300 s"

# --- build-push.sh ---------------------------------------------------------
W="$T/qwen3-0.6b-q8_0.asmbin"
head -c 5000 /dev/zero > "$W"
SHA=$(sha256sum "$W" | cut -d ' ' -f 1)
ROW=qwen3-0.6b-q8_0
WORK="$R/build/dist/$ROW"
OLD=sha256:$(printf '%064d' 1)
RUNURL=https://github.com/jpr5/llm.asm/actions/runs/42
EXACT='^https://github\.com/jpr5/llm\.asm/\.github/workflows/release\.yml@refs/tags/v0\.5\.0$'
image_json() {  # image_json REVISION RUNLABEL
	_extra=""; [ -z "$2" ] || _extra=",\"io.github.jpr5.tie.build.run\":\"$2\""
	_l="{\"org.opencontainers.image.revision\":\"$1\",\"org.opencontainers.image.version\":\"0.5.0\",\"io.github.jpr5.tie.model.sha256\":\"$SHA\"$_extra}"
	printf '{"linux/amd64":{"os":"linux","architecture":"amd64","config":{"Labels":%s}},"linux/arm64":{"os":"linux","architecture":"arm64","config":{"Labels":%s}},"unknown/unknown":{"os":"unknown","architecture":"unknown","config":{}}}\n' "$_l" "$_l" > "$STUB/docker.image.json"
	echo "$OLD" > "$STUB/docker.digest"
}
bp() { runs env WEIGHTS="$W" "$@" sh "$D/build-push.sh" "$ROW" server; }

reset
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com
check "build-push: no tag: built" rc_is 0
check "build-push: no tag: make ran" calls_have "make -C"
check "build-push: digest of the build recorded" [ "$(cat "$WORK/server.digest" 2>/dev/null)" = "sha256:$(printf '%064d' 7)" ]
check "build-push: model.json written" [ -s "$WORK/server.model.json" ]
check "build-push: the run's label set" grep -q "^label io.github.jpr5.tie.build.run=$RUNURL\$" "$STUB/labels"
check "build-push: default: no attestation in the image" calls_have "ATTEST=0"
check "build-push: default: label build.attest=0" grep -qx "label io.github.jpr5.tie.build.attest=0" "$STUB/labels"
check "build-push: default: the notice names no other module" sh -c '! grep -q go-tpm "$1"' - "$WORK/licenses-server/NOTICE.TXT"

reset
bp ATTEST=1
check "build-push ATTEST=1: built" rc_is 0
check "build-push ATTEST=1: passed to make" calls_have "ATTEST=1"
check "build-push ATTEST=1: label build.attest=1" grep -qx "label io.github.jpr5.tie.build.attest=1" "$STUB/labels"
check "build-push ATTEST=1: the notice names go-tpm" grep -q "go-tpm" "$WORK/licenses-server/NOTICE.TXT"

reset
bp ATTEST=yes
check "build-push ATTEST=yes: refused" rc_not0
check "build-push ATTEST=yes: no build" calls_lack "make -C"

reset; image_json "$REV" "$RUNURL"
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com
check "build-push: tag of an earlier attempt of this run: taken up" rc_is 0
check "build-push: taken up without a build" calls_lack "make -C"
check "build-push: taken up without asking cosign" calls_lack "cosign"
check "build-push: existing digest recorded" [ "$(cat "$WORK/server.digest" 2>/dev/null)" = "$OLD" ]
check "build-push: model.json for sign.sh" grep -q "\"sha256\":\"$SHA\"" "$WORK/server.model.json"

reset; image_json "$REV" ""; F=cosign.verify seq_file ok
bp CERT_IDENTITY_REGEXP="$EXACT"
check "build-push: tag signed by this ref's workflow: taken up" rc_is 0
check "build-push: signature checked with this ref's identity" calls_have "cosign verify --certificate-identity-regexp $EXACT"
check "build-push: signature checked on the canonical digest" calls_have "ghcr.io/jpr5/tie@$OLD"
check "build-push: signed tag: no build" calls_lack "make -C"

reset; image_json "$REV" ""; F=cosign.verify seq_file "$NOSIG"
bp CERT_IDENTITY_REGEXP="$EXACT"
check "build-push: tag neither signed nor of this run: refused" rc_not0
check "build-push: refused: no build" calls_lack "make -C"
check "build-push: refused: says the tag is not moved" out_has "a version tag is not moved"
check "build-push: refused: no digest recorded" [ ! -s "$WORK/server.digest" ]

reset; image_json "$REV" "https://github.com/jpr5/llm.asm/actions/runs/41"; F=cosign.verify seq_file "$HARDSIG"
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com CERT_IDENTITY_REGEXP="$EXACT"
check "build-push: tag of another run, signed by someone else: refused" rc_not0

reset; image_json "0000000000000000000000000000000000000000" "$RUNURL"; F=cosign.verify seq_file ok
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com
check "build-push: tag of another commit: refused even if signed and of this run" rc_not0
check "build-push: says which label differs" out_has "org.opencontainers.image.revision"

reset; image_json "$REV" "$RUNURL"
bp FORCE_TAG=1
check "build-push: FORCE_TAG=1 builds over an existing tag" calls_have "make -C"

reset
bp DRY_RUN=1
check "build-push --dry-run" rc_is 0
check "build-push --dry-run: no build" calls_lack "make -C"
check "build-push --dry-run: explains the take-up" out_has "take up its digest"

# --- publish-aws.sh --------------------------------------------------------
if command -v mkfs.fat >/dev/null && command -v mcopy >/dev/null && command -v sgdisk >/dev/null && command -v mtype >/dev/null; then
	mkimg() {  # mkimg NAME CFGLINE...: a small raw image with that LLM.CFG, and its .sha256
		_n=$1; shift
		printf '%s\n' mode=server model=MODEL.BIN port=8080 name=qwen3-0.6b "$@" > "$T/llm.cfg"
		head -c 4096 /dev/zero > "$T/efi"
		sh "$R/aarch64/baremetal/mkimage.sh" "$T/$_n" "$T/efi" "$T/llm.cfg" >/dev/null
		(cd "$T" && sha256sum "$_n" > "$_n.sha256")
	}
	mkimg tie-qwen3-0.6b-q8_0-v0.5.0-arm64.img
	mkimg token.img token=s3cret
	mkimg open.img metadata=off
	IMGF="$T/tie-qwen3-0.6b-q8_0-v0.5.0-arm64.img"
	ISHA=$(cut -d ' ' -f 1 < "$IMGF.sha256")
	pa() { runs env IMG="$IMGF" BUCKET=b "$@" sh "$D/publish-aws.sh" "$ROW"; }

	reset; pa
	check "publish-aws: without PUBLISH=yes: status 2" rc_is 2
	check "publish-aws: without PUBLISH=yes: no aws call" [ ! -s "$STUB/calls" ]
	check "publish-aws: plan names the raw image's sha256" out_has "raw image sha256 $ISHA"

	reset; pa DRY_RUN=1 UNBLOCK_PUBLIC_AMIS=yes PUBLISH_REGIONS="us-west-2 us-east-1"
	check "publish-aws --dry-run" rc_is 0
	check "publish-aws --dry-run: no aws call" [ ! -s "$STUB/calls" ]
	check "publish-aws --dry-run: shows the unblock command" out_has "disable-image-block-public-access"
	check "publish-aws --dry-run: IMDSv2 only" out_has "imds-support v2.0"

	reset; echo block-new-sharing > "$STUB/bpa.us-east-1"
	pa PUBLISH=yes PUBLISH_REGIONS="us-east-1 us-west-2"
	check "publish-aws: blocked region without UNBLOCK_PUBLIC_AMIS: stops" rc_not0
	check "publish-aws: stops before anything is created" calls_lack "s3 cp"
	check "publish-aws: account setting untouched" calls_lack "disable-image-block-public-access"
	check "publish-aws: names the blocked region" out_has "us-east-1"

	reset; echo block-new-sharing > "$STUB/bpa.us-east-1"
	pa PUBLISH=yes UNBLOCK_PUBLIC_AMIS=yes PUBLISH_REGIONS="us-east-1 us-west-2"
	check "publish-aws: with UNBLOCK_PUBLIC_AMIS=yes: published" rc_is 0
	check "publish-aws: unblocked the blocked region only" [ "$(count disable-image-block-public-access)" = 1 ]
	check "publish-aws: unblocked us-east-1" calls_have "disable-image-block-public-access --region us-east-1"
	check "publish-aws: waited until unblocked before the upload" sh -c "grep -n . '$STUB/calls' | awk '/disable-image-block/{d=\$0} /s3 cp/{s=\$0} END{exit !(d && s && (d+0) < (s+0))}'"
	check "publish-aws: registered arm64 UEFI ENA" calls_re "register-image .*--architecture arm64 --boot-mode uefi --ena-support"
	check "publish-aws: IMDSv2 only" calls_have "--imds-support v2.0"
	check "publish-aws: description has the sha256" calls_have "raw image sha256 $ISHA"
	check "publish-aws: home AMI available before the copy" sh -c "grep -n . '$STUB/calls' | awk '/describe-images --region us-west-2 --image-ids ami-home/{if(!w)w=\$0+0} /copy-image/{c=\$0+0} END{exit !(w && c && w < c)}'"
	check "publish-aws: copied to us-east-1" calls_have "copy-image --region us-east-1 --source-region us-west-2 --source-image-id ami-home"
	check "publish-aws: both made public" [ "$(count 'launch-permission Add=[{Group=all}]')" = 2 ]
	check "publish-aws: AMI list written" grep -q "^us-east-1 ami-us-east-1\$" "$IMGF.aws.txt"
	check "publish-aws: AMI list names the owner and the sha256" grep -q "owner account 111122223333" "$IMGF.aws.txt"
	check "publish-aws: S3 object removed" calls_have "s3 rm s3://b/dist/"
	check "publish-aws: read the public AMI quota in each region" [ "$(count 'get-service-quota')" = 2 ]
	check "publish-aws: counted public AMIs, deprecated included" calls_re "describe-images --region us-east-1 --owners self --include-deprecated --filters Name=is-public,Values=true"
	check "publish-aws: deprecation time on both AMIs" [ "$(count 'enable-image-deprecation')" = 2 ]
	check "publish-aws: deprecation on the copy" calls_re "enable-image-deprecation --region us-east-1 --image-id ami-us-east-1 --deprecate-at 20[0-9][0-9]-[01][0-9]-[0-3][0-9]T[0-2][0-9]:[0-5][0-9]:00Z"
	check "publish-aws: deprecation about a year out" sh -c "y=\$(grep -o 'deprecate-at 20[0-9][0-9]' '$STUB/calls' | head -1 | cut -c14-); [ \"\$y\" -ge \$((\$(date -u +%Y) + 1)) ]"
	rm -f "$IMGF.aws.txt"

	reset; echo 4 > "$STUB/public.us-east-1"
	pa PUBLISH=yes PUBLISH_REGIONS="us-west-2 us-east-1"
	check "publish-aws: quota 5, 4 public: published" rc_is 0
	check "publish-aws: names count and quota" out_has "us-east-1: 4 public AMIs of a quota of 5"
	rm -f "$IMGF.aws.txt"

	reset; echo 5 > "$STUB/public.us-east-1"
	pa PUBLISH=yes PUBLISH_REGIONS="us-west-2 us-east-1"
	check "publish-aws: public AMI quota full: stops" rc_not0
	check "publish-aws: quota full: nothing created" calls_lack "s3 cp"
	check "publish-aws: quota full: no import" calls_lack "import-snapshot"
	check "publish-aws: quota full: names region, count and quota" out_has "us-east-1 (5 of 5)"
	check "publish-aws: quota full: says what to do" out_has "Service Quotas"

	reset; echo 5 > "$STUB/public.us-east-1"; echo 500.0 > "$STUB/quota.us-east-1"
	pa PUBLISH=yes PUBLISH_REGIONS="us-west-2 us-east-1"
	check "publish-aws: raised quota (500.0): published" rc_is 0
	rm -f "$IMGF.aws.txt"

	reset; echo FAIL > "$STUB/quota.us-west-2"; echo 5 > "$STUB/public.us-west-2"
	pa PUBLISH=yes
	check "publish-aws: quota unreadable: assumes 5 and stops at 5" rc_not0
	check "publish-aws: quota unreadable: says so" out_has "quota not readable"
	check "publish-aws: quota unreadable: nothing created" calls_lack "s3 cp"

	reset; pa PUBLISH=yes DEPRECATE_AFTER_DAYS=0
	check "publish-aws: DEPRECATE_AFTER_DAYS=0: published" rc_is 0
	check "publish-aws: DEPRECATE_AFTER_DAYS=0: no deprecation call" calls_lack "enable-image-deprecation"
	rm -f "$IMGF.aws.txt"

	reset; pa PUBLISH=yes DEPRECATE_AFTER_DAYS=soon
	check "publish-aws: DEPRECATE_AFTER_DAYS not a number: refused" rc_not0
	check "publish-aws: DEPRECATE_AFTER_DAYS bad: no aws call" [ ! -s "$STUB/calls" ]

	reset; echo 5 > "$STUB/public.us-west-2"
	pa PUBLISH=yes VISIBILITY=private
	check "publish-aws: private: no quota check" calls_lack "get-service-quota"
	check "publish-aws: private: published although the public quota is full" rc_is 0
	check "publish-aws: private: still deprecated" calls_have "enable-image-deprecation"
	rm -f "$IMGF.aws.txt"

	reset; echo True > "$STUB/ebd.us-east-1"
	pa PUBLISH=yes UNBLOCK_PUBLIC_AMIS=yes PUBLISH_REGIONS="us-east-1"
	check "publish-aws: EBS encryption by default in a region: stops" rc_not0
	check "publish-aws: encryption by default: nothing created" calls_lack "s3 cp"

	reset; echo True > "$STUB/encrypted"
	pa PUBLISH=yes
	check "publish-aws: encrypted snapshot: stops" rc_not0
	check "publish-aws: encrypted snapshot: no AMI" calls_lack "register-image"

	reset; runs env IMG="$T/token.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "publish-aws: image with token=: refused" rc_not0
	check "publish-aws: image with token=: no aws call" [ ! -s "$STUB/calls" ]

	reset; runs env IMG="$T/open.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "publish-aws: image with metadata=off and no token: refused" rc_not0
	check "publish-aws: metadata=off: no aws call" [ ! -s "$STUB/calls" ]

	reset; pa PUBLISH=yes AMI_ID=ami-tried PUBLISH_REGIONS="us-west-2 eu-west-1"
	check "publish-aws: AMI_ID: published" rc_is 0
	check "publish-aws: AMI_ID: no upload" calls_lack "s3 cp"
	check "publish-aws: AMI_ID: no new registration" calls_lack "register-image"
	check "publish-aws: AMI_ID: copied" calls_have "copy-image --region eu-west-1 --source-region us-west-2 --source-image-id ami-tried"
	check "publish-aws: AMI_ID: made public" calls_have "modify-image-attribute --region us-west-2 --image-id ami-tried"
	rm -f "$IMGF.aws.txt"

	reset; pa PUBLISH=yes VISIBILITY=private
	check "publish-aws: private: registered" calls_have "register-image"
	check "publish-aws: private: never public" calls_lack "Group=all"
	check "publish-aws: private: account setting not read" calls_lack "image-block-public-access"

	# --- raw-image.sh ----------------------------------------------------------
	RAWW="$T/raw-weights.asmbin"
	head -c 5000 /dev/urandom > "$RAWW"
	RAWD="$WORK/raw"
	RI="$RAWD/tie-$ROW-v0.5.0-arm64.img"
	ri() { runs env WEIGHTS="$RAWW" "$@" sh "$D/raw-image.sh" "$ROW"; }
	cfg_has() { MTOOLS_SKIP_CHECK=1 mtype -i "$RI@@1048576" ::/LLM.CFG | grep -q "$1"; }
	up() { : > "$STUB/calls"; runs env WEIGHTS="$RAWW" STEPS=upload sh "$D/raw-image.sh" "$ROW"; }

	reset; ri DRY_RUN=1 STEPS="build pack sign upload"
	check "raw-image --dry-run: all steps" rc_is 0
	check "raw-image --dry-run: no build, no gh, no cosign" [ ! -s "$STUB/calls" ]
	check "raw-image --dry-run: LLM.CFG without a token" out_has "LLM.CFG gets no token"
	check "raw-image --dry-run: shows the gzip" out_has "gzip -9 -n"

	reset; ri STEPS="build pack"
	check "raw-image build pack" rc_is 0
	check "raw-image: built through make baremetal-a64" calls_have "baremetal-a64 BM_ENGINE=asmllm"
	check "raw-image: image" [ -s "$RI" ]
	check "raw-image: manifest" [ -s "$RI.json" ]
	check "raw-image: checksum matches" [ "$(cut -d ' ' -f 1 < "$RI.sha256")" = "$(sha256sum "$RI" | cut -d ' ' -f 1)" ]
	check "raw-image: .gz checksum names the .gz" grep -q "  tie-$ROW-v0.5.0-arm64.img.gz\$" "$RI.gz.sha256"
	check "raw-image: .gz checksum matches" [ "$(cut -d ' ' -f 1 < "$RI.gz.sha256")" = "$(sha256sum "$RI.gz" | cut -d ' ' -f 1)" ]
	check "raw-image: .gz unpacks to the image" [ "$(gzip -dc "$RI.gz" | sha256sum | cut -d ' ' -f 1)" = "$(cut -d ' ' -f 1 < "$RI.sha256")" ]
	check "raw-image: LLM.CFG has no token" sh -c "! (MTOOLS_SKIP_CHECK=1 mtype -i '$RI@@1048576' ::/LLM.CFG | grep -q '^token')"
	check "raw-image: LLM.CFG leaves the metadata lookup on" sh -c "! (MTOOLS_SKIP_CHECK=1 mtype -i '$RI@@1048576' ::/LLM.CFG | grep -q '^metadata')"
	check "raw-image: LLM.CFG serves the model" cfg_has '^mode=server'
	check "raw-image: licences on the volume" sh -c "MTOOLS_SKIP_CHECK=1 mdir -b -i '$RI@@1048576' ::/LICENSES | grep -q NOTICE.TXT"
	check "raw-image: manifest says no token" grep -q '"token_baked":false' "$RI.json"

	runs env WEIGHTS="$RAWW" STEPS=sign sh "$D/raw-image.sh" "$ROW"
	check "raw-image sign outside Actions without a key: refused" rc_not0
	runs env WEIGHTS="$RAWW" STEPS=sign ACTIONS_ID_TOKEN_REQUEST_URL=https://stub.invalid sh "$D/raw-image.sh" "$ROW"
	check "raw-image sign (keyless in Actions)" rc_is 0
	check "raw-image sign: the .img" calls_have "sign-blob --yes --bundle $RI.sigstore.json $RI"
	check "raw-image sign: the .img.gz" calls_have "sign-blob --yes --bundle $RI.gz.sigstore.json $RI.gz"

	rm -f "$STUB/gh.release"; up
	check "raw-image upload: no release yet" rc_is 0
	check "raw-image upload: draft created for the tag" calls_have "release create v0.5.0 --repo jpr5/llm.asm --draft --verify-tag"
	check "raw-image upload: the .gz and what checks it" calls_have "release upload v0.5.0 --repo jpr5/llm.asm $RI.gz $RI.gz.sha256 $RI.sha256 $RI.json $RI.gz.sigstore.json $RI.sigstore.json"
	check "raw-image upload: both bundles checked" [ "$(count verify-blob)" = 2 ]
	check "raw-image upload: not the unpacked image" calls_lack "$RI "

	printf 'true\ntie-%s-v0.5.0-arm64.img.gz\n' "$ROW" > "$STUB/gh.release"; up
	check "raw-image upload to a draft: replaces" rc_is 0
	check "raw-image upload to a draft: --clobber" calls_have "release upload v0.5.0 --repo jpr5/llm.asm --clobber"
	check "raw-image upload to a draft: no new release" calls_lack "release create"

	printf 'false\nother.txt\n' > "$STUB/gh.release"; up
	check "raw-image upload to a published release without those files" rc_is 0
	check "raw-image upload to a published release: no --clobber" calls_lack "--clobber"

	printf 'false\ntie-%s-v0.5.0-arm64.img.json\n' "$ROW" > "$STUB/gh.release"; up
	check "raw-image upload: a published asset is not replaced" rc_not0
	check "raw-image upload: refused before any upload" calls_lack "release upload"
	rm -f "$STUB/gh.release"

	printf 'other\n' | gzip -n > "$RI.gz"
	(cd "$RAWD" && sha256sum "$(basename "$RI").gz" > "$(basename "$RI").gz.sha256")
	rm -f "$RI.gz.sigstore.json"; up
	check "raw-image upload: a .gz that is not the image: refused" rc_not0
	check "raw-image upload: says so" out_has "does not unpack"
	check "raw-image upload: nothing uploaded" calls_lack "release upload"

	printf 'tok3n\n' > "$T/token"
	reset; ri STEPS="build pack" BAKE_TOKEN=yes TOKEN_FILE="$T/token"
	check "raw-image: private build with a token" rc_is 0
	check "raw-image: the token is in LLM.CFG" cfg_has '^token=tok3n'
	up
	check "raw-image upload: image with token=: refused" rc_not0
	check "raw-image upload: names the token line" out_has "token= line"
	check "raw-image upload: token image: no gh call" calls_lack "gh release"

	reset; ri STEPS="build pack"
	sh "$D/set-config.sh" "$RI" metadata=off >/dev/null
	(cd "$RAWD" && sha256sum "$(basename "$RI")" > "$(basename "$RI").sha256")
	gzip -9 -n -c "$RI" > "$RI.gz"
	(cd "$RAWD" && sha256sum "$(basename "$RI").gz" > "$(basename "$RI").gz.sha256")
	up
	check "raw-image upload: metadata=off without a token: refused" rc_not0
	check "raw-image upload: metadata=off: no gh call" calls_lack "gh release"

	# --- raw-image.sh and publish-aws.sh: the x86-64 image ---------------------
	RX="$RAWD/tie-$ROW-v0.5.0-amd64.img"
	reset; ri RAW_ARCH=amd64 STEPS="build pack"
	check "raw-image amd64: built" rc_is 0
	check "raw-image amd64: through make baremetal-x86" calls_have "baremetal-x86 BMX_ENGINE=asmllm"
	check "raw-image amd64: not the arm64 build" calls_lack "baremetal-a64"
	check "raw-image amd64: image named amd64" [ -s "$RX" ]
	check "raw-image amd64: boots BOOTX64.EFI" sh -c "MTOOLS_SKIP_CHECK=1 mdir -b -i '$RX@@1048576' ::/EFI/BOOT | grep -q BOOTX64.EFI"
	check "raw-image amd64: exact mode in LLM.CFG" sh -c "MTOOLS_SKIP_CHECK=1 mtype -i '$RX@@1048576' ::/LLM.CFG | grep -qx 'engine=--exact'"
	check "raw-image amd64: manifest says amd64" grep -q '"arch":"amd64"' "$RX.json"
	check "raw-image amd64: .gz checksum names it" grep -q "  tie-$ROW-v0.5.0-amd64.img.gz\$" "$RX.gz.sha256"
	check "raw-image arm64: manifest says arm64" sh -c "! [ -f '$RI.json' ] || grep -q '\"arch\":\"arm64\"' '$RI.json'"
	reset; runs env WEIGHTS="$RAWW" RAW_ARCH=riscv sh "$D/raw-image.sh" "$ROW"
	check "raw-image: an unknown RAW_ARCH: refused" rc_not0
	reset; runs env WEIGHTS="$RAWW" RAW_ARCH=amd64 sh "$D/raw-image.sh" kev-4b-q8_0
	check "raw-image: a row without a raw form: refused" rc_not0

	reset; ri RAW_ARCH=amd64 STEPS="build pack"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 BUCKET=b PUBLISH=yes VISIBILITY=private sh "$D/publish-aws.sh" "$ROW"
	check "publish-aws amd64: registered" rc_is 0
	check "publish-aws amd64: x86_64 UEFI ENA" calls_re "register-image .*--architecture x86_64 --boot-mode uefi --ena-support"
	check "publish-aws amd64: AMI named amd64" calls_have "--name tie-$ROW-v0.5.0-amd64"
	check "publish-aws amd64: uploads the amd64 image" calls_have "s3 cp $RX "
	reset; ri RAW_ARCH=amd64 STEPS="build pack"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 SUBSCRIPTION=s PUBLISH=yes VISIBILITY=private sh "$D/publish-azure.sh" "$ROW"
	check "publish-azure amd64: published" rc_is 0
	check "publish-azure amd64: x64 generation 2 definition" calls_re "sig image-definition create .*--gallery-image-definition tie-[a-z0-9-]*-amd64 .*--hyper-v-generation V2 --architecture x64"
	check "publish-azure amd64: its own sku" calls_have "--sku $ROW-amd64 "
	reset; ri RAW_ARCH=amd64 STEPS="build pack"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 GCP_PROJECT=p PUBLISH=yes VISIBILITY=private sh "$D/publish-gcp.sh" "$ROW"
	check "publish-gcp amd64: published" rc_is 0
	check "publish-gcp amd64: X86_64 UEFI image, no gVNIC feature" calls_re "compute images create tie-[a-z0-9-]*-v0-5-0-amd64 .*--architecture X86_64 --guest-os-features UEFI_COMPATIBLE --family"
	check "publish-gcp amd64: family ends in -amd64" calls_re "--family [^ ]*-amd64 "

	# cfg_gate: CR ends a line (platform/cfg.s reads it so); no readable LLM.CFG
	mkimg crtoken.img "$(printf 'trace=0\rtoken=s3cret')"
	reset; runs env IMG="$T/crtoken.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "cfg_gate: token= after a CR: refused" rc_not0
	check "cfg_gate: CR token: no aws call" [ ! -s "$STUB/calls" ]
	head -c 65536 /dev/zero > "$T/nofat.img"; (cd "$T" && sha256sum nofat.img > nofat.img.sha256)
	reset; runs env IMG="$T/nofat.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "cfg_gate: no readable LLM.CFG: refused" rc_not0
	check "cfg_gate: says so" out_has "cannot read LLM.CFG"
else
	echo "test.sh: publish-aws.sh and raw-image.sh parts skipped (needs mkfs.fat, mtools, sgdisk)"
fi


# --- fetch-weights.sh: Kev rows from a pin file -------------------------------
mkdir -p "$D/pins"
cat > "$R/scripts/export_weights.py" <<'EOF'
import sys
a = sys.argv[1:]
out = a[a.index("--out") + 1]
open(sys.argv[0] + ".args", "w").write(" ".join(a))
open(out, "wb").write(b"export")
open(out + ".kev", "wb").write(b"head")
EOF
HF=https://huggingface.co
BASEC=1001bb4d826a52d1f399e183466143f4da7b741b   # the revision models.tsv pins for kev-4b
KEVC=cccccccccccccccccccccccccccccccccccccccc
pin() {  # pin REPO COMMIT FILE: a pin line for what the stand-in curl writes
	printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(printf '%s\n' "$HF/$1/resolve/$2/$3" | sha256sum | cut -d ' ' -f 1)"
}
KP="$D/pins/kev-4b-q8_0.tsv"
goodpins() {
	{ echo "# test"
	  pin Qwen/Qwen3.5-4B-Base "$BASEC" config.json
	  pin Qwen/Qwen3.5-4B-Base "$BASEC" model-00001-of-00002.safetensors
	  pin jaredpalmer/kev-4b "$KEVC" head.pt
	  pin jaredpalmer/kev-4b "$KEVC" adapter_model.safetensors; } > "$KP"
}
fw() { runs env GITHUB_ENV="$T/ghenv" sh "$D/fetch-weights.sh" kev-4b-q8_0; }
KW="$R/build/dist/kev-4b-q8_0/weights/kev-4b-q8_0.asmbin"

for r in kev-4b-q8_0 kev-0.8b-q8_0 qwen3-embedding-0.6b-q8_0 qwen3-reranker-0.6b-q8_0; do
	reset; runs sh "$D/fetch-weights.sh" --dry-run "$r"
	check "fetch-weights: the pin file of $r is valid" rc_is 0
	check "fetch-weights: $r: the export is pinned" out_has "check sha256 [0-9a-f]\{64\} of .*/$r.asmbin\$"
	check "fetch-weights: $r: no download in a dry run" calls_lack "curl"
done
reset; runs sh "$D/fetch-weights.sh" --dry-run kev-4b-q8_0
check "fetch-weights: kev-4b: the export's head file is pinned" out_has "check sha256 d2049279.* of .*/kev-4b-q8_0.asmbin.kev\$"

reset; rm -f "$KP"; fw
check "fetch-weights kev: no pin file: status 3" rc_is 3
check "fetch-weights kev: names the pin file" out_has "pins/kev-4b-q8_0.tsv"

reset; goodpins; : > "$T/ghenv"; fw
check "fetch-weights kev: pinned" rc_is 0
check "fetch-weights kev: base at its commit" calls_have "$HF/Qwen/Qwen3.5-4B-Base/resolve/$BASEC/model-00001-of-00002.safetensors"
check "fetch-weights kev: Kev at its commit" calls_have "$HF/jaredpalmer/kev-4b/resolve/$KEVC/head.pt"
check "fetch-weights kev: exported with --kev" grep -qF -- "--kev $R/build/dist/kev-4b-q8_0/src/kev --out $KW" "$R/scripts/export_weights.py.args"
check "fetch-weights kev: model" [ -s "$KW" ]
check "fetch-weights kev: head" [ -s "$KW.kev" ]
check "fetch-weights kev: downloads removed" [ ! -d "$R/build/dist/kev-4b-q8_0/src" ]
check "fetch-weights kev: WEIGHTS for the next steps" grep -qx "WEIGHTS=$KW" "$T/ghenv"
check "fetch-weights kev: base revision for the notice and labels" grep -qx "MODEL_REVISION=$BASEC" "$T/ghenv"
check "fetch-weights kev: Kev revision for the notice and labels" grep -qx "EXTRA_REVISION=$KEVC" "$T/ghenv"

reset; goodpins; printf 'export\t-\tkev-4b-q8_0.asmbin\t%s\n' "$(printf 'export' | sha256sum | cut -d ' ' -f 1)" >> "$KP"; fw
check "fetch-weights kev: export pin that matches" rc_is 0
reset; goodpins; printf 'export\t-\tkev-4b-q8_0.asmbin\t%064d\n' 0 >> "$KP"; fw
check "fetch-weights kev: export pin that does not match: refused" rc_not0

reset; goodpins; printf 'export\t-\tkev-4b-q8_0.asmbin.kev\t%064d\n' 0 >> "$KP"; fw
check "fetch-weights kev: head pin that does not match: refused" rc_not0
check "fetch-weights kev: says which file" out_has "kev-4b-q8_0.asmbin.kev: sha256 is"

reset; goodpins; printf 'Qwen/Qwen3.5-4B-Base\t%s\ttokenizer_config.json\t-\n' "$BASEC" >> "$KP"; fw
check "fetch-weights kev: a file without sha256 and no export pin: refused" rc_not0
check "fetch-weights kev: no export pin: refused before any download" calls_lack "curl"

reset; goodpins; printf 'Qwen/Qwen3.5-4B-Base\t%s\ttokenizer_config.json\t-\n' "$BASEC" >> "$KP"
printf 'export\t-\tkev-4b-q8_0.asmbin\t%s\n' "$(printf 'export' | sha256sum | cut -d ' ' -f 1)" >> "$KP"; fw
check "fetch-weights kev: a file without sha256 under an export pin" rc_is 0
check "fetch-weights kev: that file downloaded at its commit" calls_have "$HF/Qwen/Qwen3.5-4B-Base/resolve/$BASEC/tokenizer_config.json"

reset; goodpins; sed -i "3s/[0-9a-f]*\$/$(printf '%064d' 0)/" "$KP"; fw
check "fetch-weights kev: wrong sha256: refused" rc_not0
check "fetch-weights kev: wrong sha256: no export" [ ! -f "$KW" ]

reset; goodpins; pin someone/else "$KEVC" head.pt >> "$KP"; fw
check "fetch-weights kev: a third repository: refused" rc_not0
check "fetch-weights kev: refused before any download" calls_lack "curl"
reset; goodpins; pin jaredpalmer/kev-4b cccccccc x.json >> "$KP"; fw
check "fetch-weights kev: short commit: refused" rc_not0
reset; goodpins; pin jaredpalmer/kev-4b "$KEVC" ../x >> "$KP"; fw
check "fetch-weights kev: a path as file name: refused" rc_not0
check "fetch-weights kev: path: no download" calls_lack "curl"
reset; goodpins; pin jaredpalmer/kev-4b "$BASEC" y.json >> "$KP"; fw
check "fetch-weights kev: two commits of one repository: refused" rc_not0

reset; { pin Qwen/Qwen3.5-0.8B-Base "$BASEC" config.json; pin jaredpalmer/kev-0.8b "$KEVC" head.pt; } > "$D/pins/kev-0.8b-q8_0.tsv"
runs sh "$D/fetch-weights.sh" kev-0.8b-q8_0
check "fetch-weights kev: base commit other than models.tsv's: refused" rc_not0
check "fetch-weights kev: says which" out_has "models.tsv says dc7cdfe2"
rm -f "$D/pins/kev-0.8b-q8_0.tsv"

reset; goodpins
runs sh "$D/fetch-weights.sh" --dry-run kev-4b-q8_0
check "fetch-weights kev --dry-run" rc_is 0
check "fetch-weights kev --dry-run: no download" calls_lack "curl"
git -C "$R" checkout -q -- scripts/dist/pins   # the pin files of the tree again

# --- gguf and fetch rows: one pinned file ------------------------------------
GR=granite-3.1-2b-instruct-q8_0 GREPO=bartowski/granite-3.1-2b-instruct-GGUF GFILE=granite-3.1-2b-instruct-Q8_0.gguf
GC=dddddddddddddddddddddddddddddddddddddddd
GP="$D/pins/$GR.tsv"
GW="$R/build/dist/$GR/weights/$GFILE"
reset; pin "$GREPO" "$GC" "$GFILE" > "$GP"
runs env GITHUB_ENV="$T/ghenv-g" sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: from its pin file" rc_is 0
check "fetch-weights gguf: the file at its commit" calls_have "$HF/$GREPO/resolve/$GC/$GFILE"
check "fetch-weights gguf: the file" [ -s "$GW" ]
check "fetch-weights gguf: WEIGHTS for the next steps" grep -qx "WEIGHTS=$GW" "$T/ghenv-g"
check "fetch-weights gguf: the conversion's revision for the notice and labels" grep -qx "EXTRA_REVISION=$GC" "$T/ghenv-g"
reset; printf '%s\t%s\t%s\t%s\n' "$GREPO" "$GC" "$GFILE" "$(printf x | sha256sum | cut -d ' ' -f 1)" > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: wrong sha256: refused" rc_not0
check "fetch-weights gguf: wrong sha256: nothing kept" sh -c "[ ! -e '$GW' ] && [ ! -e '$GW.part' ]"
reset; pin "$GREPO" "$GC" "$GFILE" | sed 's/$/\t12/' > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: wrong size: refused" rc_not0
reset; pin someone/else "$GC" "$GFILE" > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: a repository other than the row's: refused" rc_not0
check "fetch-weights gguf: other repository: no download" calls_lack "curl"
reset; { pin "$GREPO" "$GC" "$GFILE"; pin "$GREPO" "$GC" x.gguf; } > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: two files: refused" rc_not0
git -C "$R" checkout -q -- scripts/dist/pins

FR=qwen3.6-35b-a3b-ud-q4_k_m
reset; runs sh "$D/fetch-weights.sh" "$FR"
check "fetch-weights fetch: nothing to download" rc_is 0
check "fetch-weights fetch: no download" calls_lack "curl"
check "fetch-weights fetch: no WEIGHTS" sh -c "! grep -q '^WEIGHTS=' '$T/out'"
reset; runs sh "$D/build-push.sh" --dry-run "$FR" server
check "build-push fetch: planned" rc_is 0
check "build-push fetch: the image without its model" out_has "SERVER_TARGET=server-fetch"
check "build-push fetch: the pinned URL baked in" out_has "MODEL_URL=https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
check "build-push fetch: its sha256 and size" sh -c "grep -q 'MODEL_SHA256=ac0e2c11' '$T/out' && grep -q 'MODEL_SIZE=22134528992' '$T/out'"
check "build-push fetch: the label of the model's sha256" out_has "model.sha256=ac0e2c11"
check "build-push fetch: no weights staged" sh -c "! grep -q '^+ stage' '$T/out'"
reset; runs sh "$D/build-push.sh" --dry-run "$FR" eval
check "build-push fetch: no eval image" rc_not0
reset; runs sh "$D/licenses.sh" --dry-run "$FR" server /x
check "licenses fetch: says the file is downloaded" out_has "Model file: not in this image"
check "licenses fetch: names the CA list's licence" out_has "MPL-2.0.TXT"
reset; runs sh "$D/licenses.sh" "phi-4-mini-instruct-q8_0" server "$T/lic-phi"
check "licenses: a model's own licence file" grep -q "Microsoft Corporation" "$T/lic-phi/WEIGHTS-LICENSE.TXT"
check "licenses: a model's own notice" grep -q "^Model weights: microsoft/Phi-4-mini-instruct (Microsoft)" "$T/lic-phi/NOTICE.TXT"

# --- build-push.sh: a Kev row names both revisions -----------------------------
reset; ROW=kev-4b-q8_0; WORK="$R/build/dist/$ROW"
printf 'm' > "$T/kev.asmbin"; printf 'h' > "$T/kev.asmbin.kev"
runs env WEIGHTS="$T/kev.asmbin" MODEL_REVISION="$BASEC" EXTRA_REVISION="$KEVC" sh "$D/build-push.sh" "$ROW" server
check "build-push kev: built" rc_is 0
check "build-push kev: base revision label" grep -qx "label io.github.jpr5.tie.model.upstream=Qwen/Qwen3.5-4B-Base@$BASEC" "$STUB/labels"
check "build-push kev: Kev revision label" grep -qx "label io.github.jpr5.tie.model.upstream.extra=jaredpalmer/kev-4b@$KEVC" "$STUB/labels"
check "build-push kev: head as KEV_HEAD" calls_have "KEV_HEAD=/model/model.asmbin.kev"
check "build-push kev: attestation names both revisions" grep -q "\"upstream_revision\":\"$BASEC\".*\"extra_upstream_revision\":\"$KEVC\"" "$WORK/server.model.json"
check "build-push kev: notice names the Kev commit" grep -qF "jaredpalmer/kev-4b (revision $KEVC)" "$WORK/licenses-server/NOTICE.TXT"
NT="$WORK/licenses-server/NOTICE.TXT"
check "kev notice: the base and its copyright" grep -qF "Qwen/Qwen3.5-4B-Base (revision $BASEC)" "$NT"
check "kev notice: Jared Palmer's copyright" grep -qx "  Copyright 2026 Jared Palmer" "$NT"
check "kev notice: the changes, 8-bit" grep -qF "quantized to 8 bits (Q8_0)" "$NT"
check "kev notice: not endorsed" grep -qF "Neither Alibaba Cloud nor Jared" "$NT"
check "kev notice: training data notice" grep -qF "No training or evaluation data is included in this image." "$NT"
check "kev notice: the datasets of the card" sh -c "for d in Yelp/yelp_review_full SetFit/amazon_reviews_multi_en fancyzhx/ag_news stanfordnlp/imdb SetFit/sst5 CogComp/trec google/boolq fancyzhx/dbpedia_14 nyu-mll/multi_nli legacy-datasets/banking77 bigcode/commitpackft nvidia/Aegis-AI-Content-Safety-Dataset-2.0 davidheineman/consumer-finance-complaints-large CodeReviewer FlakeFlagger; do grep -qF \"\$d\" '$NT' || exit 1; done"
check "kev notice: CC BY credits" sh -c "grep -q 'BANKING77: Casanueva et al.' '$NT' && grep -q 'CodeReviewer: Li et al.' '$NT' && grep -q 'FlakeFlagger: Alshammari, Morris, Hilton and Bell' '$NT' && grep -q 'Aegis 2.0 (now Nemotron Content Safety Dataset V2): Ghosh et al.' '$NT'"
check "kev notice: the Apache text beside it" [ -s "$WORK/licenses-server/APACHE-2.0.TXT" ]
check "kev notice: no field left unfilled" sh -c "! grep -q '@[A-Z_]*@' '$NT'"
runs env WEIGHTS="$T/kev.asmbin" sh "$D/build-push.sh" "$ROW" eval
check "build-push kev: no eval image" rc_not0

# --- public-amis.sh: order and quota ------------------------------------------------
img() { printf 'ami-%s\t%s\t111122223333\ttie 0.5.0, raw image sha256 %064d\n' "$4" "$5" 9 > "$STUB/img.$1.tie-$2-v0.5.0-$3"; }   # REGION ROW ARCH ID PUBLIC
reset
for a in arm64 amd64; do for m in 0.6b 1.7b; do img us-west-2 "qwen3-$m-q8_0" "$a" "$m$a" False; done; done
echo 2.0 > "$STUB/quota.us-west-2"; echo 0 > "$STUB/public.us-west-2"
runs env PUBLISH=yes GITHUB_STEP_SUMMARY="$T/summary" sh "$D/public-amis.sh" \
	qwen3-0.6b-q8_0:arm64 qwen3-1.7b-q8_0:arm64 qwen3-0.6b-q8_0:amd64 qwen3-1.7b-q8_0 2>/dev/null
check "public-amis: room for two: done" rc_is 0
check "public-amis: arm64 0.6B public" calls_have "--image-id ami-0.6barm64 --launch-permission"
check "public-amis: arm64 1.7B public" calls_have "--image-id ami-1.7barm64 --launch-permission"
check "public-amis: amd64 stays private when the quota is full" calls_lack "--image-id ami-0.6bamd64 --launch-permission"
check "public-amis: says so" grep -q "qwen3-0.6b-q8_0 amd64: private, quota full" "$T/summary"
check "public-amis: a row without :ARCH is arm64" [ "$(count 'Values=tie-qwen3-1.7b-q8_0-v0.5.0-arm64')" = 2 ]
check "public-amis: no list for a private AMI" [ ! -e "$R/build/dist/qwen3-0.6b-q8_0/raw/tie-qwen3-0.6b-q8_0-v0.5.0-amd64.img.aws.txt" ]
reset
img us-west-2 qwen3-0.6b-q8_0 amd64 x86 False
runs env PUBLISH=yes sh "$D/public-amis.sh" qwen3-0.6b-q8_0:amd64
check "public-amis: amd64 with room: public" calls_have "--image-id ami-x86 --launch-permission"
check "public-amis: amd64 list written" grep -q "^us-west-2 ami-x86\$" "$R/build/dist/qwen3-0.6b-q8_0/raw/tie-qwen3-0.6b-q8_0-v0.5.0-amd64.img.aws.txt"
reset; runs env PUBLISH=yes sh "$D/public-amis.sh" qwen3-0.6b-q8_0:x86
check "public-amis: unknown arch refused" rc_not0

# --- prune-amis.sh: newest two versions per row and arch ------------------------------
ami() { printf 'tie-%s-v%s-%s\t%s\t%s\t%s\t%s\t%s\n' "$2" "$3" "$4" "$5" "${6:-available}" "${7:-111122223333}" "${9:-False}" "${8:-}" >> "$STUB/amis.$1"; }   # REGION ROW VER ARCH ID [STATE OWNER SNAPS PUBLIC]
prune_fixture() {
	reset
	for v in 0.5.9 0.5.10 0.6.0; do ami us-west-2 qwen3-0.6b-q8_0 $v arm64 "ami-a$v" available 111122223333 "snap-a$v"; done
	ami us-west-2 qwen3-0.6b-q8_0 0.4.2 arm64 ami-old available 111122223333 snap-x,snap-shared
	echo ami-other > "$STUB/used.snap-shared"
	for v in 0.5.9 0.6.0; do ami us-west-2 qwen3-0.6b-q8_0 $v amd64 "ami-x$v"; done
	ami us-west-2 qwen3-1.7b-q8_0 0.5.7 arm64 ami-pending pending
	for v in 0.5.8 0.5.9; do ami us-west-2 qwen3-1.7b-q8_0 $v arm64 "ami-b$v"; done
	ami us-west-2 qwen3-0.6b-q8_0 0.6.0-rc1 arm64 ami-rc
	ami us-west-2 qwen3-0.6b-q8_0 0.3.0 arm64 ami-theirs available 999988887777 snap-t
	for v in 0.5.6 0.5.7 0.5.8; do ami us-east-1 qwen3-0.6b-q8_0 $v arm64 "ami-e$v" available 111122223333 "snap-e$v"; done
	echo snap-e0.5.6 > "$STUB/foreign"
}
pr() { runs env "$@" sh "$D/prune-amis.sh" us-west-2 us-east-1; }
prune_fixture; pr VERSION=0.5.9
check "prune-amis: without PUBLISH=yes: status 2" rc_is 2
check "prune-amis: without PUBLISH=yes: nothing removed" calls_lack "deregister-image"
check "prune-amis: plan names what goes" out_has "us-west-2: remove tie-qwen3-0.6b-q8_0-v0.4.2-arm64 ami-old"
prune_fixture; pr VERSION=0.5.9 DRY_RUN=1
check "prune-amis --dry-run" rc_is 0
check "prune-amis --dry-run: nothing removed" calls_lack "deregister-image"
check "prune-amis --dry-run: prints the command" out_has "+ aws ec2 deregister-image --region us-west-2 --image-id ami-old"
prune_fixture; pr VERSION=0.5.9 PUBLISH=yes GITHUB_STEP_SUMMARY="$T/summary"
check "prune-amis: done" rc_is 0
check "prune-amis: oldest version deregistered" calls_have "deregister-image --region us-west-2 --image-id ami-old"
check "prune-amis: its own snapshot deleted" calls_have "delete-snapshot --region us-west-2 --snapshot-id snap-x"
check "prune-amis: deregistered before its snapshot is deleted" sh -c "grep -n . '$STUB/calls' | awk '/deregister-image .*ami-old/{d=\$0+0} /delete-snapshot .*snap-x/{s=\$0+0} END{exit !(d && s && d < s)}'"
check "prune-amis: a snapshot another AMI uses is kept" calls_lack "delete-snapshot --region us-west-2 --snapshot-id snap-shared"
check "prune-amis: says why" out_has "snapshot snap-shared kept: used by ami-other"
check "prune-amis: 0.6.0 and 0.5.10 kept" sh -c "! grep -qE 'deregister-image .*(ami-a0.6.0|ami-a0.5.10)' '$STUB/calls'"
check "prune-amis: the release being published kept though third" calls_lack "--image-id ami-a0.5.9"
check "prune-amis: says it is kept for that" out_has "keep tie-qwen3-0.6b-q8_0-v0.5.9-arm64 ami-a0.5.9 (the release being published)"
check "prune-amis: architectures counted apart" sh -c "! grep -q 'deregister-image .*ami-x' '$STUB/calls'"
check "prune-amis: an AMI not available is left alone" calls_lack "ami-pending"
check "prune-amis: a version with a suffix is left alone" sh -c "! grep -q 'deregister-image .*ami-rc' '$STUB/calls' && grep -q 'name not PROJECT-ROW-vX.Y.Z-ARCH: tie-qwen3-0.6b-q8_0-v0.6.0-rc1-arm64' '$T/out'"
check "prune-amis: another owner's AMI is left alone" sh -c "! grep -qE 'ami-theirs|snap-t' '$STUB/calls'"
check "prune-amis: every region given" calls_have "deregister-image --region us-east-1 --image-id ami-e0.5.6"
check "prune-amis: a snapshot the account does not own is kept" calls_lack "--snapshot-id snap-e0.5.6"
check "prune-amis: newest two kept in the other region" sh -c "! grep -qE 'deregister-image .*(ami-e0.5.7|ami-e0.5.8)' '$STUB/calls'"
check "prune-amis: exactly two AMIs removed" [ "$(count 'deregister-image')" = 2 ]
check "prune-amis: summary" grep -q "deregistered tie-qwen3-0.6b-q8_0-v0.4.2-arm64 ami-old" "$T/summary"
prune_fixture; pr VERSION=0.6.0 PUBLISH=yes
check "prune-amis: 0.5.10 is newer than 0.5.9" calls_have "--image-id ami-a0.5.9"
check "prune-amis: 0.5.10 kept" calls_lack "--image-id ami-a0.5.10"
prune_fixture; echo ami-old > "$STUB/fail"; pr VERSION=0.5.9 PUBLISH=yes
check "prune-amis: a failed deregistration fails the run" rc_not0
check "prune-amis: its snapshots are kept" calls_lack "--snapshot-id snap-x"
check "prune-amis: the rest still done" calls_have "deregister-image --region us-east-1 --image-id ami-e0.5.6"
prune_fixture; pr VERSION=0.5.9 PUBLISH=yes KEEP=1
check "prune-amis: KEEP=1 keeps one version and the release" sh -c "grep -q 'image-id ami-a0.5.10' '$STUB/calls' && ! grep -qE 'image-id (ami-a0.6.0|ami-a0.5.9)' '$STUB/calls'"
pub_fixture() {   # 0.6.0 and 0.5.9 private (quota), 0.5.8 and 0.5.7 public, 0.5.6 private
	reset
	ami us-west-2 qwen3-0.6b-q8_0 0.6.0 arm64 ami-n60; ami us-west-2 qwen3-0.6b-q8_0 0.5.9 arm64 ami-n59
	ami us-west-2 qwen3-0.6b-q8_0 0.5.8 arm64 ami-p58 available 111122223333 snap-p58 True
	ami us-west-2 qwen3-0.6b-q8_0 0.5.7 arm64 ami-p57 available 111122223333 snap-p57 True
	ami us-west-2 qwen3-0.6b-q8_0 0.5.6 arm64 ami-q56
	ami us-west-2 qwen3-0.6b-q8_0 0.6.0 amd64 ami-xn60; ami us-west-2 qwen3-0.6b-q8_0 0.5.9 amd64 ami-xn59
	ami us-west-2 qwen3-0.6b-q8_0 0.5.7 amd64 ami-xp57 available 111122223333 "" True
	ami eu-west-1 qwen3-0.6b-q8_0 0.6.0 arm64 ami-en60; ami eu-west-1 qwen3-0.6b-q8_0 0.5.8 arm64 ami-en58
	ami eu-west-1 qwen3-0.6b-q8_0 0.5.7 arm64 ami-ep57 available 111122223333 snap-ep57 true
}
pub_fixture; runs env VERSION=0.6.0 PUBLISH=yes sh "$D/prune-amis.sh" us-west-2 eu-west-1
check "prune-amis public: done" rc_is 0
check "prune-amis public: the newest public AMI kept below the newest two" calls_lack "--image-id ami-p58"
check "prune-amis public: says why" out_has "keep tie-qwen3-0.6b-q8_0-v0.5.8-arm64 ami-p58 (the newest public AMI of qwen3-0.6b-q8_0 arm64 here)"
check "prune-amis public: an older public AMI removed" calls_have "deregister-image --region us-west-2 --image-id ami-p57"
check "prune-amis public: an older private AMI removed" calls_have "deregister-image --region us-west-2 --image-id ami-q56"
check "prune-amis public: per architecture" calls_lack "--image-id ami-xp57"
check "prune-amis public: per region, in a region no longer published too" calls_lack "--image-id ami-ep57"
pub_fixture; ami us-west-2 qwen3-0.6b-q8_0 0.5.9 arm64 ami-p59 available 111122223333 "" True
sed -i.bak '/ami-n59/d' "$STUB/amis.us-west-2"; rm -f "$STUB/amis.us-west-2.bak"
runs env VERSION=0.6.0 PUBLISH=yes sh "$D/prune-amis.sh" us-west-2
check "prune-amis public: a public AMI among the newest two covers the row" calls_have "deregister-image --region us-west-2 --image-id ami-p58"
check "prune-amis public: and the rest still go" calls_have "deregister-image --region us-west-2 --image-id ami-p57"
reset; runs env VERSION=0.5.9 KEEP=0 sh "$D/prune-amis.sh" us-west-2
check "prune-amis: KEEP=0 refused" rc_not0
reset; runs env VERSION=0.5.9 sh "$D/prune-amis.sh" "us-west-2;x"
check "prune-amis: a region that is not a region name refused" rc_not0
check "prune-amis: refused before any aws call" [ ! -s "$STUB/calls" ]

# --- smoke.sh: the request for each kind of row ---------------------------------------
sm() { runs env WAIT=60 "$@"; }
reset; printf '{"choices":[{"message":{"content":"Hello!"}}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080/
check "smoke chat: answered" rc_is 0
check "smoke chat: asked chat completions" calls_have "http://h:8080/v1/chat/completions"
check "smoke chat: no token, no header" calls_lack "Authorization"
reset; printf '{"choices":[{"message":{"content":" "}}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke chat: an empty answer fails" rc_not0
reset; printf '{"choices":[{"message":{"content":"hi"}}]}' > "$STUB/curl.json"; echo 2 > "$STUB/curl.fail"
sm TOKEN=t0k sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke: waits while the server starts" rc_is 0
check "smoke: tried three times" [ "$(count '/v1/chat/completions')" = 3 ]
check "smoke: slept between" [ "$(sleeps)" = "10 10" ]
check "smoke: the token" calls_have "Authorization: Bearer t0k"
reset; echo 99 > "$STUB/curl.fail"
sm WAIT=25 sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke: gives up after WAIT" rc_not0
check "smoke: says so" out_has "no answer from http://h:8080 in 25 s"
python3 -c '
import json, math, sys
def unit(v): n = math.sqrt(sum(a * a for a in v)); return [a / n for a in v]
q, near, far = unit([1, 0.2] + [0] * 1022), unit([0.9, 0.3] + [0] * 1022), unit([0, 1] + [0] * 1022)
json.dump({"data": [{"index": 2, "embedding": far}, {"index": 0, "embedding": q}, {"index": 1, "embedding": near}]}, open(sys.argv[1], "w"))
json.dump({"data": [{"index": 0, "embedding": q}, {"index": 1, "embedding": far}, {"index": 2, "embedding": near}]}, open(sys.argv[2], "w"))
' "$T/emb.ok" "$T/emb.bad"
reset; cp "$T/emb.ok" "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-embedding-0.6b-q8_0 http://h:8080
check "smoke embeddings: answered" rc_is 0
check "smoke embeddings: asked /v1/embeddings" calls_have "http://h:8080/v1/embeddings"
check "smoke embeddings: says the length" out_has "1024 values each"
reset; cp "$T/emb.bad" "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-embedding-0.6b-q8_0 http://h:8080
check "smoke embeddings: query nearer the wrong text fails" rc_not0
reset; printf '{"results":[{"index":1,"relevance_score":0.98},{"index":2,"relevance_score":0.01},{"index":0,"relevance_score":0.005}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-reranker-0.6b-q8_0 http://h:8080
check "smoke rerank: answered" rc_is 0
check "smoke rerank: asked /v1/rerank" calls_have "http://h:8080/v1/rerank"
reset; printf '{"results":[{"index":0,"relevance_score":0.6},{"index":1,"relevance_score":0.5},{"index":2,"relevance_score":0.01}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-reranker-0.6b-q8_0 http://h:8080
check "smoke rerank: the wrong document first fails" rc_not0
reset; printf '{"object":"list","data":[{"id":"kev-4b"}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" kev-4b-q8_0 http://h:8080
check "smoke kev: the model list" rc_is 0
check "smoke kev: asked /v1/models" calls_have "http://h:8080/v1/models"

# --- images.sh: the site's list of images ----------------------------------------
printf '%s\n' sha256-0123.sig sha256-0123.att server-qwen3-0.6b-q8_0 server-qwen3-0.6b \
	server-qwen3-0.6b-q8_0-v0.5.0 server-qwen3-0.6b-q8_0-v0.10.0 eval-qwen3-0.6b-q8_0 \
	eval-qwen3-0.6b-q8_0-v0.5.0 server-qwen3-4b-q8_0-v0.5.0 server-kev-4b-q8_0-v0.5.1 server-qwen3-embedding-0.6b-q8_0-v0.5.7 \
	server-qwen3-reranker-0.6b-q8_0-v0.5.7 server-qwen3.6-35b-a3b-ud-q4_k_m-v0.6.0 import-v0.5.6 import-v0.5.10 hand-pushed > "$T/tags"
reset; runs env TAGS_FILE="$T/tags" sh "$D/images.sh"
check "images: built" rc_is 0
check "images: one-line header" sh -c "head -n 1 '$T/out' | grep -q '^TIE container images' && sed -n 2p '$T/out' | grep -qx ''"
check "images: no signature or attestation tags" sh -c "! grep -q sha256- '$T/out'"
check "images: the moving tag as the reference" grep -qx "ghcr.io/jpr5/tie:server-qwen3-0.6b-q8_0" "$T/out"
check "images: what it is" grep -qx "  server image, qwen3-0.6b, Q8_0, OpenAI-compatible API on :8080" "$T/out"
check "images: alias and versions in version order" grep -qx "  also :server-qwen3-0.6b; versions v0.5.0 v0.10.0" "$T/out"
check "images: docker run for a server image" grep -qx "  docker run --rm -p 8080:8080 ghcr.io/jpr5/tie:server-qwen3-0.6b-q8_0" "$T/out"
check "images: no docker run for an eval image" sh -c "! grep -q 'docker run.*eval-' '$T/out'"
check "images: newest version tag where there is no moving tag" grep -qx "ghcr.io/jpr5/tie:server-qwen3-4b-q8_0-v0.5.0" "$T/out"
check "images: an embedding row says so" grep -qx "  server image, qwen3-embedding-0.6b, Q8_0, embeddings at /v1/embeddings on :8080" "$T/out"
check "images: a reranker row says so" grep -qx "  server image, qwen3-reranker-0.6b, Q8_0, reranking at /v1/rerank on :8080" "$T/out"
check "images: a Kev row says so" grep -qx "  server image, kev-4b, Q8_0, Kev decisions at /v1/systemone" "$T/out"
check "images: a fetch row says so" grep -qx "  server image, qwen3.6-35b-a3b, UD-Q4_K_M, OpenAI-compatible API on :8080; downloads the model into /models on first start" "$T/out"
check "images: a fetch row's docker run keeps the model in a volume" grep -qx "  docker run --rm -p 8080:8080 -v tie-models:/models ghcr.io/jpr5/tie:server-qwen3.6-35b-a3b-ud-q4_k_m-v0.6.0" "$T/out"
check "images: rows not published are left out" sh -c "! grep -q 'qwen3-1.7b' '$T/out'"
check "images: a tag of no row is still listed" grep -q "^Other tags in ghcr.io/jpr5/tie: hand-pushed\$" "$T/out"
check "images: the mirror" grep -q "^Mirrors (same tags, same digests): public.ecr.aws/alias/tie\$" "$T/out"
check "images: footer with the package page" grep -qx "All tags: https://github.com/jpr5/llm.asm/pkgs/container/tie" "$T/out"
check "images: server entries before eval" sh -c "[ \$(grep -n 'server-kev-4b' '$T/out' | head -n 1 | cut -d: -f1) -lt \$(grep -n '^ghcr.io/jpr5/tie:eval-' '$T/out' | cut -d: -f1) ]"
check "images: the import image at its newest version" grep -qx "ghcr.io/jpr5/tie:import-v0.5.10" "$T/out"
check "images: import versions in version order" grep -qx "  versions v0.5.6 v0.5.10" "$T/out"
check "images: the import image is not an other tag" sh -c "! grep -q '^Other tags.*import-' '$T/out'"
check "images: public_amis limited: the AMI limit note" out_has "only 5 AMIs public per region"
check "images: AMIs in us-west-2 by default" out_has "Recent releases are public AMIs in us-west-2\. "
check "images: the copy-image line from that region" out_has "aws ec2 copy-image --source-region us-west-2 --source-image-id ami-"
cp "$T/out" "$T/images.1"
runs env TAGS_FILE="$T/tags" AMI_REGIONS="eu-west-1 us-east-1 ap-south-1" sh "$D/images.sh"
check "images: the regions of AMI_REGIONS" out_has "public AMIs in eu-west-1, us-east-1 and ap-south-1\. "
check "images: copied from the first of them" out_has "copy-image --source-region eu-west-1 "
sort -r "$T/tags" > "$T/tags.r"; runs env TAGS_FILE="$T/tags.r" sh "$D/images.sh"
check "images: the same for the same tags in another order" cmp -s "$T/out" "$T/images.1"
runs env TAGS_FILE="$T/tags" MIRRORS= sh "$D/images.sh"
check "images: no mirror line without mirrors" sh -c "! grep -q '^Mirrors' '$T/out'"
sed 's/^public_amis:.*/public_amis: open/' "$SRC/scripts/site/families/release.yml" > "$R/scripts/site/families/release.yml"
runs env TAGS_FILE="$T/tags" sh "$D/images.sh"
check "images: public_amis open: no AMI limit note" sh -c "! grep -q 'AMIs public' '$T/out'"
check "images: public_amis open: the footer last" sh -c "tail -n 1 '$T/out' | grep -qx 'All tags: https://github.com/jpr5/llm.asm/pkgs/container/tie'"
rm "$R/scripts/site/families/release.yml"
runs env TAGS_FILE="$T/tags" sh "$D/images.sh"
check "images: without the site's settings: built" rc_is 0
check "images: without the site's settings: no AMI limit note" sh -c "! grep -q 'AMIs public' '$T/out'"
cp "$SRC/scripts/site/families/release.yml" "$R/scripts/site/families/"
reset; runs sh "$D/images.sh" --dry-run
check "images --dry-run: lists nothing" rc_is 0
check "images --dry-run: shows the crane call" out_has "crane ls ghcr.io/jpr5/tie"

# --- site-images.sh: the list on gh-pages ------------------------------------------
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1   # this host's settings stay out
G="$T/pages.git"
git init -q --bare "$G"
git -C "$G" config receive.denyNonFastForwards true
git -C "$G" config receive.denyDeletes true
git init -q "$T/seed"
echo site > "$T/seed/index.html"
git -C "$T/seed" add index.html
git -C "$T/seed" -c user.name=j -c user.email=j@example.invalid -c commit.gpgsign=false commit -qm site
git -C "$T/seed" push -q "$G" HEAD:refs/heads/gh-pages
git clone -q -b gh-pages "$G" "$T/pages"
pages_log() { git -C "$G" log --format=%s gh-pages; }
reset; runs env TAGS_FILE="$T/tags" VERSION=0.5.1 sh "$D/site-images.sh" "$T/pages"
check "site-images: committed" rc_is 0
check "site-images: one commit on top, not a rewrite" [ "$(pages_log | tr '\n' ' ')" = "images: v0.5.1 site " ]
check "site-images: only the images file" [ "$(git -C "$G" show --format= --name-only gh-pages)" = images ]
check "site-images: the list as images.sh writes it" sh -c "git -C '$G' show gh-pages:images | cmp -s - '$T/images.1'"
check "site-images: committed by the workflow's bot" [ "$(git -C "$G" log -1 --format=%an gh-pages)" = "github-actions[bot]" ]
runs env TAGS_FILE="$T/tags" VERSION=0.5.2 sh "$D/site-images.sh" "$T/pages"
check "site-images: unchanged: no commit" [ "$(pages_log | wc -l | tr -d ' ')" = 2 ]
check "site-images: says unchanged" out_has "unchanged"
git clone -q -b gh-pages "$G" "$T/other"
echo more > "$T/other/about.html"; git -C "$T/other" add about.html
git -C "$T/other" -c user.name=j -c user.email=j@example.invalid -c commit.gpgsign=false commit -qm about
git -C "$T/other" push -q origin HEAD:gh-pages
printf 'server-qwen3-1.7b-q8_0\n' >> "$T/tags"
# the first push is refused, as if the branch had moved meanwhile
printf '#!/bin/sh\n[ -f "%s/refused" ] && exit 0\ntouch "%s/refused"; echo "moved" >&2; exit 1\n' "$T" "$T" > "$G/hooks/pre-receive"
chmod +x "$G/hooks/pre-receive"
runs env TAGS_FILE="$T/tags" VERSION=0.5.2 sh "$D/site-images.sh" "$T/pages"
check "site-images: a refused push is tried again" rc_is 0
check "site-images: on top of the other commit" [ "$(pages_log | tr '\n' ' ')" = "images: v0.5.2 about images: v0.5.1 site " ]
check "site-images: the new row is in the list" sh -c "git -C '$G' show gh-pages:images | grep -qx 'ghcr.io/jpr5/tie:server-qwen3-1.7b-q8_0'"
rm -f "$G/hooks/pre-receive"
echo dirty > "$T/pages/index.html"
runs env TAGS_FILE="$T/tags" sh "$D/site-images.sh" "$T/pages"
check "site-images: a checkout with changes of its own: refused" rc_not0

echo "test.sh: $PASS passed, $FAILED failed"
[ "$FAILED" -eq 0 ]
