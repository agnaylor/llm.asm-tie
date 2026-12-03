#!/bin/sh
# raw-image.sh [--dry-run] ROW -- the bare-metal ARM64 UEFI disk image for one
# model row: the canonical artifact the cloud images are made from.
#   WEIGHTS=FILE   the model file (.asmbin or stock .gguf), under 4 GiB
#   STEPS="build" (default), or any of: build sign upload
#
# build    BOOTAA64.EFI (make baremetal-a64, fast engine), an LLM.CFG, the
#          licence texts and notice, and the model on one FAT32 EFI system
#          partition (aarch64/baremetal/mkimage.sh), as
#            build/dist/ROW/raw/PROJECT-ROW-vVERSION-arm64.img
#          with .img.sha256 (sha256sum format) and .img.json (what is inside).
# sign     cosign sign-blob -> .img.sigstore.json (keyless in the release
#          workflow, or COSIGN_KEY as in sign.sh)
# upload   gh release upload to the release vVERSION of $GH_REPO (default:
#          the repository of SOURCE_URL). A release that does not exist is
#          created as a draft, so nothing is public until it is published by
#          hand. A file of 2 GiB or more is uploaded in parts (GitHub's limit
#          per asset); `cat IMG.part-* > IMG` puts it together again.
#
# LLM.CFG of a released image: mode=server, model=MODEL.BIN, port, name. No
# trace, and NO token: a released image must not carry a secret. On a cloud
# it takes the token from TIE_TOKEN in the instance's user data at boot, and
# without one it refuses every /v1/ request; under QEMU (no metadata
# service) it is open (docs/BAREMETAL.md, "Token from the instance
# metadata"). A deployer can also set a token in a private copy with
# set-config.sh (docs/DISTRIBUTION.md, "The bearer token"). For a private
# build only:
#   BAKE_TOKEN=yes TOKEN_FILE=file   put token=<first line of file> into LLM.CFG
#   EXTRA_CFG="key=value ..."        more LLM.CFG lines (no token= here)
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: raw-image.sh [--dry-run] ROW   (WEIGHTS=file, STEPS=\"build sign upload\")"
row "$1"
has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version; cert_identity
: "${STEPS:=build}"
: "${HTTP_PORT:=8080}"
: "${EXTRA_CFG:=}"
OUT="$WORK/raw"
NAME="$PROJECT-$ROW-v$VERSION-arm64.img"
IMG="$OUT/$NAME"
LIMIT=2147483648                                # GitHub: each release asset under 2 GiB

for S in $STEPS; do
	case $S in build|sign|upload) ;; *) die "STEPS: build, sign, upload" ;; esac
done

step_build() {
	dist_revision
	need_var WEIGHTS "the model file of row $ROW (.asmbin or .gguf)"
	[ -f "$WEIGHTS" ] || die "WEIGHTS=$WEIGHTS is not a file"
	for _t in mkfs.fat mmd mcopy sgdisk; do need_tool "$_t" "dosfstools, mtools, gdisk"; done
	BYTES=$(wc -c < "$WEIGHTS" | tr -d ' ')
	[ "$BYTES" -lt 4294967296 ] || die "$WEIGHTS is $BYTES bytes: FAT32 holds no file of 4 GiB or more"
	SHA=$(sha256_of "$WEIGHTS")
	say "# row $ROW ($R_MODEL, $R_QUANT): raw image $IMG"
	say "# weights $WEIGHTS: $BYTES bytes, sha256 $SHA"
	[ "$R_SHIP" = yes ] || say "# note: models.tsv marks this row '$R_SHIP' (docs/DISTRIBUTION.md, model matrix)"
	case " $EXTRA_CFG" in *" token="*) die "no token= in EXTRA_CFG: use BAKE_TOKEN=yes TOKEN_FILE=file" ;; esac

	CFG="$OUT/LLM.CFG"
	cfg() {
		say "mode=server"
		say "model=MODEL.BIN"
		say "port=$HTTP_PORT"
		say "name=$R_MODEL"
		for _kv in $EXTRA_CFG; do say "$_kv"; done
	}
	if [ "${BAKE_TOKEN:-}" = yes ]; then
		need_var TOKEN_FILE "the file whose first line is the token (BAKE_TOKEN=yes)"
		[ -s "$TOKEN_FILE" ] || die "TOKEN_FILE=$TOKEN_FILE is empty or missing"
		say "# LLM.CFG gets token= from $TOKEN_FILE: this image is PRIVATE and must not be published"
	else
		say "# LLM.CFG gets no token (released images never carry one)"
	fi
	if [ -n "$DRY_RUN" ]; then
		say "# LLM.CFG would read:"
		cfg | sed 's/^/    /'
		[ "${BAKE_TOKEN:-}" = yes ] && say "    token=<first line of $TOKEN_FILE>"
	else
		mkdir -p "$OUT"
		( umask 077; cfg > "$CFG"
		  if [ "${BAKE_TOKEN:-}" = yes ]; then printf 'token=%s\n' "$(head -n 1 "$TOKEN_FILE" | tr -d '\r\n')" >> "$CFG"; fi )
	fi

	run make -C "$REPO" baremetal-a64 BM_ENGINE=asmllm A64_EXACT=0
	EFI="$REPO/build/a64/bm/asmllm-fast/BOOTAA64.EFI"
	if [ -n "$DRY_RUN" ]; then
		say "+ $(q sh "$DIST/licenses.sh" "$ROW" raw "$OUT/licenses")"
	else
		sh "$DIST/licenses.sh" "$ROW" raw "$OUT/licenses"
	fi
	run env "LICENSES_DIR=$OUT/licenses" sh "$REPO/aarch64/baremetal/mkimage.sh" "$IMG" "$EFI" "$CFG" "$WEIGHTS" MODEL.BIN
	if [ -n "$DRY_RUN" ]; then
		say "+ write $IMG.sha256 and $IMG.json"
		return 0
	fi
	[ "${BAKE_TOKEN:-}" = yes ] && : > "$CFG"      # the token stays in the image only
	ISHA=$(sha256_of "$IMG")
	IBYTES=$(wc -c < "$IMG" | tr -d ' ')
	printf '%s  %s\n' "$ISHA" "$NAME" > "$IMG.sha256"
	printf '{"file":"%s","bytes":%s,"sha256":"%s","arch":"arm64","boot":"uefi","row":"%s","model":"%s","quant":"%s","model_file":"MODEL.BIN","model_format":"%s","model_bytes":%s,"model_sha256":"%s","upstream":"%s","upstream_revision":"%s","extra_upstream":"%s","version":"%s","revision":"%s","licenses":"MIT AND Apache-2.0","token_baked":%s}\n' \
		"$NAME" "$IBYTES" "$ISHA" "$ROW" "$R_MODEL" "$R_QUANT" "${WEIGHTS##*.}" "$BYTES" "$SHA" "$R_UPSTREAM" "$R_REVISION" "$R_EXTRA" "$VERSION" "$REVISION" \
		"$([ "${BAKE_TOKEN:-}" = yes ] && echo true || echo false)" > "$IMG.json"
	say "$IMG: $IBYTES bytes, sha256 $ISHA"
	[ "$IBYTES" -lt "$LIMIT" ] || say "# note: 2 GiB or more: the upload step sends it in parts"
}

step_sign() {
	need_tool cosign
	[ -n "$DRY_RUN" ] || [ -f "$IMG" ] || die "no $IMG: run the build step first"
	if [ -n "${COSIGN_KEY:-}" ]; then
		run cosign sign-blob --yes --key "$COSIGN_KEY" --bundle "$IMG.sigstore.json" "$IMG"
	elif [ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}" ] || [ -n "${KEYLESS_INTERACTIVE:-}" ] || [ -n "$DRY_RUN" ]; then
		[ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}${KEYLESS_INTERACTIVE:-}" ] || say "# keyless: outside GitHub Actions this would be refused (COSIGN_KEY, or KEYLESS_INTERACTIVE=1)"
		run cosign sign-blob --yes --bundle "$IMG.sigstore.json" "$IMG"
	else
		die "keyless signing needs the OIDC token of a GitHub Actions run; set COSIGN_KEY, or KEYLESS_INTERACTIVE=1"
	fi
}

step_upload() {
	need_tool gh
	: "${GH_REPO:=${SOURCE_URL#https://github.com/}}"
	case $GH_REPO in */*) ;; *) die "GH_REPO=$GH_REPO is not OWNER/NAME" ;; esac
	case $GH_REPO in *://*) die "SOURCE_URL is not on github.com: set GH_REPO=OWNER/NAME" ;; esac
	if [ -z "$DRY_RUN" ]; then
		[ -f "$IMG" ] && [ -f "$IMG.sha256" ] || die "no $IMG with its .sha256: run the build step first"
		if grep -q '"token_baked":true' "$IMG.json"; then die "$IMG carries a token: it is not uploaded"; fi
		sh "$DIST/verify.sh" --raw "$IMG" >/dev/null || die "$IMG does not match its checksum or signature"
		IBYTES=$(wc -c < "$IMG" | tr -d ' ')
	else
		IBYTES=${IBYTES:-0}
		say "+ check $IMG against $IMG.sha256 (and its signature bundle, if there is one)"
	fi
	FILES="$IMG.sha256 $IMG.json"
	[ -f "$IMG.sigstore.json" ] && FILES="$FILES $IMG.sigstore.json"
	if [ "$IBYTES" -ge "$LIMIT" ]; then
		run split -b 1900m "$IMG" "$IMG.part-"
		if [ -n "$DRY_RUN" ]; then FILES="$FILES $IMG.part-*"; else FILES="$FILES $(ls "$IMG".part-*)"; fi
	else
		FILES="$IMG $FILES"
	fi
	TAG="v$VERSION"
	if [ -n "$DRY_RUN" ]; then
		say "+ gh release view $TAG --repo $GH_REPO   # if there is no such release:"
		say "+ $(q gh release create "$TAG" --repo "$GH_REPO" --draft --verify-tag --title "$PROJECT $TAG" --notes "Draft made by scripts/dist/raw-image.sh.")"
	elif ! gh release view "$TAG" --repo "$GH_REPO" >/dev/null 2>&1; then
		gh release create "$TAG" --repo "$GH_REPO" --draft --verify-tag --title "$PROJECT $TAG" \
			--notes "Draft made by scripts/dist/raw-image.sh."
	fi
	# shellcheck disable=SC2086
	run gh release upload "$TAG" --repo "$GH_REPO" $FILES
}

for S in $STEPS; do "step_$S"; done
