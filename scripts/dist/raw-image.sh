#!/bin/sh
# raw-image.sh [--dry-run] ROW -- the bare-metal UEFI disk image for one
# model row: the canonical artifact the cloud images are made from.
#   WEIGHTS=FILE   the model file (.asmbin or stock .gguf), under 4 GiB
#   BUILD_MANIFEST=FILE  the build manifest of scripts/tie build: on the FAT
#                  volume as \LICENSES\BUILD.JSON, its sha256 in .img.json
#   RAW_ARCH=arm64 (default) or amd64 (x86-64)
#   STEPS="build" (default), or any of: build pack sign upload
#
# build    the boot file (arm64: BOOTAA64.EFI, make baremetal-a64, both
#          engine modes; amd64: BOOTX64.EFI, make baremetal-x86, AVX2 with the
#          faster kernels picked at run time), an LLM.CFG, the licence texts
#          and notice, and the model on one FAT32 EFI system partition
#          (aarch64/baremetal/mkimage.sh), as
#            build/dist/ROW/raw/PROJECT-ROW-vVERSION-ARCH.img
#          with .img.sha256 (sha256sum format) and .img.json (what is inside).
# pack     gzip -9n of the image: .img.gz and .img.gz.sha256.
# sign     cosign sign-blob of the .img and of the .img.gz -> .sigstore.json
#          bundles beside them (keyless in the release workflow, or
#          COSIGN_KEY as in sign.sh)
# upload   gh release upload to the release vVERSION of $GH_REPO (default:
#          the repository of SOURCE_URL): the .img.gz with its .sha256 and
#          bundle, and the .img's .sha256, bundle and .json (to check the
#          image after gunzip). Refused unless LLM.CFG passes cfg_gate
#          (config.sh: no token=, no metadata=off, no metadata_addr=) and the
#          .img.gz unpacks to the checked .img. A release that does not exist
#          is created as a draft, so nothing is public until it is published
#          (the release workflow's publish job, or by hand). On a draft,
#          files of the same name are replaced (a job run again); on a
#          published release they are refused. A .img.gz of
#          2 GiB or more is uploaded in parts (GitHub's limit per asset);
#          `cat IMG.gz.part-* > IMG.gz` puts it together again.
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
[ $# -eq 1 ] || die "usage: raw-image.sh [--dry-run] ROW   (WEIGHTS=file, STEPS=\"build pack sign upload\")"
row "$1"
has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version; cert_identity; raw_arch
: "${STEPS:=build}"
: "${HTTP_PORT:=8080}"
: "${EXTRA_CFG:=}"
OUT="$WORK/raw"
NAME="$PROJECT-$ROW-v$VERSION-$RAW_ARCH.img"
IMG="$OUT/$NAME"
GZ="$IMG.gz"
LIMIT=2147483648                                # GitHub: each release asset under 2 GiB

for S in $STEPS; do
	case $S in build|pack|sign|upload) ;; *) die "STEPS: build, pack, sign, upload" ;; esac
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
		# arm64: as the server picks there. amd64: exact, which runs on any
		# AVX2 CPU; --fast needs AVX-512 VNNI and changes only Q4_K prompts
		if [ "$RAW_ARCH" = arm64 ]; then say "engine=--fast"; else say "engine=--exact"; fi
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

	if [ "$RAW_ARCH" = arm64 ]; then
		run make -C "$REPO" baremetal-a64 BM_ENGINE=asmllm
		EFI="$REPO/build/a64/bm/asmllm-dual/BOOTAA64.EFI" BOOT=BOOTAA64.EFI
	else
		run make -C "$REPO" baremetal-x86 BMX_ENGINE=asmllm
		EFI="$REPO/build/x86/bm/asmllm/BOOTX64.EFI" BOOT=BOOTX64.EFI
	fi
	if [ -n "$DRY_RUN" ]; then
		say "+ $(q sh "$DIST/licenses.sh" "$ROW" raw "$OUT/licenses")"
	else
		sh "$DIST/licenses.sh" "$ROW" raw "$OUT/licenses"
	fi
	run env "LICENSES_DIR=$OUT/licenses" "BOOT_NAME=$BOOT" sh "$REPO/aarch64/baremetal/mkimage.sh" "$IMG" "$EFI" "$CFG" "$WEIGHTS" MODEL.BIN
	if [ -n "$DRY_RUN" ]; then
		say "+ write $IMG.sha256 and $IMG.json"
		return 0
	fi
	[ "${BAKE_TOKEN:-}" = yes ] && : > "$CFG"      # the token stays in the image only
	ISHA=$(sha256_of "$IMG")
	IBYTES=$(wc -c < "$IMG" | tr -d ' ')
	printf '%s  %s\n' "$ISHA" "$NAME" > "$IMG.sha256"
	MANIFEST_SHA=""
	[ -z "${BUILD_MANIFEST:-}" ] || MANIFEST_SHA=$(sha256_of "$BUILD_MANIFEST")
	printf '{"file":"%s","bytes":%s,"sha256":"%s","arch":"%s","boot":"uefi","row":"%s","model":"%s","quant":"%s","model_file":"MODEL.BIN","model_format":"%s","model_bytes":%s,"model_sha256":"%s","upstream":"%s","upstream_revision":"%s","extra_upstream":"%s","version":"%s","revision":"%s","licenses":"MIT AND Apache-2.0","token_baked":%s%s}\n' \
		"$NAME" "$IBYTES" "$ISHA" "$RAW_ARCH" "$ROW" "$R_MODEL" "$R_QUANT" "${WEIGHTS##*.}" "$BYTES" "$SHA" "$R_UPSTREAM" "$R_REVISION" "$R_EXTRA" "$VERSION" "$REVISION" \
		"$([ "${BAKE_TOKEN:-}" = yes ] && echo true || echo false)" \
		"${MANIFEST_SHA:+,\"build_manifest_sha256\":\"$MANIFEST_SHA\"}" > "$IMG.json"
	say "$IMG: $IBYTES bytes, sha256 $ISHA"
}

step_pack() {
	need_tool gzip
	if [ -n "$DRY_RUN" ]; then
		say "+ gzip -9 -n -c $IMG > $GZ; write $GZ.sha256"
		return 0
	fi
	[ -f "$IMG" ] || die "no $IMG: run the build step first"
	gzip -9 -n -c "$IMG" > "$GZ.tmp"
	mv "$GZ.tmp" "$GZ"
	ZSHA=$(sha256_of "$GZ")
	ZBYTES=$(wc -c < "$GZ" | tr -d ' ')
	printf '%s  %s\n' "$ZSHA" "$NAME.gz" > "$GZ.sha256"
	say "$GZ: $ZBYTES bytes, sha256 $ZSHA"
	[ "$ZBYTES" -lt "$LIMIT" ] || say "# note: 2 GiB or more: the upload step sends it in parts"
}

step_sign() {
	need_tool cosign
	[ -n "$DRY_RUN" ] || [ -f "$IMG" ] || die "no $IMG: run the build step first"
	_files=$IMG
	if [ -n "$DRY_RUN" ] || [ -f "$GZ" ]; then _files="$IMG $GZ"; fi
	if [ -n "${COSIGN_KEY:-}" ]; then
		for _f in $_files; do run cosign sign-blob --yes --key "$COSIGN_KEY" --bundle "$_f.sigstore.json" "$_f"; done
	elif [ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}" ] || [ -n "${KEYLESS_INTERACTIVE:-}" ] || [ -n "$DRY_RUN" ]; then
		[ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}${KEYLESS_INTERACTIVE:-}" ] || say "# keyless: outside GitHub Actions this would be refused (COSIGN_KEY, or KEYLESS_INTERACTIVE=1)"
		for _f in $_files; do run cosign sign-blob --yes --bundle "$_f.sigstore.json" "$_f"; done
	else
		die "keyless signing needs the OIDC token of a GitHub Actions run; set COSIGN_KEY, or KEYLESS_INTERACTIVE=1"
	fi
}

step_upload() {
	need_tool gh
	: "${GH_REPO:=${SOURCE_URL#https://github.com/}}"
	case $GH_REPO in */*) ;; *) die "GH_REPO=$GH_REPO is not OWNER/NAME" ;; esac
	case $GH_REPO in *://*) die "SOURCE_URL is not on github.com: set GH_REPO=OWNER/NAME" ;; esac
	TAG="v$VERSION"
	if [ -z "$DRY_RUN" ]; then
		for _f in "$IMG" "$IMG.sha256" "$IMG.json" "$GZ" "$GZ.sha256"; do
			[ -f "$_f" ] || die "no $_f: run the build and pack steps first"
		done
		# a release asset is public once the release is: the gate of publish-*.sh
		VISIBILITY=public cfg_gate "$IMG"
		sh "$DIST/verify.sh" --raw "$IMG" >/dev/null || die "$IMG does not match its checksum or signature"
		sh "$DIST/verify.sh" --raw "$GZ" >/dev/null || die "$GZ does not match its checksum or signature"
		_unz=$(gzip -dc "$GZ" | sha256sum | cut -d ' ' -f 1)
		[ "$_unz" = "$(cut -d ' ' -f 1 < "$IMG.sha256")" ] || die "$GZ does not unpack to $IMG"
		ZBYTES=$(wc -c < "$GZ" | tr -d ' ')
	else
		ZBYTES=${ZBYTES:-0}
		say "+ check LLM.CFG of $IMG (no token=, no metadata=off, no metadata_addr=), $IMG and $GZ against their .sha256 and bundles, and that $GZ unpacks to $IMG"
	fi
	FILES="$GZ.sha256 $IMG.sha256 $IMG.json"
	for _b in "$GZ.sigstore.json" "$IMG.sigstore.json"; do
		if [ -f "$_b" ] || [ -n "$DRY_RUN" ]; then FILES="$FILES $_b"; fi
	done
	if [ "$ZBYTES" -ge "$LIMIT" ]; then
		[ -n "$DRY_RUN" ] || rm -f "$GZ".part-*
		run split -b 1900m "$GZ" "$GZ.part-"
		if [ -n "$DRY_RUN" ]; then FILES="$FILES $GZ.part-*"; else FILES="$FILES $(ls "$GZ".part-*)"; fi
	else
		FILES="$GZ $FILES"
	fi
	CLOBBER=""
	if [ -n "$DRY_RUN" ]; then
		say "+ gh release view $TAG --repo $GH_REPO   # if there is no such release:"
		say "+ $(q gh release create "$TAG" --repo "$GH_REPO" --draft --verify-tag --title "$PROJECT $TAG" --notes "Draft made by scripts/dist/raw-image.sh.")"
		say "# a draft: files of the same name are replaced (--clobber); a published release: refused if it has one"
	elif ! _rel=$(gh release view "$TAG" --repo "$GH_REPO" --json isDraft,assets --jq '(.isDraft|tostring), .assets[].name' 2>/dev/null); then
		gh release create "$TAG" --repo "$GH_REPO" --draft --verify-tag --title "$PROJECT $TAG" \
			--notes "Draft made by scripts/dist/raw-image.sh."
	elif [ "$(printf '%s\n' "$_rel" | head -n 1)" = true ]; then
		CLOBBER=--clobber
	else
		for _f in $FILES; do
			if printf '%s\n' "$_rel" | tail -n +2 | grep -qxF "$(basename "$_f")"; then
				die "release $TAG is published and has $(basename "$_f") already: a published asset is not replaced"
			fi
		done
	fi
	# shellcheck disable=SC2086
	run gh release upload "$TAG" --repo "$GH_REPO" $CLOBBER $FILES
}

for S in $STEPS; do "step_$S"; done
