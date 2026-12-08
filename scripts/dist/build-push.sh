#!/bin/sh
# build-push.sh [--dry-run] ROW KIND -- build one multi-arch image of one model
# row and push it to the canonical registry under its version tag.
#   ROW    a row of scripts/dist/models.tsv, e.g. qwen3-0.6b-q8_0
#   KIND   server or eval
#   WEIGHTS=FILE   the model file that goes into the image as it is: an
#                  exported .asmbin, or a stock .gguf for a gguf row (checked
#                  against its pin file, if it has one). A Kev row also needs
#                  FILE.kev beside it (export_weights.py --kev). A fetch row
#                  takes none: its server image (target server-fetch) carries
#                  the URL, size and sha256 of its pin file and downloads the
#                  file on first start.
#   BUILD_MANIFEST=FILE  the build manifest of scripts/tie build: copied into
#                  /licenses as BUILD.JSON (licenses.sh), its sha256 in the label
#                  LABEL_NS.build.manifest.sha256 and in the model attestation.
#                  scripts/tie build is the way in: it checks the model file,
#                  records the reference answer and calls this script.
#   ATTEST=1       a server image whose front end is built with -tags attest
#                  (TPM attestation and receipts, docs/ATTESTATION.md); label
#                  LABEL_NS.build.attest. Default 0: none in the image.
#   MODEL_REVISION, EXTRA_REVISION   the commits of the upstream and of the
#                  extra upstream the file was made from, where models.tsv
#                  does not pin them (fetch-weights.sh sets both for a Kev row)
#
# It wraps `make image-<KIND>-multi` (docker buildx) and adds: the licence
# texts and the notice (/licenses), OCI labels (source, revision, version,
# licenses, model name and the sha256 of the weights), a provenance and an
# SBOM attestation made by buildx. The digest pushed is written to
# build/dist/ROW/KIND.digest for sign.sh, mirror.sh, verify.sh and promote.sh.
#
# Only the version tag (KIND-ROW-vVERSION) is pushed, and never over an
# existing one. The moving tags are set by promote.sh, after signing.
#   OCI_OUT=file.tar   write an OCI layout archive instead of pushing
#   BUILD_PLATFORMS=linux/ARCH   build only these of the row's platforms (a
#                      test build on one architecture's runner); never on a tag
#   FORCE_TAG=1        push although the version tag exists
#
# A version tag that exists already is taken up again, without a build, when
# it is this release's own image, so that a release job that failed after the
# push (mirror, sign, verify) can be run again: the digest behind the tag is
# written to KIND.digest and mirror.sh, sign.sh, verify.sh and promote.sh go
# on with it. That needs both of:
#   1. its labels on every platform say this build: the same
#      org.opencontainers.image.revision (commit), .version and model sha256
#      as now;
#   2. it was pushed by this workflow run, an earlier attempt of it (label
#      LABEL_NS.build.run, the run's URL, set in GitHub Actions; a re-run
#      keeps GITHUB_RUN_ID), or its digest carries a valid signature by the
#      expected signer (CERT_IDENTITY_REGEXP, or COSIGN_PUBKEY, as verify.sh;
#      the release workflow sets this ref's exact identity).
# Any other existing version tag is refused, as before.
# Needs docker with buildx and a builder that can export a multi-platform
# image (docker buildx create --use), and a login on $REGISTRY.
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: build-push.sh [--dry-run] ROW KIND   (WEIGHTS=file)"
row "$1"; KIND=$2
case $KIND in server|eval) ;; *) die "KIND is server or eval" ;; esac
: "${ATTEST:=0}"
case $ATTEST in 0|1) ;; *) die "ATTEST is 0 or 1" ;; esac
[ "$ATTEST" = 0 ] || [ "$KIND" = server ] || die "ATTEST=1 is for a server image"
has_form "$KIND" || die "row $ROW has no $KIND image (forms: $R_FORMS)"
dist_names; dist_version; dist_revision; tags "$KIND"
need_tool docker "with the buildx plugin"
: "${EXTRA_REVISION:=}"
if [ "$R_KIND" = fetch ]; then
	# no model in the image: the server downloads the pinned file on first start
	[ "$KIND" = server ] || die "row $ROW (fetch) has only a server image"
	gguf_pin || die "row $ROW (fetch) needs its pin file $DIST/pins/$ROW.tsv"
	[ -n "$PIN_SIZE" ] || die "$DIST/pins/$ROW.tsv: a fetch row pins the size too"
	: "${EXTRA_REVISION:=$PIN_COMMIT}"
	[ "$EXTRA_REVISION" = "$PIN_COMMIT" ] || die "EXTRA_REVISION=$EXTRA_REVISION, the pin file says $PIN_COMMIT"
	case "$PIN_URL$PIN_FILE" in *"'"*|*'$'*|*'\'*|*'"'*|*" "*) die "the pinned URL holds a quote, \$, backslash or space" ;; esac
else
	need_var WEIGHTS "the model file of row $ROW (.asmbin or .gguf)"
	[ -f "$WEIGHTS" ] || die "WEIGHTS=$WEIGHTS is not a file (export the model first: docs/MODELS.md)"
	case "$R_KIND:$WEIGHTS" in
	gguf:*.gguf|user:*.gguf|export:*.asmbin|kev:*.asmbin) ;;
	*) die "row $ROW is of kind $R_KIND: WEIGHTS must be $(case $R_KIND in gguf|user) echo a .gguf ;; *) echo an .asmbin ;; esac) file" ;;
	esac
	if [ "$R_KIND" = kev ]; then
		[ -f "$WEIGHTS.kev" ] || die "row $ROW needs the head file $WEIGHTS.kev (export_weights.py --kev writes it)"
	fi
	if [ "$R_KIND" = gguf ] && gguf_pin; then
		: "${EXTRA_REVISION:=$PIN_COMMIT}"
		[ "$(sha256_of "$WEIGHTS")" = "$PIN_SHA" ] || die "WEIGHTS=$WEIGHTS is not the file $DIST/pins/$ROW.tsv pins"
	fi
fi
: "${OCI_OUT:=}"
: "${MODEL_REVISION:=$R_REVISION}"
case "$MODEL_REVISION$EXTRA_REVISION" in *[!0-9a-f]*) die "MODEL_REVISION and EXTRA_REVISION are commit ids" ;; esac
IMAGE="$IMAGE_REPO:$T_VERSION"

say "# row $ROW ($R_MODEL, $R_QUANT, $R_KIND), $KIND image for $R_PLATFORMS"
say "# image $IMAGE"
[ "$R_SHIP" = yes ] || say "# note: models.tsv marks this row '$R_SHIP' (docs/DISTRIBUTION.md, model matrix)"

# 1. the weights as the only file of the build context, their checksum
STAGE="$WORK/weights-$KIND"
if [ "$R_KIND" = fetch ]; then
	SHA=$PIN_SHA BYTES=$PIN_SIZE EXT=${PIN_FILE##*.}
	say "# no weights in the image: it downloads $PIN_URL ($BYTES bytes, sha256 $SHA) on first start"
else
	SHA=$(sha256_of "$WEIGHTS")
	BYTES=$(wc -c < "$WEIGHTS" | tr -d ' ')
	say "# weights $WEIGHTS: $BYTES bytes, sha256 $SHA"
	EXT=${WEIGHTS##*.}
fi
if [ "$R_KIND" = fetch ]; then :
elif [ -z "$DRY_RUN" ]; then
	mkdir -p "$STAGE"
	find "$STAGE" -maxdepth 1 -type f -name 'model.*' -delete
	ln "$WEIGHTS" "$STAGE/model.$EXT" 2>/dev/null || cp "$WEIGHTS" "$STAGE/model.$EXT"
	if [ "$R_KIND" = kev ]; then ln "$WEIGHTS.kev" "$STAGE/model.$EXT.kev" 2>/dev/null || cp "$WEIGHTS.kev" "$STAGE/model.$EXT.kev"; fi
else
	say "+ stage $WEIGHTS as $STAGE/model.$EXT"
fi

# 2. licence texts and notice
LIC="$WORK/licenses-$KIND"
if [ -n "$DRY_RUN" ]; then
	say "+ $(q sh "$DIST/licenses.sh" "$ROW" "$KIND" "$LIC")"
else
	sh "$DIST/licenses.sh" "$ROW" "$KIND" "$LIC"
fi

# the build manifest of scripts/tie build, if any
MANIFEST_SHA=""
if [ -n "${BUILD_MANIFEST:-}" ]; then
	[ -f "$BUILD_MANIFEST" ] || die "BUILD_MANIFEST=$BUILD_MANIFEST is not a file"
	MANIFEST_SHA=$(sha256_of "$BUILD_MANIFEST")
	say "# build manifest $BUILD_MANIFEST: sha256 $MANIFEST_SHA"
fi
# the attestation sign.sh attaches, written beside the digest
model_json() {
	printf '{"row":"%s","kind":"%s","model":"%s","quant":"%s","format":"%s","bytes":%s,"sha256":"%s","upstream":"%s","upstream_revision":"%s","extra_upstream":"%s","extra_upstream_revision":"%s","version":"%s","revision":"%s","licenses":"%s"%s}\n' \
		"$ROW" "$KIND" "$R_MODEL" "$R_QUANT" "$EXT" "$BYTES" "$SHA" "$R_UPSTREAM" "$MODEL_REVISION" "$R_EXTRA" "$EXTRA_REVISION" "$VERSION" "$REVISION" "$LICENSES" \
		"${MANIFEST_SHA:+,\"build_manifest_sha256\":\"$MANIFEST_SHA\"}" > "$WORK/$KIND.model.json"
}
LICENSES="MIT AND Apache-2.0"
[ "$KIND" = server ] && LICENSES="MIT AND Apache-2.0 AND BSD-3-Clause"
RUN_URL=""
if [ -n "${GITHUB_RUN_ID:-}" ] && [ -n "${GITHUB_REPOSITORY:-}" ]; then
	RUN_URL="${GITHUB_SERVER_URL:-https://github.com}/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
fi

# take_up DIGEST: is the existing version tag this release's own image? (see the header)
take_up() {
	_cfg=$(docker buildx imagetools inspect "$IMAGE" --format '{{json .Image}}' 2>/dev/null) || { say "# cannot read the image configuration of $IMAGE"; return 1; }
	_why=$(printf '%s' "$_cfg" | python3 -c '
import json, sys
ns, rev, ver, sha, run = sys.argv[1:6]
d = json.load(sys.stdin)
cfgs = [d] if "config" in d else [v for v in d.values() if isinstance(v, dict) and "config" in v]
cfgs = [c for c in cfgs if c.get("os") != "unknown"]    # buildx attestation manifests
if not cfgs:
    sys.exit("no platform image")
want = {"org.opencontainers.image.revision": rev, "org.opencontainers.image.version": ver, ns + ".model.sha256": sha}
runs = set()
for c in cfgs:
    lab = (c.get("config") or {}).get("Labels") or {}
    for k, v in want.items():
        if lab.get(k) != v:
            sys.exit("label %s is %r, this build has %r" % (k, lab.get(k), v))
    runs.add(lab.get(ns + ".build.run", ""))
print("run" if run and runs == {run} else "labels")' "$LABEL_NS" "$REVISION" "$VERSION" "$SHA" "$RUN_URL" 2>&1) || { say "# $IMAGE is not this build: $_why"; return 1; }
	if [ "$_why" = run ]; then
		say "# $IMAGE was pushed by an earlier attempt of this run ($RUN_URL)"
		return 0
	fi
	command -v cosign >/dev/null 2>&1 || { say "# $IMAGE: same labels, another run, and no cosign here to check a signature"; return 1; }
	[ -n "${SOURCE_URL:-}" ] || dist_names
	cert_identity
	if [ -n "${COSIGN_PUBKEY:-}" ]; then
		cosign verify --key "$COSIGN_PUBKEY" "$IMAGE_REPO@$1" >/dev/null 2>&1 || { say "# $IMAGE: same labels, but no valid signature by $COSIGN_PUBKEY"; return 1; }
	else
		cosign verify --certificate-identity-regexp "$CERT_IDENTITY_REGEXP" --certificate-oidc-issuer "$CERT_ISSUER" "$IMAGE_REPO@$1" >/dev/null 2>&1 ||
			{ say "# $IMAGE: same labels, but no valid signature by $CERT_IDENTITY_REGEXP"; return 1; }
	fi
	say "# $IMAGE is signed by this release's workflow ($CERT_IDENTITY_REGEXP)"
}

# 3. never move a version tag; take up this release's own one (see the header)
if [ -z "$OCI_OUT" ] && [ -z "${FORCE_TAG:-}" ]; then
	if [ -n "$DRY_RUN" ]; then
		say "+ docker buildx imagetools inspect $IMAGE   # no such tag: build and push. This release's own image (header): no build, take up its digest. Any other: refuse"
	elif HAVE=$(docker buildx imagetools inspect "$IMAGE" --format '{{.Manifest.Digest}}' 2>/dev/null) && [ -n "$HAVE" ]; then
		case $HAVE in sha256:*) ;; *) die "$IMAGE exists, and its digest could not be read ('$HAVE')" ;; esac
		take_up "$HAVE" || die "$IMAGE exists ($HAVE): a version tag is not moved (new VERSION, or FORCE_TAG=1)"
		printf '%s\n' "$HAVE" > "$WORK/$KIND.digest"
		model_json
		say "$IMAGE_REPO@$HAVE taken up as $T_VERSION: not built again"
		exit 0
	fi
fi

# 4. labels and build flags. They pass through make into a shell, so no
#    value may hold a quote, a $ or a backslash.
CREATED=$(git -C "$REPO" show -s --format=%cI HEAD)
META="$WORK/$KIND.metadata.json"
FLAGS=""
flag() {
	case $1 in *"'"*|*'$'*|*'\'*|*'"'*) die "a build flag holds a quote, \$ or backslash: $1" ;; esac
	FLAGS="$FLAGS${FLAGS:+ }'$1'"
}
label() { flag --label; flag "$1=$2"; }
label org.opencontainers.image.title "$PROJECT-$KIND"
label org.opencontainers.image.source "$SOURCE_URL"
label org.opencontainers.image.revision "$REVISION"
label org.opencontainers.image.version "$VERSION"
label org.opencontainers.image.created "$CREATED"
label org.opencontainers.image.licenses "$LICENSES"
label org.opencontainers.image.ref.name "$T_VERSION"
label "$LABEL_NS.model.name" "$R_MODEL"
label "$LABEL_NS.model.quant" "$R_QUANT"
label "$LABEL_NS.model.sha256" "$SHA"
label "$LABEL_NS.model.bytes" "$BYTES"
label "$LABEL_NS.model.format" "$EXT"
label "$LABEL_NS.model.upstream" "$R_UPSTREAM${MODEL_REVISION:+@$MODEL_REVISION}"
[ -n "$R_EXTRA" ] && label "$LABEL_NS.model.upstream.extra" "$R_EXTRA${EXTRA_REVISION:+@$EXTRA_REVISION}"
[ -n "$RUN_URL" ] && label "$LABEL_NS.build.run" "$RUN_URL"
[ -n "$MANIFEST_SHA" ] && label "$LABEL_NS.build.manifest.sha256" "$MANIFEST_SHA"
[ "$KIND" = server ] && label "$LABEL_NS.build.attest" "$ATTEST"
flag --build-context; flag "licenses=$LIC"
flag --build-arg; flag "MODEL_ARCH=$R_ARCH"
if [ "$R_KIND" = kev ] && [ "$KIND" = server ]; then flag --build-arg; flag "KEV_HEAD=/model/model.asmbin.kev"; fi
if [ "$R_KIND" = fetch ]; then
	label "$LABEL_NS.model.url" "$PIN_URL"
	flag --build-arg; flag "MODEL_URL=$PIN_URL"
	flag --build-arg; flag "MODEL_SHA256=$PIN_SHA"
	flag --build-arg; flag "MODEL_SIZE=$PIN_SIZE"
	flag --build-arg; flag "MODEL_FILE=$PIN_FILE"
fi
flag --provenance=mode=max
flag --sbom=true
flag --metadata-file; flag "$META"

if [ -z "$DRY_RUN" ]; then
	: > "$META"
	: > "${WORK:?}/${KIND:?}.digest"
fi
PLATS=$R_PLATFORMS
if [ -n "${BUILD_PLATFORMS:-}" ]; then
	[ "${GITHUB_REF_TYPE:-}" != tag ] || die "BUILD_PLATFORMS is for test builds, not a release tag"
	for _p in $(printf '%s' "$BUILD_PLATFORMS" | tr ',' ' '); do
		case ",$R_PLATFORMS," in *",$_p,"*) ;; *) die "BUILD_PLATFORMS: row $ROW has no $_p ($R_PLATFORMS)" ;; esac
	done
	PLATS=$BUILD_PLATFORMS
	say "# only $PLATS of $R_PLATFORMS (BUILD_PLATFORMS)"
fi
set -- make -C "$REPO" "image-$KIND-multi" "IMAGE=$IMAGE" "WEIGHTS=$STAGE" "MODEL_NAME=$R_MODEL" \
	"PLATFORMS=$PLATS" "DOCKER_FLAGS=$FLAGS" "ATTEST=$ATTEST"
[ "$R_KIND" = fetch ] && set -- "$@" SERVER_TARGET=server-fetch
[ -n "$OCI_OUT" ] && set -- "$@" "OCI_OUT=$OCI_OUT"
run "$@"

# 5. the digest of what was pushed
if [ -n "$DRY_RUN" ]; then
	say "+ read containerimage.digest from $META into $WORK/$KIND.digest"
	exit 0
fi
DIGEST=$(python3 -c 'import json,sys
try: print(json.load(open(sys.argv[1])).get("containerimage.digest",""))
except ValueError: print("")' "$META")
case $DIGEST in sha256:*) ;; *) die "no containerimage.digest in $META" ;; esac
printf '%s\n' "$DIGEST" > "$WORK/$KIND.digest"
model_json
if [ -n "$OCI_OUT" ]; then say "$OCI_OUT: $DIGEST (not pushed)"; else say "$IMAGE_REPO@$DIGEST pushed as $T_VERSION"; fi
