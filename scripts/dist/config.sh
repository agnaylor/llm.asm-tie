# config.sh -- settings shared by the distribution scripts (sourced).
# Nothing here talks to a registry or a cloud. docs/DISTRIBUTION.md has the plan.
#
# No name, account or registry is built in. They come from the environment
# or from config.local.sh beside this file, which git ignores:
#   PROJECT           project name: image names, file names, cloud resource names
#   OWNER             account or organisation on the canonical registry
#   REGISTRY          canonical registry host (default ghcr.io)
#   IMAGE_NAME        repository name on the registry (default $PROJECT)
#   SOURCE_URL        source repository URL (default https://github.com/$OWNER/$PROJECT)
#   VERSION           engine version without the v (default: from the tag v* on HEAD)
#   MIRRORS           mirror repositories, space separated, e.g.
#                     "public.ecr.aws/ALIAS/NAME docker.io/ACCOUNT/NAME"
#   COPYRIGHT_NOTICE  copyright line for this project's own code in the notices
#   LABEL_NS          prefix of the model labels (default io.github.$OWNER.$PROJECT)
# Every script takes --dry-run as its first argument: it prints the commands
# that change something instead of running them.
set -eu

DIST=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$DIST/../.." && pwd)
# shellcheck source=/dev/null
[ -f "$DIST/config.local.sh" ] && . "$DIST/config.local.sh"

DRY_RUN=${DRY_RUN:-}
if [ "${1:-}" = --dry-run ]; then DRY_RUN=1; shift; fi

die() { echo "$(basename "$0"): $*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

# q WORD...: the words quoted for a shell, on one line
q() {
	_out=""
	for _w in "$@"; do
		case $_w in
		*[!A-Za-z0-9_./:=@%+,-]*|"") _w="'$(printf '%s' "$_w" | sed "s/'/'\\\\''/g")'" ;;
		esac
		_out="$_out${_out:+ }$_w"
	done
	printf '%s\n' "$_out"
}
# run CMD...: run it, or under --dry-run print it
run() {
	if [ -n "$DRY_RUN" ]; then printf '+ %s\n' "$(q "$@")"; else "$@"; fi
}
# have TOOL: is it on the PATH (under --dry-run a missing tool is only reported)
need_tool() {
	command -v "$1" >/dev/null 2>&1 && return 0
	if [ -n "$DRY_RUN" ]; then say "# note: $1 is not installed here"; return 0; fi
	die "$1 is needed${2:+ ($2)}"
}
need_var() {
	eval "_v=\${$1:-}"
	[ -n "$_v" ] || die "set $1: $2 (environment or scripts/dist/config.local.sh)"
}

# names: lower case, no spaces
check_name() {
	case $2 in
	""|*[!a-z0-9._/-]*) die "$1='$2' must be lower-case letters, digits, . _ - only" ;;
	esac
}

dist_names() {
	need_var PROJECT "the project name"
	need_var OWNER "the account or organisation on the registry"
	: "${REGISTRY:=ghcr.io}"
	: "${IMAGE_NAME:=$PROJECT}"
	: "${SOURCE_URL:=https://github.com/$OWNER/$PROJECT}"
	: "${LABEL_NS:=io.github.$OWNER.$PROJECT}"
	: "${MIRRORS:=}"
	check_name PROJECT "$PROJECT"; check_name OWNER "$OWNER"
	check_name REGISTRY "$REGISTRY"; check_name IMAGE_NAME "$IMAGE_NAME"
	IMAGE_REPO="$REGISTRY/$OWNER/$IMAGE_NAME"
	for _m in $MIRRORS; do check_name MIRRORS "$_m"; done
}

# the version: $VERSION, or the tag v* that points at HEAD
dist_version() {
	if [ -z "${VERSION:-}" ]; then
		VERSION=$(git -C "$REPO" describe --tags --exact-match --match 'v[0-9]*' HEAD 2>/dev/null || true)
		VERSION=${VERSION#v}
	fi
	[ -n "$VERSION" ] || die "set VERSION (e.g. 0.1.0): HEAD carries no tag v*"
	case $VERSION in
	v*) die "VERSION is given without the v" ;;
	[0-9]*.[0-9]*.[0-9]*) ;;
	*) die "VERSION='$VERSION' is not MAJOR.MINOR.PATCH[-suffix]" ;;
	esac
	case $VERSION in *[!A-Za-z0-9.-]*) die "VERSION='$VERSION' has a character a tag cannot carry" ;; esac
}
# the commit an artifact is built from; a build from a changed tree is refused
dist_revision() {
	REVISION=$(git -C "$REPO" rev-parse HEAD)
	if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
		[ -n "${ALLOW_DIRTY:-}" ] || [ -n "$DRY_RUN" ] || die "the tree has uncommitted changes (ALLOW_DIRTY=1 to build anyway)"
		REVISION="$REVISION-dirty"
	fi
}

# row ROW: the fields of scripts/dist/models.tsv as R_MODEL R_QUANT R_KIND
# R_ARCH R_UPSTREAM R_REVISION R_EXTRA R_PLATFORMS R_FORMS R_SHIP.
# MODELS_TSV names another file of the same columns: scripts/tie build writes
# one row there for a model of the user's own (kind user).
row() {
	ROW=${1:?the model row (first column of scripts/dist/models.tsv)}
	_tsv=${MODELS_TSV:-$DIST/models.tsv}
	[ -f "$_tsv" ] || die "MODELS_TSV=$_tsv is not a file"
	_line=$(awk -F '\t' -v r="$ROW" 'NR > 1 && $1 == r' "$_tsv")
	[ -n "$_line" ] || die "no row '$ROW' in $_tsv; rows: $(awk -F '\t' 'NR > 1 {printf "%s ", $1}' "$_tsv")"
	_tab=$(printf '\t')
	IFS=$_tab read -r _r R_MODEL R_QUANT R_KIND R_ARCH R_UPSTREAM R_REVISION R_EXTRA R_PLATFORMS R_FORMS R_SHIP <<EOF
$_line
EOF
	[ "$R_REVISION" = unpinned ] && R_REVISION=""
	[ "$R_EXTRA" = - ] && R_EXTRA=""
	WORK="$REPO/build/dist/$ROW"
	return 0
}
# gguf_pin: the one file of a gguf or fetch row, from scripts/dist/pins/ROW.tsv:
# a line REPOSITORY COMMIT FILE SHA256 [SIZE], REPOSITORY the row's
# extra_upstream. Sets PIN_REPO PIN_COMMIT PIN_FILE PIN_SHA PIN_SIZE (empty if
# not given) and PIN_URL; returns 1 when the row has no pin file.
gguf_pin() {
	_pins="$DIST/pins/$ROW.tsv"
	[ -f "$_pins" ] || return 1
	_n=0; _tab=$(printf '\t'); _l=""
	while IFS=$_tab read -r PIN_REPO PIN_COMMIT PIN_FILE PIN_SHA PIN_SIZE _more; do
		case $PIN_REPO in ""|"#"*) continue ;; esac
		[ -z "$_more" ] || die "$_pins: more than five fields in the line of $PIN_FILE"
		_n=$((_n + 1)); _l="$PIN_REPO$_tab$PIN_COMMIT$_tab$PIN_FILE$_tab$PIN_SHA$_tab$PIN_SIZE"
	done < "$_pins"
	[ "$_n" -eq 1 ] || die "$_pins: a $R_KIND row pins exactly one file ($_n lines)"
	IFS=$_tab read -r PIN_REPO PIN_COMMIT PIN_FILE PIN_SHA PIN_SIZE <<EOF
$_l
EOF
	[ "$PIN_REPO" = "$R_EXTRA" ] || die "$_pins: $PIN_REPO is not the row's extra_upstream ($R_EXTRA)"
	case $PIN_COMMIT in *[!0-9a-f]*|"") die "$_pins: commit is not 40 hex digits" ;; esac
	[ ${#PIN_COMMIT} -eq 40 ] || die "$_pins: commit is not 40 hex digits"
	case $PIN_FILE in ""|*/*|.*) die "$_pins: '$PIN_FILE' is not a plain file name" ;; esac
	case $PIN_SHA in *[!0-9a-f]*|"") die "$_pins: $PIN_FILE: sha256 is not 64 hex digits" ;; esac
	[ ${#PIN_SHA} -eq 64 ] || die "$_pins: $PIN_FILE: sha256 is not 64 hex digits"
	case $PIN_SIZE in *[!0-9]*) die "$_pins: $PIN_FILE: size is not a number of bytes" ;; esac
	PIN_URL="${HF_ENDPOINT:-https://huggingface.co}/$PIN_REPO/resolve/$PIN_COMMIT/$PIN_FILE"
	return 0
}
has_form() { case ",$R_FORMS," in *",$1,"*) return 0 ;; esac; return 1; }

sha256_of() { sha256sum "$1" | cut -d ' ' -f 1; }

# tags of one image: T_VERSION is never moved, T_MOVING follow the newest release
tags() {  # tags KIND
	T_VERSION="$1-$ROW-v$VERSION"
	T_MOVING="$1-$ROW"
	[ "$R_QUANT" = q8_0 ] && T_MOVING="$T_MOVING $1-$R_MODEL"
	return 0
}

# digest KIND: DIGEST and REFS (canonical first, then the mirrors) of the
# image build-push.sh pushed for the current row
digest() {
	if [ -n "${DIGEST:-}" ]; then :
	elif [ -s "$WORK/$1.digest" ]; then DIGEST=$(cat "$WORK/$1.digest")
	elif [ -n "$DRY_RUN" ]; then DIGEST="sha256:DIGEST-OF-$1-$ROW"
	else die "no $WORK/$1.digest: run build-push.sh $ROW $1 first (or DIGEST=sha256:...)"
	fi
	REFS="$IMAGE_REPO@$DIGEST"
	for _m in $MIRRORS; do REFS="$REFS $_m@$DIGEST"; done
}

# signing identity. Keyless: the certificate names the workflow that signed.
#   COSIGN_KEY     a key reference for cosign sign --key (file, KMS URI): signing with a key
#   COSIGN_PUBKEY  the public key for verification with a key
#   CERT_IDENTITY_REGEXP, CERT_ISSUER   what a keyless certificate must say
cert_identity() {
	: "${CERT_ISSUER:=https://token.actions.githubusercontent.com}"
	: "${RELEASE_WORKFLOW:=.github/workflows/release.yml}"
	if [ -z "${CERT_IDENTITY_REGEXP:-}" ]; then
		CERT_IDENTITY_REGEXP="^$(printf '%s/%s' "$SOURCE_URL" "$RELEASE_WORKFLOW" | sed 's/[.]/\\./g')@refs/tags/v[0-9].*\$"
	fi
	: "${ATTEST_TYPE:=$SOURCE_URL/attestations/model/v1}"
}

# --- cloud publication (publish-aws.sh, publish-azure.sh, publish-gcp.sh) ---
# cap VAR CMD...: VAR=$(CMD); under --dry-run print CMD and set VAR to <VAR>
cap() {
	_var=$1; shift
	if [ -n "$DRY_RUN" ]; then
		printf '+ %s=$(%s)\n' "$_var" "$(q "$@")"
		eval "$_var='<$_var>'"
	else
		_val=$("$@") || die "failed: $(q "$@")"
		eval "$_var=\$_val"
	fi
}
# a name a cloud accepts: lower-case letters, digits and hyphens
safe() { printf '%s' "$1" | tr 'A-Z._' 'a-z--' | tr -cd 'a-z0-9-'; }

# cfg_gate IMG: refuse an image whose LLM.CFG must not go public. Under
# VISIBILITY=public (the default) these are refused: a token= line (a secret
# in the image), metadata=off without a token (the API would be open to
# whoever reaches the port), metadata_addr= (a test setting). An image whose
# LLM.CFG cannot be read is refused too. CR counts as a line end, as in
# platform/cfg.s.
cfg_gate() {
	: "${VISIBILITY:=public}"
	_raw=$(MTOOLS_SKIP_CHECK=1 mtype -i "$1@@1048576" ::/LLM.CFG 2>/dev/null) || die "$1: cannot read LLM.CFG (mtools)"
	_cfg=$(printf '%s\n' "$_raw" | tr '\r' '\n')
	if printf '%s\n' "$_cfg" | grep -q '^token='; then
		[ "$VISIBILITY" = private ] || die "$1 has a token= line in LLM.CFG: an image with a secret is never made public (VISIBILITY=private for your own account)"
	elif printf '%s\n' "$_cfg" | grep -q '^metadata=off'; then
		[ "$VISIBILITY" = private ] || die "$1 has metadata=off and no token: its API would be open to whoever reaches the port; such an image is not made public"
		say "# note: LLM.CFG has metadata=off and no token: the API of this image is open to whoever reaches its port"
	fi
	if printf '%s\n' "$_cfg" | grep -q '^metadata_addr='; then
		[ "$VISIBILITY" = private ] || die "$1 has metadata_addr= in LLM.CFG (a test setting): not made public"
	fi
	if printf '%s\n' "$_cfg" | grep -q '^trace=1'; then say "# note: LLM.CFG has trace=1 (verbose console)"; fi
	return 0
}

# raw_arch: RAW_ARCH, the raw image's architecture: arm64 (default) or amd64,
# as in the file name; AWS_ARCH its name on AWS. The row must list the
# platform linux/RAW_ARCH.
raw_arch() {
	: "${RAW_ARCH:=arm64}"
	case $RAW_ARCH in
	arm64) AWS_ARCH=arm64 ;;
	amd64) AWS_ARCH=x86_64 ;;
	*) die "RAW_ARCH is arm64 or amd64" ;;
	esac
	case ",$R_PLATFORMS," in *",linux/$RAW_ARCH,"*) ;; *) die "row $ROW has no linux/$RAW_ARCH platform ($R_PLATFORMS)" ;; esac
}

# raw_image: IMG (default: what raw-image.sh built for the row and
# RAW_ARCH), checked against its .sha256 and by cfg_gate; GIB its size
# rounded up.
raw_image() {
	: "${VISIBILITY:=public}"
	case $VISIBILITY in public|private) ;; *) die "VISIBILITY is public or private" ;; esac
	raw_arch
	RAWNAME="$PROJECT-$ROW-v$VERSION-$RAW_ARCH.img"
	: "${IMG:=$WORK/raw/$RAWNAME}"
	if [ ! -f "$IMG" ]; then
		[ -n "$DRY_RUN" ] || die "no $IMG: run raw-image.sh $ROW first (or IMG=file)"
		say "# note: $IMG does not exist yet; sizes below are unknown"
		GIB="?"
		return 0
	fi
	sh "$DIST/verify.sh" --raw "$IMG" >/dev/null || die "$IMG does not match its checksum or signature"
	GIB=$(( ($(wc -c < "$IMG") + 1073741823) / 1073741824 ))
	cfg_gate "$IMG"
}

# publish_gate: after the plan was printed. Under --dry-run the commands are
# printed; otherwise nothing runs without PUBLISH=yes.
publish_gate() {
	if [ -n "$DRY_RUN" ]; then say "# dry run: the commands that would run:"; return 0; fi
	if [ "${PUBLISH:-}" != yes ]; then
		say ""
		say "Nothing was done. To create the resources above, run again with PUBLISH=yes"
		say "(--dry-run prints the commands)."
		exit 2
	fi
}
