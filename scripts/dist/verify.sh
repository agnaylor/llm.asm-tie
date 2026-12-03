#!/bin/sh
# verify.sh [--dry-run] IMAGE          verify a container image
# verify.sh [--dry-run] --raw FILE     verify a raw disk image file
#
# What a user runs. IMAGE is any reference (canonical registry or a mirror,
# a tag or @sha256:...). It checks, with cosign:
#   1. the signature over the image digest, made by the project's release
#      workflow (keyless) or by the project's key (COSIGN_PUBKEY=file);
#   2. the signed attestation that names the model inside, and prints it:
#      model, quantization, sha256 of the weights, upstream, licences;
# and then lists the provenance and SBOM attestations buildx attached, if
# docker is at hand. --raw checks FILE against FILE.sha256 and, if it is
# there, the signature bundle FILE.sigstore.json.
#
# The signer is fixed by SOURCE_URL (or PROJECT and OWNER): the certificate
# must come from SOURCE_URL/.github/workflows/release.yml at a tag v*.
# CERT_IDENTITY_REGEXP overrides that.
#
# VERIFY_WAIT=SECONDS (default 0): a registry that has only just received the
# signature or the attestation may answer "not there" for a while (ECR Public
# did, for minutes, after mirror.sh and sign.sh). With VERIFY_WAIT the check
# is repeated, after 5 s, 10 s, 20 s and then every 30 s, until that much
# time was spent waiting, but only while cosign says nothing is there yet
# (no signatures found; no attestations at all; the digest not found; HTTP
# 429 or 5xx; a timeout). A signature or attestation that is there and does
# not verify (another signer, a bad signature, another predicate type) fails
# at once. VERIFY_BACKOFF sets the first pause (seconds).
# The same with cosign alone:
#   cosign verify IMAGE \
#     --certificate-identity-regexp '^https://github\.com/OWNER/PROJECT/\.github/workflows/release\.yml@refs/tags/v' \
#     --certificate-oidc-issuer https://token.actions.githubusercontent.com
. "$(dirname "$0")/config.sh"
MODE=image
if [ "${1:-}" = --raw ]; then MODE=raw; shift; fi
[ $# -eq 1 ] || die "usage: verify.sh [--dry-run] IMAGE | --raw FILE"
if [ -z "${SOURCE_URL:-}" ]; then dist_names; fi
cert_identity
if [ -n "${COSIGN_PUBKEY:-}" ]; then
	IDARGS="--key $COSIGN_PUBKEY"
else
	IDARGS="--certificate-identity-regexp $CERT_IDENTITY_REGEXP --certificate-oidc-issuer $CERT_ISSUER"
fi

if [ "$MODE" = raw ]; then
	F=$1
	[ -f "$F" ] || die "no such file: $F"
	[ -f "$F.sha256" ] || die "no $F.sha256 beside the image"
	WANT=$(cut -d ' ' -f 1 < "$F.sha256")
	GOT=$(sha256_of "$F")
	[ "$WANT" = "$GOT" ] || die "$F: sha256 is $GOT, $F.sha256 says $WANT"
	say "$F: sha256 $GOT matches"
	if [ -f "$F.sigstore.json" ]; then
		need_tool cosign
		# shellcheck disable=SC2086
		run cosign verify-blob --bundle "$F.sigstore.json" $IDARGS "$F"
	else
		say "$F: no signature bundle ($F.sigstore.json) beside it: checksum only"
	fi
	exit 0
fi

REF=$1
need_tool cosign
: "${VERIFY_WAIT:=0}" "${VERIFY_BACKOFF:=5}"
case $VERIFY_WAIT$VERIFY_BACKOFF in *[!0-9]*) die "VERIFY_WAIT and VERIFY_BACKOFF are whole seconds" ;; esac
WAITED=0
PAUSE=$VERIFY_BACKOFF
[ "$PAUSE" -gt 0 ] || PAUSE=1
TMPD=$(mktemp -d "${TMPDIR:-/tmp}/verify.XXXXXX")
trap 'rm -rf "${TMPD:?}"' EXIT

# not_yet FILE: does cosign's error output say only that nothing is there
# (yet)? Messages of cosign 2.x (pkg/cosign/verify.go): "no signatures found"
# for no .sig manifest; "no matching attestations: " with no reason after it
# for no .att manifest (with a reason it is one that did not verify);
# "image tag not found" for a digest the registry does not know.
not_yet() {
	grep -q 'no signatures found' "$1" && return 0
	grep -q 'no matching attestations: *$' "$1" && return 0
	grep -q 'image tag not found\|MANIFEST_UNKNOWN' "$1" && return 0
	grep -qi 'status code 5[0-9][0-9]\|status code 429\|TOOMANYREQUESTS\|i/o timeout\|TLS handshake timeout\|connection reset by peer' "$1" && return 0
	return 1
}
# check WHAT CMD...: run CMD (stdout to $TMPD/out); while it fails with "not
# there yet" and VERIFY_WAIT allows, wait and run it again
check() {
	_what=$1; shift
	while :; do
		"$@" > "$TMPD/out" 2> "$TMPD/err" && return 0
		if ! not_yet "$TMPD/err"; then
			sed 's/^/    /' "$TMPD/err" >&2
			die "$REF: $_what"
		fi
		if [ "$WAITED" -ge "$VERIFY_WAIT" ]; then
			sed 's/^/    /' "$TMPD/err" >&2
			if [ "$VERIFY_WAIT" -gt 0 ]; then die "$REF: $_what (still not there after waiting ${WAITED} s)"; fi
			die "$REF: $_what"
		fi
		[ $((WAITED + PAUSE)) -le "$VERIFY_WAIT" ] || PAUSE=$((VERIFY_WAIT - WAITED))
		say "$REF: not there yet ($(grep -v '^$' "$TMPD/err" | tail -n 1 | cut -c 1-160)); again in ${PAUSE} s"
		sleep "$PAUSE"
		WAITED=$((WAITED + PAUSE))
		PAUSE=$((PAUSE * 2)); [ "$PAUSE" -le 30 ] || PAUSE=30
	done
}

if [ -n "$DRY_RUN" ]; then
	# shellcheck disable=SC2086
	run cosign verify $IDARGS "$REF"
	# shellcheck disable=SC2086
	run cosign verify-attestation --type "$ATTEST_TYPE" $IDARGS "$REF"
	say "+ print the model attestation's predicate"
	[ "$VERIFY_WAIT" -eq 0 ] || say "# each is tried again for up to $VERIFY_WAIT s while the registry says it is not there yet"
else
	# shellcheck disable=SC2086
	check "no valid signature by the expected signer" cosign verify $IDARGS "$REF"
	say "$REF: signature ok"
	# shellcheck disable=SC2086
	check "no model attestation by the expected signer" cosign verify-attestation --type "$ATTEST_TYPE" $IDARGS "$REF"
	python3 -c '
import base64, json, sys
n = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    p = json.loads(base64.b64decode(json.loads(line)["payload"])).get("predicate", {})
    if isinstance(p, dict) and "Data" in p and len(p) <= 2:   # cosign wraps a custom predicate
        try: p = json.loads(p["Data"])
        except (TypeError, ValueError): pass
    print(json.dumps(p, indent=2, sort_keys=True)); n += 1
sys.exit(0 if n else 1)' < "$TMPD/out" || die "$REF: no model attestation by the expected signer"
	say "$REF: model attestation ok"
fi
if command -v docker >/dev/null 2>&1; then
	run docker buildx imagetools inspect "$REF" --format '{{ range $p, $v := .Provenance }}{{ $p }}: provenance {{ end }}{{ range $p, $v := .SBOM }}{{ $p }}: sbom {{ end }}' || true
fi
