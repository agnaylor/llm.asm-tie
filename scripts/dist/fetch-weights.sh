#!/bin/sh
# fetch-weights.sh [--dry-run] ROW -- get the model file of a row for a
# release build, from pinned sources only. Prints the path as WEIGHTS=...
# (and appends it to $GITHUB_ENV in a workflow).
#
# What it can do today:
#   qwen3-0.6b-q8_0, qwen3-1.7b-q8_0
#       scripts/ci_fetch_model.sh: the Hugging Face checkpoint at a pinned
#       revision with pinned SHA-256 sums, exported with this tree's exporter.
#   gguf rows
#       one file from the row's GGUF repository, pinned by the pin file
#       scripts/dist/pins/ROW.tsv (one line: repository, commit, file,
#       sha256, size in bytes) or else by all three of EXTRA_REVISION (commit
#       of that repository), GGUF_SHA256, and GGUF_FILE if the name is not
#       <Model>-<QUANT>.gguf.
#   fetch rows
#       nothing: the image downloads the file of its pin file (as for a gguf
#       row) on first start. Only checks the pin file.
#   kev rows
#       every file of the base and of the Kev checkpoint from the pin file
#       scripts/dist/pins/ROW.tsv (repository, commit, file, sha256; see
#       below), then scripts/export_weights.py --kev. Writes ROW.asmbin and
#       ROW.asmbin.kev; the downloads are deleted afterwards.
#   other export rows with a pin file (Qwen3-Embedding, Qwen3-Reranker)
#       the checkpoint's files from the pin file, then scripts/export_weights.py.
# Every other row (Q4_K exports, Qwen3-4B, Qwen3.5, a row without a pin
# file) has no pinned recipe yet: export it by hand (docs/MODELS.md) and
# pass WEIGHTS=file to build-push.sh / raw-image.sh. The script says so and
# exits with status 3.
#
# Pin file: tab-separated, '#' comments. A line per file:
#   REPOSITORY  COMMIT  FILE  SHA256
# REPOSITORY is the row's upstream (the base, from models.tsv) or its
# extra_upstream (the Kev checkpoint); COMMIT the full 40-hex commit id;
# FILE a plain name in that repository's top directory. Optional lines
#   export  -  ROW.asmbin      SHA256
#   export  -  ROW.asmbin.kev  SHA256
# pin the exported files. SHA256 may be "-" for a file Hugging Face stores
# without an LFS checksum (config.json and the like): it is then pinned by
# the commit alone, which the pin file allows only when it also pins the
# exported ROW.asmbin, so every byte that goes into the export is checked
# through the export's checksum.
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: fetch-weights.sh [--dry-run] ROW"
row "$1"
: "${HF_ENDPOINT:=https://huggingface.co}"

done_with() {
	say "WEIGHTS=$1"
	if [ -z "$DRY_RUN" ] && [ -n "${GITHUB_ENV:-}" ]; then say "WEIGHTS=$1" >> "$GITHUB_ENV"; fi
	exit 0
}

case "$R_KIND:$ROW" in
export:qwen3-0.6b-q8_0|export:qwen3-1.7b-q8_0)
	SIZE=${R_MODEL#qwen3-}
	run bash "$REPO/scripts/ci_fetch_model.sh" "$SIZE"
	done_with "$REPO/models/qwen3-$SIZE-q8_0.asmbin" ;;
gguf:*)
	: "${EXTRA_UPSTREAM:=$R_EXTRA}"
	GGUF_SIZE=""
	if gguf_pin; then
		EXTRA_REVISION=$PIN_COMMIT GGUF_SHA256=$PIN_SHA GGUF_FILE=$PIN_FILE GGUF_SIZE=$PIN_SIZE
		say "EXTRA_REVISION=$EXTRA_REVISION"
		if [ -z "$DRY_RUN" ] && [ -n "${GITHUB_ENV:-}" ]; then say "EXTRA_REVISION=$EXTRA_REVISION" >> "$GITHUB_ENV"; fi
	fi
	need_var EXTRA_REVISION "the commit of $EXTRA_UPSTREAM the file is taken from (not a branch name), or a pin file $DIST/pins/$ROW.tsv"
	need_var GGUF_SHA256 "the sha256 the file must have"
	case $EXTRA_REVISION in main|master) die "EXTRA_REVISION is a commit id, not a branch" ;; esac
	if [ -z "${GGUF_FILE:-}" ]; then
		_m=${EXTRA_UPSTREAM##*/}
		GGUF_FILE="${_m%-GGUF}-$(printf '%s' "$R_QUANT" | tr 'a-z' 'A-Z').gguf"
	fi
	need_tool curl
	DEST="$WORK/weights/$GGUF_FILE"
	URL="$HF_ENDPOINT/$EXTRA_UPSTREAM/resolve/$EXTRA_REVISION/$GGUF_FILE"
	if [ -z "$DRY_RUN" ]; then
		mkdir -p "$WORK/weights"
		if [ ! -f "$DEST" ] || [ "$(sha256_of "$DEST")" != "$GGUF_SHA256" ]; then
			if [ -n "${HF_TOKEN:-}" ]; then
				curl -fsSL --retry 5 --retry-delay 5 -H "Authorization: Bearer $HF_TOKEN" -o "$DEST.part" "$URL"
			else
				curl -fsSL --retry 5 --retry-delay 5 -o "$DEST.part" "$URL"
			fi
			GOT=$(sha256_of "$DEST.part")
			[ "$GOT" = "$GGUF_SHA256" ] || { rm -f "$DEST.part"; die "$URL: sha256 is $GOT, expected $GGUF_SHA256"; }
			[ -z "$GGUF_SIZE" ] || [ "$(wc -c < "$DEST.part" | tr -d ' ')" = "$GGUF_SIZE" ] || die "$URL: not $GGUF_SIZE bytes"
			mv "$DEST.part" "$DEST"
		fi
	else
		say "+ curl -fsSL --retry 5 -o $DEST $URL   # then check sha256 $GGUF_SHA256"
	fi
	done_with "$DEST" ;;
fetch:*)
	# nothing goes into the image: the server downloads the pinned file on
	# first start (build-push.sh bakes the URL and checksum into it)
	gguf_pin || die "row $ROW (fetch) needs its pin file $DIST/pins/$ROW.tsv"
	say "EXTRA_REVISION=$PIN_COMMIT"
	say "# $ROW: the image downloads $PIN_URL (sha256 $PIN_SHA) when it starts; nothing to fetch now"
	if [ -z "$DRY_RUN" ] && [ -n "${GITHUB_ENV:-}" ]; then say "EXTRA_REVISION=$PIN_COMMIT" >> "$GITHUB_ENV"; fi
	exit 0 ;;
kev:*)
	PINS="$DIST/pins/$ROW.tsv"
	[ -f "$PINS" ] || { say "fetch-weights: row $ROW has no pin file $PINS (docs/DISTRIBUTION.md, Kev rows)." >&2; exit 3; }
	need_tool curl
	SRC="$WORK/src"
	DEST="$WORK/weights/$ROW.asmbin"
	EXPORT_SHA=""; KEVHEAD_SHA=""; UNHASHED=""
	_tab=$(printf '\t')
	# check every line before anything is downloaded
	NBASE=0; NKEV=0; BASE_COMMIT=""; KEV_COMMIT=""
	while IFS=$_tab read -r P_REPO P_COMMIT P_FILE P_SHA P_MORE; do
		case $P_REPO in ""|"#"*) continue ;; esac
		[ -z "$P_MORE" ] || die "$PINS: more than four fields in the line of $P_FILE"
		if [ "$P_SHA" = - ] && [ "$P_REPO" != export ]; then
			UNHASHED="$UNHASHED $P_FILE"
		else
			case $P_SHA in *[!0-9a-f]*|"") die "$PINS: $P_FILE: sha256 is not 64 hex digits" ;; esac
			[ ${#P_SHA} -eq 64 ] || die "$PINS: $P_FILE: sha256 is not 64 hex digits"
		fi
		if [ "$P_REPO" = export ]; then
			case $P_FILE in
			"$ROW.asmbin") EXPORT_SHA=$P_SHA ;;
			"$ROW.asmbin.kev") KEVHEAD_SHA=$P_SHA ;;
			*) die "$PINS: an export line names $P_FILE, not $ROW.asmbin or $ROW.asmbin.kev" ;;
			esac
			continue
		fi
		case $P_COMMIT in *[!0-9a-f]*|"") die "$PINS: $P_FILE: commit is not 40 hex digits" ;; esac
		[ ${#P_COMMIT} -eq 40 ] || die "$PINS: $P_FILE: commit is not 40 hex digits"
		case $P_FILE in ""|*/*|.*) die "$PINS: '$P_FILE' is not a plain file name" ;; esac
		if [ "$P_REPO" = "$R_UPSTREAM" ]; then
			[ "$NBASE" -eq 0 ] || [ "$P_COMMIT" = "$BASE_COMMIT" ] || die "$PINS: two commits of $P_REPO"
			BASE_COMMIT=$P_COMMIT; NBASE=$((NBASE + 1))
		elif [ "$P_REPO" = "$R_EXTRA" ]; then
			[ "$NKEV" -eq 0 ] || [ "$P_COMMIT" = "$KEV_COMMIT" ] || die "$PINS: two commits of $P_REPO"
			KEV_COMMIT=$P_COMMIT; NKEV=$((NKEV + 1))
		else die "$PINS: $P_REPO is neither the row's upstream ($R_UPSTREAM) nor its extra_upstream ($R_EXTRA)"
		fi
	done < "$PINS"
	[ "$NBASE" -gt 0 ] && [ "$NKEV" -gt 0 ] || die "$PINS: needs files of both $R_UPSTREAM and $R_EXTRA"
	[ -z "$UNHASHED" ] || [ -n "$EXPORT_SHA" ] || die "$PINS: files without a sha256 ($UNHASHED ) need the export line of $ROW.asmbin"
	[ -z "$R_REVISION" ] || [ "$R_REVISION" = "$BASE_COMMIT" ] || die "$PINS: $R_UPSTREAM at $BASE_COMMIT, models.tsv says $R_REVISION"
	# the revisions, for the notice (licenses.sh) and the labels and attestation (build-push.sh)
	say "MODEL_REVISION=$BASE_COMMIT"
	say "EXTRA_REVISION=$KEV_COMMIT"
	if [ -z "$DRY_RUN" ] && [ -n "${GITHUB_ENV:-}" ]; then
		printf 'MODEL_REVISION=%s\nEXTRA_REVISION=%s\n' "$BASE_COMMIT" "$KEV_COMMIT" >> "$GITHUB_ENV"
	fi
	if [ -z "$DRY_RUN" ]; then mkdir -p "$SRC/base" "$SRC/kev" "$WORK/weights"; fi
	while IFS=$_tab read -r P_REPO P_COMMIT P_FILE P_SHA P_MORE; do
		case $P_REPO in ""|"#"*|export) continue ;; esac
		if [ "$P_REPO" = "$R_UPSTREAM" ]; then D="$SRC/base"; else D="$SRC/kev"; fi
		URL="$HF_ENDPOINT/$P_REPO/resolve/$P_COMMIT/$P_FILE"
		if [ -n "$DRY_RUN" ]; then
			if [ "$P_SHA" = - ]; then say "+ curl -fsSL --retry 5 -o $D/$P_FILE $URL   # pinned by the commit (and the export's sha256)"
			else say "+ curl -fsSL --retry 5 -o $D/$P_FILE $URL   # then check sha256 $P_SHA"; fi
			continue
		fi
		if [ "$P_SHA" != - ] && [ -f "$D/$P_FILE" ] && [ "$(sha256_of "$D/$P_FILE")" = "$P_SHA" ]; then continue; fi
		if [ -n "${HF_TOKEN:-}" ]; then
			curl -fsSL --retry 5 --retry-delay 5 -H "Authorization: Bearer $HF_TOKEN" -o "$D/$P_FILE.part" "$URL"
		else
			curl -fsSL --retry 5 --retry-delay 5 -o "$D/$P_FILE.part" "$URL"
		fi
		GOT=$(sha256_of "$D/$P_FILE.part")
		[ "$P_SHA" = - ] || [ "$GOT" = "$P_SHA" ] || die "$URL: sha256 is $GOT, expected $P_SHA"
		mv "$D/$P_FILE.part" "$D/$P_FILE"
	done < "$PINS"
	run python3 "$REPO/scripts/export_weights.py" --model-dir "$SRC/base" --kev "$SRC/kev" --out "$DEST"
	if [ -z "$DRY_RUN" ]; then
		[ -s "$DEST" ] && [ -s "$DEST.kev" ] || die "the export wrote no $DEST with $DEST.kev"
		if [ -n "$EXPORT_SHA" ]; then
			GOT=$(sha256_of "$DEST")
			[ "$GOT" = "$EXPORT_SHA" ] || die "$DEST: sha256 is $GOT, the pin file says $EXPORT_SHA"
		fi
		if [ -n "$KEVHEAD_SHA" ]; then
			GOT=$(sha256_of "$DEST.kev")
			[ "$GOT" = "$KEVHEAD_SHA" ] || die "$DEST.kev: sha256 is $GOT, the pin file says $KEVHEAD_SHA"
		fi
		rm -rf "${SRC:?}"
	else
		[ -z "$EXPORT_SHA" ] || say "+ check sha256 $EXPORT_SHA of $DEST"
		[ -z "$KEVHEAD_SHA" ] || say "+ check sha256 $KEVHEAD_SHA of $DEST.kev"
		say "+ rm -rf $SRC"
	fi
	done_with "$DEST" ;;
export:*)
	# any other export row with a pin file: the checkpoint's files from the
	# row's upstream at one commit, then this tree's exporter
	PINS="$DIST/pins/$ROW.tsv"
	[ -f "$PINS" ] || {
		say "fetch-weights: row $ROW ($R_KIND, $R_UPSTREAM) has no pinned recipe and no pin file $PINS." >&2
		say "Export the file by hand (docs/MODELS.md) and pass WEIGHTS=file." >&2
		exit 3; }
	need_tool curl
	SRC="$WORK/src"
	DEST="$WORK/weights/$ROW.asmbin"
	EXPORT_SHA=""; UNHASHED=""; COMMIT=""; NFILES=0
	_tab=$(printf '\t')
	while IFS=$_tab read -r P_REPO P_COMMIT P_FILE P_SHA P_MORE; do
		case $P_REPO in ""|"#"*) continue ;; esac
		[ -z "$P_MORE" ] || die "$PINS: more than four fields in the line of $P_FILE"
		if [ "$P_SHA" = - ] && [ "$P_REPO" != export ]; then
			UNHASHED="$UNHASHED $P_FILE"
		else
			case $P_SHA in *[!0-9a-f]*|"") die "$PINS: $P_FILE: sha256 is not 64 hex digits" ;; esac
			[ ${#P_SHA} -eq 64 ] || die "$PINS: $P_FILE: sha256 is not 64 hex digits"
		fi
		if [ "$P_REPO" = export ]; then
			[ "$P_FILE" = "$ROW.asmbin" ] || die "$PINS: an export line names $P_FILE, not $ROW.asmbin"
			EXPORT_SHA=$P_SHA; continue
		fi
		[ "$P_REPO" = "$R_UPSTREAM" ] || die "$PINS: $P_REPO is not the row's upstream ($R_UPSTREAM)"
		case $P_COMMIT in *[!0-9a-f]*|"") die "$PINS: $P_FILE: commit is not 40 hex digits" ;; esac
		[ ${#P_COMMIT} -eq 40 ] || die "$PINS: $P_FILE: commit is not 40 hex digits"
		case $P_FILE in ""|*/*|.*) die "$PINS: '$P_FILE' is not a plain file name" ;; esac
		[ -z "$COMMIT" ] || [ "$P_COMMIT" = "$COMMIT" ] || die "$PINS: two commits of $P_REPO"
		COMMIT=$P_COMMIT; NFILES=$((NFILES + 1))
	done < "$PINS"
	[ "$NFILES" -gt 0 ] || die "$PINS: no files of $R_UPSTREAM"
	[ -z "$UNHASHED" ] || [ -n "$EXPORT_SHA" ] || die "$PINS: files without a sha256 ($UNHASHED ) need the export line of $ROW.asmbin"
	[ -z "$R_REVISION" ] || [ "$R_REVISION" = "$COMMIT" ] || die "$PINS: $R_UPSTREAM at $COMMIT, models.tsv says $R_REVISION"
	say "MODEL_REVISION=$COMMIT"
	if [ -z "$DRY_RUN" ] && [ -n "${GITHUB_ENV:-}" ]; then printf 'MODEL_REVISION=%s\n' "$COMMIT" >> "$GITHUB_ENV"; fi
	if [ -z "$DRY_RUN" ]; then mkdir -p "$SRC/base" "$WORK/weights"; fi
	while IFS=$_tab read -r P_REPO P_COMMIT P_FILE P_SHA P_MORE; do
		case $P_REPO in ""|"#"*|export) continue ;; esac
		URL="$HF_ENDPOINT/$P_REPO/resolve/$P_COMMIT/$P_FILE"
		if [ -n "$DRY_RUN" ]; then
			if [ "$P_SHA" = - ]; then say "+ curl -fsSL --retry 5 -o $SRC/base/$P_FILE $URL   # pinned by the commit (and the export's sha256)"
			else say "+ curl -fsSL --retry 5 -o $SRC/base/$P_FILE $URL   # then check sha256 $P_SHA"; fi
			continue
		fi
		if [ -n "${HF_TOKEN:-}" ]; then
			curl -fsSL --retry 5 --retry-delay 5 -H "Authorization: Bearer $HF_TOKEN" -o "$SRC/base/$P_FILE.part" "$URL"
		else
			curl -fsSL --retry 5 --retry-delay 5 -o "$SRC/base/$P_FILE.part" "$URL"
		fi
		GOT=$(sha256_of "$SRC/base/$P_FILE.part")
		[ "$P_SHA" = - ] || [ "$GOT" = "$P_SHA" ] || die "$URL: sha256 is $GOT, expected $P_SHA"
		mv "$SRC/base/$P_FILE.part" "$SRC/base/$P_FILE"
	done < "$PINS"
	run python3 "$REPO/scripts/export_weights.py" --model-dir "$SRC/base" --out "$DEST"
	if [ -z "$DRY_RUN" ]; then
		[ -s "$DEST" ] || die "the export wrote no $DEST"
		if [ -n "$EXPORT_SHA" ]; then
			GOT=$(sha256_of "$DEST")
			[ "$GOT" = "$EXPORT_SHA" ] || die "$DEST: sha256 is $GOT, the pin file says $EXPORT_SHA"
		fi
		rm -rf "${SRC:?}"
	else
		[ -z "$EXPORT_SHA" ] || say "+ check sha256 $EXPORT_SHA of $DEST"
		say "+ rm -rf $SRC"
	fi
	done_with "$DEST" ;;
*)
	say "fetch-weights: row $ROW ($R_KIND, $R_UPSTREAM${R_EXTRA:+ + $R_EXTRA}) has no pinned recipe." >&2
	say "Export the file by hand (docs/MODELS.md) and pass WEIGHTS=file." >&2
	exit 3 ;;
esac
