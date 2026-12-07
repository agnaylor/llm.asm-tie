#!/bin/sh
# licenses.sh [--dry-run] ROW FORM OUTDIR -- the licence texts and the notice
# for one artifact, written into OUTDIR:
#   NOTICE.TXT        what the artifact contains, whose it is, what was changed
#   MIT-LLMASM.TXT    engine, platform, server (licenses/MIT-llm.asm.txt)
#   APACHE-2.0.TXT    the model weights (licenses/Apache-2.0.txt)
#   GO-LICENSE.TXT    Go runtime inside /server (server images only)
#   WEIGHTS-LICENSE.TXT  the weights' own licence, where it is not Apache 2.0
#                     (licenses/weights-MODEL.txt)
# FORM is server, eval or raw. The container build copies OUTDIR to /licenses
# (Dockerfile, build context "licenses"); the raw image gets it as \LICENSES
# on its FAT partition (aarch64/baremetal/mkimage.sh, LICENSES_DIR).
# The names are upper case and 8.3-safe apart from their length, so they read
# the same on the FAT volume and in the container.
#
# Needs COPYRIGHT_NOTICE (the line for this project's own code). Optional:
#   MODEL_REVISION, EXTRA_REVISION   revisions of the upstream repositories
#                                    the weights were taken from
#   EXTRA_UPSTREAM                   the GGUF or Kev repository, if not the row's
. "$(dirname "$0")/config.sh"
[ $# -eq 3 ] || die "usage: licenses.sh [--dry-run] ROW FORM OUTDIR"
row "$1"; FORM=$2; OUT=$3
case $FORM in server|eval|raw) ;; *) die "FORM is server, eval or raw" ;; esac
has_form "$FORM" || die "row $ROW has no $FORM form (forms: $R_FORMS)"
dist_names
need_var COPYRIGHT_NOTICE "the copyright line of this project's own code, e.g. 'Copyright (c) 2026 NAME'"
L="$REPO/licenses"
: "${MODEL_REVISION:=$R_REVISION}"
: "${EXTRA_UPSTREAM:=$R_EXTRA}"
: "${EXTRA_REVISION:=}"

case $R_QUANT in
q8_0) QUANT_DESC="to 8 bits (Q8_0)" ;;
q4_*) QUANT_DESC="to 4 bits ($(printf '%s' "$R_QUANT" | tr a-z A-Z))" ;;
*) QUANT_DESC="($(printf '%s' "$R_QUANT" | tr a-z A-Z))" ;;
esac
rev() { if [ -n "$1" ]; then printf '(revision %s)' "$1"; else printf '(revision not recorded)'; fi; }
fill() {  # fill FRAGMENT: the notice fragment with its @FIELDS@ replaced
	sed -e "s|@COPYRIGHT_NOTICE@|$COPYRIGHT_NOTICE|g" \
	    -e "s|@MODEL_UPSTREAM@|$R_UPSTREAM|g" -e "s|@MODEL_REVISION@|$(rev "$MODEL_REVISION")|g" \
	    -e "s|@GGUF_UPSTREAM@|$EXTRA_UPSTREAM|g" -e "s|@GGUF_REVISION@|$(rev "$EXTRA_REVISION")|g" \
	    -e "s|@KEV_UPSTREAM@|$EXTRA_UPSTREAM|g" -e "s|@KEV_REVISION@|$(rev "$EXTRA_REVISION")|g" \
	    -e "s|@FETCH_URL@|${PIN_URL:-}|g" -e "s|@FETCH_SHA256@|${PIN_SHA:-}|g" \
	    -e "s|@KEV_NAME@|$R_MODEL|g" -e "s|@QUANT@|$(printf '%s' "$R_QUANT" | tr a-z A-Z)|g" -e "s|@QUANT_DESC@|$QUANT_DESC|g" \
	    "$L/notices/$1.txt"
}
if [ "$R_KIND" = fetch ]; then
	gguf_pin || die "row $ROW (fetch) needs its pin file $DIST/pins/$ROW.tsv"
	[ "$FORM" = server ] || die "row $ROW (fetch) has only a server image"
	[ -n "$EXTRA_REVISION" ] || EXTRA_REVISION=$PIN_COMMIT
elif [ "$R_KIND" = gguf ] && [ -z "$EXTRA_REVISION" ] && gguf_pin; then
	EXTRA_REVISION=$PIN_COMMIT
fi
case "$COPYRIGHT_NOTICE$EXTRA_UPSTREAM$MODEL_REVISION$EXTRA_REVISION${PIN_URL:-}" in
*"|"*) die "no | in COPYRIGHT_NOTICE, EXTRA_UPSTREAM or the revisions" ;;
esac

notice() {
	say "$PROJECT: $FORM image, model $R_MODEL ($R_QUANT)"
	say "Source: $SOURCE_URL"
	say ""
	say "This artifact contains the following works. The licence texts are the"
	say "files beside this one."
	say ""
	fill engine
	if [ "$FORM" = server ]; then say ""; fill server; fi
	say ""
	# the weights: a fragment of the model's own (model-MODEL.txt), else the Qwen one of the engine build
	if [ -f "$L/notices/model-$R_MODEL.txt" ]; then fill "model-$R_MODEL"; GGUF_NOTE=gguf-plain
	else
		case $R_ARCH in qwen3) fill qwen3 ;; qwen35) fill qwen35 ;; *) die "row $ROW: unknown arch $R_ARCH" ;; esac
		GGUF_NOTE=gguf
	fi
	case $R_KIND in
	export) say ""; fill changes-export ;;
	gguf)   [ -n "$EXTRA_UPSTREAM" ] || die "row $ROW: the GGUF repository is not known (EXTRA_UPSTREAM=)"
	        say ""; fill "$GGUF_NOTE" ;;
	fetch)  say ""; fill "$GGUF_NOTE"; say ""; fill fetch ;;
	kev)    [ -n "$EXTRA_UPSTREAM" ] && [ "$EXTRA_UPSTREAM" != unknown ] || die "row $ROW: the Kev repository is not known (EXTRA_UPSTREAM=)"
	        say ""; fill kev; say ""; fill changes-kev; say ""; fill kev-data ;;
	*) die "row $ROW: unknown kind $R_KIND" ;;
	esac
}

if [ -n "$DRY_RUN" ]; then
	say "# would write into $OUT: NOTICE.TXT MIT-LLMASM.TXT APACHE-2.0.TXT$([ "$FORM" = server ] && echo ' GO-LICENSE.TXT')"
	say "# NOTICE.TXT would read:"
	notice | sed 's/^/    /'
	exit 0
fi
mkdir -p "$OUT"
rm -f "$OUT/NOTICE.TXT" "$OUT/MIT-LLMASM.TXT" "$OUT/APACHE-2.0.TXT" "$OUT/GO-LICENSE.TXT" "$OUT/WEIGHTS-LICENSE.TXT"
notice > "$OUT/NOTICE.TXT.tmp"
if grep -q '@[A-Z_]*@' "$OUT/NOTICE.TXT.tmp"; then
	rm -f "$OUT/NOTICE.TXT.tmp"; die "a notice fragment has a field this script does not fill"
fi
mv "$OUT/NOTICE.TXT.tmp" "$OUT/NOTICE.TXT"
cp "$L/MIT-llm.asm.txt" "$OUT/MIT-LLMASM.TXT"
cp "$L/Apache-2.0.txt" "$OUT/APACHE-2.0.TXT"
[ "$FORM" = server ] && cp "$L/BSD-3-Clause-Go.txt" "$OUT/GO-LICENSE.TXT"
[ ! -f "$L/weights-$R_MODEL.txt" ] || cp "$L/weights-$R_MODEL.txt" "$OUT/WEIGHTS-LICENSE.TXT"
say "$OUT: $(ls "$OUT" | tr '\n' ' ')"
