#!/bin/sh
# site-images.sh [--dry-run] DIR -- write the image list (images.sh) as the
# file `images` at the top of the site branch checked out in DIR, and push it.
#   SITE_REMOTE (default origin), SITE_BRANCH (default gh-pages)
#   SITE_GIT_NAME, SITE_GIT_EMAIL   committer (default github-actions[bot])
#   TAGS_FILE                       as for images.sh
#
# Only `images` is committed, and only when its content changed. The commit
# goes on top of the branch as it is on the remote: the branch is fetched
# first, and a push that is refused because the branch moved meanwhile is
# tried again on the new tip, up to three times. Nothing is force-pushed.
# DIR must have no changes of its own: it is reset to the remote branch.
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: site-images.sh [--dry-run] DIR"
SITE=$1
[ -d "$SITE/.git" ] || [ -f "$SITE/.git" ] || die "$SITE is not a git checkout"
: "${SITE_REMOTE:=origin}" "${SITE_BRANCH:=gh-pages}"
: "${SITE_GIT_NAME:=github-actions[bot]}"
: "${SITE_GIT_EMAIL:=41898282+github-actions[bot]@users.noreply.github.com}"
MSG="images${VERSION:+: v$VERSION}"
TMPF=$(mktemp "${TMPDIR:-/tmp}/images.XXXXXX")
trap 'rm -f "${TMPF:?}"' EXIT
if [ -n "$DRY_RUN" ] && [ -z "${TAGS_FILE:-}" ]; then
	sh "$DIST/images.sh" --dry-run
else
	sh "$DIST/images.sh" > "$TMPF"
	[ -s "$TMPF" ] || die "images.sh wrote nothing"
fi
if [ -n "$DRY_RUN" ]; then
	[ -s "$TMPF" ] && sed 's/^/    /' "$TMPF"
	say "+ git -C $SITE fetch $SITE_REMOTE $SITE_BRANCH; reset to it; write images; commit '$MSG' if it changed; git push $SITE_REMOTE HEAD:$SITE_BRANCH (no force; tried again on a moved branch)"
	exit 0
fi
[ -z "$(git -C "$SITE" status --porcelain)" ] || die "$SITE has changes of its own"
g() { git -C "$SITE" -c user.name="$SITE_GIT_NAME" -c user.email="$SITE_GIT_EMAIL" -c commit.gpgsign=false "$@"; }
for _try in 1 2 3; do
	g fetch -q "$SITE_REMOTE" "$SITE_BRANCH" || die "cannot fetch $SITE_BRANCH from $SITE_REMOTE"
	g checkout -q --detach FETCH_HEAD
	cp "$TMPF" "$SITE/images"
	g add images
	if g diff --cached --quiet; then
		say "images: unchanged on $SITE_BRANCH"
		exit 0
	fi
	g commit -q -m "$MSG"
	if g push -q "$SITE_REMOTE" "HEAD:refs/heads/$SITE_BRANCH"; then
		say "images: committed to $SITE_BRANCH ($(g rev-parse --short HEAD))"
		exit 0
	fi
	say "images: push refused (the branch moved?); again on its new tip"
	g reset -q --hard FETCH_HEAD
done
die "images: could not push to $SITE_BRANCH after three tries"
