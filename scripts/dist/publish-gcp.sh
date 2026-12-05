#!/bin/sh
# publish-gcp.sh [--dry-run] ROW -- the released raw image of a row as a
# Compute Engine image in an image family, usable by every Google Cloud user.
# Refuses to run without PUBLISH=yes; first it prints what it would create.
#
#   GCP_PROJECT       the project that holds the public images (required)
#   GCP_LOCATION      storage location of the image (default us)
#   BUCKET            bucket for the upload (default <project name>-images-<GCP_PROJECT>;
#                     created without public access if it does not exist)
#   FAMILY            image family (default <project>-<model>-<quant>)
#   VISIBILITY        public (default) or private
#   IMG               the image file (default: what raw-image.sh built)
#   CLOUDSDK_CONFIG   gcloud's configuration directory (default: gcloud's own)
#
# It reuses the test rig's pieces (scripts/baremetal/gcp/): pack.py packs the
# image as Compute Engine imports one (disk.raw in a tar.gz, whole GiB, backup
# GPT at the new end), and the image is created with the rig's parameters:
# ARM64, UEFI_COMPATIBLE, GVNIC. Public means the role Compute Image User
# for allAuthenticatedUsers on this one image. An organisation policy that
# restricts sharing to its own domain makes that step fail.
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: publish-gcp.sh [--dry-run] ROW"
row "$1"
has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version
need_var GCP_PROJECT "the Google Cloud project id that holds the images"
: "${GCP_LOCATION:=us}"
: "${BUCKET:=$(safe "$PROJECT")-images-$GCP_PROJECT}"
: "${FAMILY:=$(safe "$PROJECT-$R_MODEL-$R_QUANT")}"
[ "${RAW_ARCH:-arm64}" = arm64 ] || die "the x86 image has not run on this cloud yet: arm64 only (RAW_ARCH)"
raw_image
need_tool gcloud "the Google Cloud CLI"
need_tool python3
export CLOUDSDK_CORE_PROJECT="$GCP_PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1
NAME=$(safe "$PROJECT-$ROW-v$VERSION")
[ "${#NAME}" -le 63 ] || die "image name $NAME is longer than 63 characters"
STATE="$WORK/publish"
TAR="$STATE/$NAME.tar.gz"
OBJ="gs://$BUCKET/dist/$NAME.tar.gz"

say "publish-gcp: image $NAME, family $FAMILY, project $GCP_PROJECT ($VISIBILITY)"
say ""
say "Would create:"
say "  - bucket gs://$BUCKET in $GCP_LOCATION, if it does not exist (no public access)   [free while empty]"
say "  - object $OBJ, deleted again at the end                     [one-time: Cloud Storage]"
say "  - image $NAME in family $FAMILY, stored in $GCP_LOCATION ($GIB GiB of disk, whole GiB)"
say "                                                              [recurring: custom image storage, per GB-month]"
if [ "$VISIBILITY" = public ]; then
	say "  - IAM binding on that image: allAuthenticatedUsers -> roles/compute.imageUser"
	say "    any Google Cloud user can then create instances from it; those are billed to them"
fi
say "To remove: gcloud compute images delete $NAME --project $GCP_PROJECT (or deprecate it to keep it out of the family)."
say ""
publish_gate

g() { run gcloud "$@" --project "$GCP_PROJECT"; }

# 1. pack (rig: gcp/pack.py)
[ -n "$DRY_RUN" ] || mkdir -p "$STATE"
run python3 "$REPO/scripts/baremetal/gcp/pack.py" "$IMG" "$TAR"

# 2. upload (rig: ensure_bucket of gcp/config.sh)
if [ -n "$DRY_RUN" ]; then
	say "+ gcloud storage buckets describe gs://$BUCKET   # if it does not exist:"
	g storage buckets create "gs://$BUCKET" --location "$GCP_LOCATION" --uniform-bucket-level-access --public-access-prevention
elif ! gcloud storage buckets describe "gs://$BUCKET" --project "$GCP_PROJECT" --format='value(name)' >/dev/null 2>&1; then
	g storage buckets create "gs://$BUCKET" --location "$GCP_LOCATION" --uniform-bucket-level-access --public-access-prevention
fi
g storage cp "$TAR" "$OBJ"

# 3. image (rig: make_image of gcp/config.sh, plus the family)
g compute images create "$NAME" --source-uri "$OBJ" --architecture ARM64 \
	--guest-os-features UEFI_COMPATIBLE,GVNIC --family "$FAMILY" --storage-location "$GCP_LOCATION" \
	--description "$PROJECT $VERSION, $R_MODEL $R_QUANT, no operating system" \
	--labels "project=$(safe "$PROJECT"),row=$(safe "$ROW"),version=$(safe "v$VERSION")"
g storage rm "$OBJ"

# 4. public
if [ "$VISIBILITY" = public ]; then
	g compute images add-iam-policy-binding "$NAME" --member=allAuthenticatedUsers --role=roles/compute.imageUser
fi
say "image projects/$GCP_PROJECT/global/images/$NAME, family projects/$GCP_PROJECT/global/images/family/$FAMILY ($VISIBILITY)"
