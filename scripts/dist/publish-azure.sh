#!/bin/sh
# publish-azure.sh [--dry-run] ROW -- the released raw image of a row as an
# image version in an Azure Compute Gallery, shared as a community gallery.
# Refuses to run without PUBLISH=yes; first it prints what it would create.
#
#   SUBSCRIPTION      the Azure subscription id (required)
#   LOCATION          region of the gallery (default westus2)
#   TARGET_REGIONS    regions the version is replicated to (default: $LOCATION)
#   RG                resource group (default <project>-images)
#   GALLERY           gallery name: letters, digits, . and _ (default <project>_images)
#   VISIBILITY        public (default: community gallery) or private
#   community galleries show these to everyone; PUBLISHER_EMAIL and EULA_URL
#   have no default:
#     PUBLIC_PREFIX (default $PROJECT), PUBLISHER_URI (default $SOURCE_URL),
#     PUBLISHER_EMAIL, EULA_URL
#   IMAGE_FEATURES    --features of the image definition (default none), e.g.
#                     "DiskControllerTypes=SCSI,NVMe" for the NVMe-only v6 and v7 sizes
#   RAW_ARCH          arm64 (default) or amd64: which of the row's raw images;
#                     amd64 makes an x64 image definition named <project>-<row>-amd64
#   IMG               the image file (default: what raw-image.sh built)
#
# It reuses the test rig's pieces (scripts/baremetal/azure/): vhd.py makes
# the fixed VHD, the upload is 2-upload.sh's page blob in a storage account
# without public blob access. Where the rig attaches the VHD as a managed
# disk, this makes a gallery image version from it: generation 2, Arm64 or x64,
# "Specialized" (the image has no guest agent, so Azure must not wait for
# one). VERSION must be three numbers (Azure's rule for image versions).
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: publish-azure.sh [--dry-run] ROW"
row "$1"
has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version
case $VERSION in *[!0-9.]*) die "VERSION=$VERSION: an Azure image version is MAJOR.MINOR.PATCH, numbers only" ;; esac
need_var SUBSCRIPTION "the Azure subscription id"
: "${LOCATION:=westus2}"
: "${TARGET_REGIONS:=$LOCATION}"
: "${RG:=$(safe "$PROJECT")-images}"
: "${GALLERY:=$(safe "$PROJECT" | tr - _)_images}"
: "${REPLICAS:=1}"
: "${PUBLIC_PREFIX:=$(safe "$PROJECT")}"
: "${PUBLISHER_URI:=$SOURCE_URL}"
: "${IMAGE_FEATURES:=}"
raw_image
if [ "$RAW_ARCH" = amd64 ]; then AZ_ARCH=x64; else AZ_ARCH=Arm64; fi
if [ "$VISIBILITY" = public ]; then
	need_var PUBLISHER_EMAIL "the support address shown publicly on the community gallery"
	need_var EULA_URL "the legal agreement URL shown publicly (for example the licence notes of the release)"
fi
need_tool az "the Azure CLI"
need_tool python3
DEF="$(safe "$PROJECT")-$(safe "$ROW")"
[ "$RAW_ARCH" = arm64 ] || DEF="$DEF-$RAW_ARCH"
STATE="$WORK/publish"
VHD="$STATE/${RAWNAME%.img}.vhd"
SA=$(cat "$STATE/azure-storage" 2>/dev/null || true)
[ -n "$SA" ] || SA="img$(LC_ALL=C tr -dc 'a-z0-9' < /dev/urandom | head -c 16)"
BLOB="https://$SA.blob.core.windows.net/vhds/${RAWNAME%.img}.vhd"
NREG=$(printf '%s\n' $TARGET_REGIONS | wc -l | tr -d ' ')

say "publish-azure: gallery $GALLERY, image $DEF, version $VERSION ($VISIBILITY), subscription $SUBSCRIPTION"
say ""
say "Would create (kept unless noted):"
say "  - resource group $RG in $LOCATION, if it does not exist                       [free]"
say "  - storage account $SA with the VHD as a page blob ($GIB GiB), both deleted at the end   [one-time: blob storage]"
say "  - gallery $GALLERY$([ "$VISIBILITY" = public ] && echo ", shared as a community gallery with the public prefix '$PUBLIC_PREFIX'")"
say "  - image definition $DEF (publisher $OWNER, offer $PROJECT, sku $ROW$([ "$RAW_ARCH" = arm64 ] || echo "-$RAW_ARCH"); Linux, V2, $AZ_ARCH, Specialized)"
say "  - image version $VERSION with $REPLICAS replica(s) in each of: $TARGET_REGIONS"
say "                                              [recurring: charged as snapshot storage, per replica and per region ($NREG region(s))]"
if [ "$VISIBILITY" = public ]; then
	say "  - public for every Azure user, with these shown to them: prefix '$PUBLIC_PREFIX', $PUBLISHER_URI, $PUBLISHER_EMAIL, $EULA_URL"
fi
say "To remove: az sig image-version delete, az sig image-definition delete, az sig share reset, az sig delete."
say ""
publish_gate

az_() { run az "$@" --subscription "$SUBSCRIPTION" --only-show-errors; }

# 1. fixed VHD (rig: azure/vhd.py)
[ -n "$DRY_RUN" ] || mkdir -p "$STATE"
run python3 "$REPO/scripts/baremetal/azure/vhd.py" "$IMG" "$VHD"

# 2. resource group, storage account, page blob (rig: azure/2-upload.sh)
az_ group create --name "$RG" --location "$LOCATION" --tags "purpose=$(safe "$PROJECT")-images" -o none
[ -n "$DRY_RUN" ] || printf '%s\n' "$SA" > "$STATE/azure-storage"
az_ storage account create -g "$RG" -n "$SA" -l "$LOCATION" --sku Standard_LRS --kind StorageV2 \
	--min-tls-version TLS1_2 --allow-blob-public-access false -o none
cap SAKEY az storage account keys list -g "$RG" -n "$SA" --query '[0].value' -o tsv --subscription "$SUBSCRIPTION" --only-show-errors
if [ -z "$DRY_RUN" ]; then export AZURE_STORAGE_ACCOUNT="$SA" AZURE_STORAGE_KEY="$SAKEY"; fi
az_ storage container create --name vhds -o none
az_ storage blob upload --container-name vhds --name "${RAWNAME%.img}.vhd" --file "$VHD" --type page --overwrite -o none

# 3. gallery, definition, version
if [ "$VISIBILITY" = public ]; then
	az_ sig create -g "$RG" --gallery-name "$GALLERY" -l "$LOCATION" --permissions community \
		--publisher-uri "$PUBLISHER_URI" --publisher-email "$PUBLISHER_EMAIL" --eula "$EULA_URL" \
		--public-name-prefix "$PUBLIC_PREFIX" -o none
else
	az_ sig create -g "$RG" --gallery-name "$GALLERY" -l "$LOCATION" -o none
fi
set -- sig image-definition create -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" -l "$LOCATION" \
	--publisher "$OWNER" --offer "$PROJECT" --sku "$ROW$([ "$RAW_ARCH" = arm64 ] || echo "-$RAW_ARCH")" --os-type Linux --os-state Specialized \
	--hyper-v-generation V2 --architecture "$AZ_ARCH" \
	--description "$PROJECT, $R_MODEL $R_QUANT, no operating system" -o none
[ -n "$IMAGE_FEATURES" ] && set -- "$@" --features "$IMAGE_FEATURES"
az_ "$@"
# shellcheck disable=SC2086
az_ sig image-version create -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" \
	--gallery-image-version "$VERSION" -l "$LOCATION" --os-vhd-storage-account "$SA" --os-vhd-uri "$BLOB" \
	--target-regions $TARGET_REGIONS --replica-count "$REPLICAS" -o none

# 4. the upload is no longer needed
az_ storage account delete -g "$RG" -n "$SA" --yes -o none
[ -n "$DRY_RUN" ] || : > "$STATE/azure-storage"

# 5. public
if [ "$VISIBILITY" = public ]; then
	az_ sig share enable-community -g "$RG" --gallery-name "$GALLERY" -o none
	cap PUBNAME az sig show -g "$RG" --gallery-name "$GALLERY" --sharing-profile \
		--query 'sharingProfile.communityGalleryInfo.publicNames[0]' -o tsv --subscription "$SUBSCRIPTION" --only-show-errors
	say "community gallery $PUBNAME: /CommunityGalleries/$PUBNAME/Images/$DEF/Versions/$VERSION"
else
	say "gallery $GALLERY: image $DEF version $VERSION (private)"
fi
