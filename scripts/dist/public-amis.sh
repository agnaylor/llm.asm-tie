#!/bin/sh
# public-amis.sh [--dry-run] ROW[:ARCH]... -- make a release's AMIs public,
# as many as the account's public AMI quota allows, in the order given. ARCH
# is arm64 (default) or amd64. The release workflow passes the arm64 rows
# first, then the amd64 ones, each in models.tsv order, so the ARM 0.6B and
# 1.7B AMIs take the free places before any x86 one. Runs once, after
# every raw job made its AMIs with publish-aws.sh DEFER_PUBLIC=yes, so the
# jobs cannot race each other for the last free places.
#
#   PUBLISH_REGIONS   the regions with a copy (default us-west-2)
#   PUBLISH=yes       needed to change anything (publish_gate)
#
# A row is made public only in all its regions or in none: an AMI public in
# one region and private in another would make the instructions wrong. A row
# that does not fit stays private, with a warning and a line in the summary;
# that is not an error, so a full quota never fails a release. For each row
# made public (or public already) it writes
# build/dist/ROW/raw/PROJECT-ROW-vVERSION-ARCH.img.aws.txt, the list the
# release carries. It never makes an older AMI private: that is the owner's
# call (docs/DISTRIBUTION.md, "Public AMIs: the limit and the switch").
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || die "usage: public-amis.sh [--dry-run] ROW[:ARCH]..."
dist_names; dist_version
: "${PUBLISH_REGIONS:=us-west-2}"
need_tool aws "the AWS CLI"
publish_gate
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}

# free places per region: quota minus public AMIs (deprecated ones count)
ROOM=""
for R in $PUBLISH_REGIONS; do
	Q=$(aws service-quotas get-service-quota --region "$R" --service-code ec2 --quota-code L-0E3CBAB9 \
	    --query Quota.Value --output text 2>/dev/null) || Q=""
	Q=${Q%%.*}; case $Q in ''|*[!0-9]*) Q=5 ;; esac
	P=$(aws ec2 describe-images --region "$R" --owners self --include-deprecated \
	    --filters Name=is-public,Values=true --query 'length(Images)' --output text)
	case $P in ''|*[!0-9]*) die "$R: could not count the account's public AMIs ($P)" ;; esac
	say "$R: $P public AMIs of a quota of $Q"
	ROOM="$ROOM $R=$((Q - P))"
done
room() { printf '%s\n' $ROOM | sed -n "s/^$1=//p"; }
take() { ROOM=$(printf '%s\n' $ROOM | awk -F= -v r="$1" '{ if ($1 == r) $2 = $2 - 1; print $1 "=" $2 }' | tr '\n' ' '); }

{ echo "### public AMIs v$VERSION"; } >> "$SUMMARY"
for ARG in "$@"; do
	case $ARG in *:*) RAW_ARCH=${ARG#*:} ;; *) RAW_ARCH=arm64 ;; esac
	row "${ARG%%:*}"; raw_arch
	NAME="$PROJECT-$ROW-v$VERSION-$RAW_ARCH"
	LIST="" NEED="" MISSING="" SHA="" OWNER=""
	for R in $PUBLISH_REGIONS; do
		LINE=$(aws ec2 describe-images --region "$R" --owners self --filters "Name=name,Values=$NAME" \
		       --query 'Images[0].[ImageId,Public,OwnerId,Description]' --output text)
		# shellcheck disable=SC2086
		set -- $LINE
		case ${1:-None} in ami-*) ;; *) MISSING="$MISSING $R"; continue ;; esac
		AMI=$1; PUB=$2; OWNER=$3
		[ -n "$SHA" ] || SHA=$(printf '%s\n' "$LINE" | sed -n 's/.*raw image sha256 \([0-9a-f]\{64\}\).*/\1/p')
		LIST="$LIST$R $AMI
"
		case $PUB in True|true) ;; *) NEED="$NEED $R:$AMI" ;; esac
	done
	if [ -n "$MISSING" ]; then
		say "::warning::$NAME has no AMI in:$MISSING; left as it is"
		echo "- $ROW $RAW_ARCH: no AMI in$MISSING, not made public" >> "$SUMMARY"
		continue
	fi
	SHORT=""
	for X in $NEED; do R=${X%%:*}; [ "$(room "$R")" -ge 1 ] || SHORT="$SHORT $R"; done
	if [ -n "$SHORT" ]; then
		say "::warning::$NAME stays private: the public AMI quota is full in$SHORT. The import image makes it in a user's own account; raise the quota (Service Quotas ec2 L-0E3CBAB9) or make older AMIs private to publish it."
		echo "- $ROW $RAW_ARCH: private, quota full in$SHORT" >> "$SUMMARY"
		continue
	fi
	for X in $NEED; do
		R=${X%%:*}; AMI=${X#*:}
		run aws ec2 modify-image-attribute --region "$R" --image-id "$AMI" --launch-permission "Add=[{Group=all}]"
		take "$R"
	done
	OUT="$REPO/build/dist/$ROW/raw/$NAME.img.aws.txt"
	if [ -n "$DRY_RUN" ]; then
		say "+ write $OUT"
	else
		mkdir -p "$(dirname "$OUT")"
		{
			say "# $NAME: public AMIs of $NAME.img (sha256 ${SHA:-unknown}), owner account $OWNER"
			printf '%s' "$LIST"
		} > "$OUT"
	fi
	say "$NAME: public in $PUBLISH_REGIONS"
	echo "- $ROW $RAW_ARCH: public" >> "$SUMMARY"
done
