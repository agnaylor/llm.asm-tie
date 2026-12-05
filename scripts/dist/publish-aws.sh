#!/bin/sh
# publish-aws.sh [--dry-run] ROW -- the released raw image of a row as a
# UEFI AMI (arm64, or x86_64 with RAW_ARCH=amd64), copied to each region of
# PUBLISH_REGIONS and made public.
# Refuses to run without PUBLISH=yes; first it prints what it would create.
#
#   AWS_PROFILE (unset: the environment's credentials, as in CI), AWS_REGION (home region, default us-west-2)
#   BUCKET            an S3 bucket in the home region for the upload (required)
#   PUBLISH_REGIONS   regions that get a copy (default: the home region only)
#   VISIBILITY        public (default) or private (your own account only)
#   RAW_ARCH          arm64 (default) or amd64: which of the row's raw images
#   IMG               the image file (default: what raw-image.sh built)
#   SNAPSHOT_ID       an existing snapshot of the image: skips upload and import
#   AMI_ID            an existing AMI of the image in the home region (made by
#                     this script, e.g. with VISIBILITY=private and tried):
#                     skips upload, import and registration; copies it and
#                     makes it public
#   UNBLOCK_PUBLIC_AMIS=yes   turn the account's "block public access for
#                     AMIs" off in every region where it is on (see below)
#   IMDS_SUPPORT      v2.0 (default): instances of the AMI get IMDSv2 only
#                     (the image asks for its token with an IMDSv2 session);
#                     none: leave it to the launch
#   DEFER_PUBLIC=yes  with VISIBILITY=public: every check for a public AMI
#                     except the quota, then the AMI and its copies, but no
#                     launch permission and no IMG.aws.txt yet. public-amis.sh
#                     makes the release's AMIs public afterwards, as many as
#                     fit the quota (the release workflow's `public` job).
#   DEPRECATE_AFTER_DAYS  days until each AMI's deprecation time (default
#                     365; 0: leave AWS's own). A deprecated AMI still
#                     launches by id; it only drops out of default listings.
#
# How the image gets in: the file is uploaded to S3 and imported as an EBS
# snapshot (aws ec2 import-snapshot, format RAW; the account needs the
# "vmimport" service role, docs/DISTRIBUTION.md). The released file is used
# byte for byte; the test rig (scripts/baremetal/2-make-ami.sh) instead
# builds on a helper instance and bakes a random token, so it is not what
# gets published. The AMI is registered with the rig's parameters: arm64
# or x86_64, UEFI, ENA, gp3 root. Its description carries the sha256 of the raw image,
# which anyone can read with describe-images and compare with the release's
# .sha256. The AMI ids are written to IMG.aws.txt for the release.
#
# Public AMIs: an AMI with an encrypted snapshot cannot be public, and with
# EBS encryption by default on in a region, import and copy make encrypted
# snapshots; the script checks that setting in every region first and stops.
# "Block public access for AMIs" is on by default for new accounts, per
# region. Without UNBLOCK_PUBLIC_AMIS=yes the script stops where it is on.
# With it, it runs `aws ec2 disable-image-block-public-access` in those
# regions and waits until they say "unblocked" (AWS: up to 10 minutes). That
# lets this account make any of its AMIs in those regions public; turning it
# on again afterwards (enable-image-block-public-access
# --image-block-public-access-state block-new-sharing) does not make the
# AMIs that are public private again.
#
# Public AMI quota: an account may have only so many public AMIs per region
# (Service Quotas, ec2 L-0E3CBAB9; 5 by default, deprecated ones included).
# Before anything is created the script reads that quota and counts the
# account's public AMIs in every region, and stops if one more would not fit.
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: publish-aws.sh [--dry-run] ROW"
row "$1"
has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version
: "${AWS_REGION:=us-west-2}"
: "${PUBLISH_REGIONS:=$AWS_REGION}"
: "${PREFIX:=dist}"
: "${SNAPSHOT_ID:=}"
: "${AMI_ID:=}"
: "${UNBLOCK_PUBLIC_AMIS:=}"
: "${DEFER_PUBLIC:=}"
case $DEFER_PUBLIC in ''|yes) ;; *) die "DEFER_PUBLIC is yes or unset" ;; esac
[ -z "$DEFER_PUBLIC" ] || [ "$VISIBILITY" = public ] || die "DEFER_PUBLIC=yes goes with VISIBILITY=public"
: "${IMDS_SUPPORT:=v2.0}"
case $IMDS_SUPPORT in v2.0|none) ;; *) die "IMDS_SUPPORT is v2.0 or none" ;; esac
: "${DEPRECATE_AFTER_DAYS:=365}"
case $DEPRECATE_AFTER_DAYS in ''|*[!0-9]*) die "DEPRECATE_AFTER_DAYS is a number of days (0: off)" ;; esac
[ "$DEPRECATE_AFTER_DAYS" -le 3650 ] || die "DEPRECATE_AFTER_DAYS is at most 3650 (AWS: 10 years)"
DEPRECATE_AT=""
if [ "$DEPRECATE_AFTER_DAYS" -gt 0 ]; then
	DEPRECATE_AT=$(date -u -d "+$DEPRECATE_AFTER_DAYS days" +%Y-%m-%dT%H:%M:00Z 2>/dev/null) ||
	DEPRECATE_AT=$(date -u -v+"$DEPRECATE_AFTER_DAYS"d +%Y-%m-%dT%H:%M:00Z 2>/dev/null) ||
	die "cannot work out the date $DEPRECATE_AFTER_DAYS days from now"
fi
[ -z "${AWS_PROFILE:-}" ] || export AWS_PROFILE
export AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"
[ -n "$SNAPSHOT_ID$AMI_ID" ] || need_var BUCKET "the S3 bucket the image is uploaded to"
raw_image
need_tool aws "the AWS CLI"
AMI_NAME="$PROJECT-$ROW-v$VERSION-$RAW_ARCH"
KEY="$PREFIX/$RAWNAME"
STATE="$WORK/publish"
if [ -f "$IMG.sha256" ]; then ISHA=$(cut -d ' ' -f 1 < "$IMG.sha256"); else ISHA="<sha256 of $RAWNAME>"; fi
DESC="$PROJECT $VERSION, $R_MODEL $R_QUANT, no operating system, raw image sha256 $ISHA"
case " $PUBLISH_REGIONS " in *" $AWS_REGION "*) ;; *) PUBLISH_REGIONS="$AWS_REGION $PUBLISH_REGIONS" ;; esac
# shellcheck disable=SC2086
NREG=$(printf '%s\n' $PUBLISH_REGIONS | wc -l | tr -d ' ')

say "publish-aws: $AMI_NAME ($VISIBILITY), profile ${AWS_PROFILE:-from the environment}"
say "  description: $DESC"
say ""
say "Would create:"
if [ -z "$SNAPSHOT_ID$AMI_ID" ]; then
	say "  - S3 object s3://$BUCKET/$KEY ($GIB GiB), deleted again at the end   [one-time: S3 storage and requests]"
	say "  - 1 EBS snapshot in $AWS_REGION by import-snapshot                    [recurring: EBS snapshot storage, per GB-month]"
fi
if [ -n "$AMI_ID" ]; then
	say "  - nothing in $AWS_REGION: AMI $AMI_ID is used"
else
	say "  - 1 AMI '$AMI_NAME' in $AWS_REGION ($AWS_ARCH, UEFI, ENA, IMDS $IMDS_SUPPORT)"
fi
say "  - a copy of it in each other region of: $PUBLISH_REGIONS"
say "    with one more EBS snapshot per further region ($NREG region(s), up to $GIB GiB each)"
say "                                                                     [recurring: EBS snapshot storage per region; an AMI itself is free]"
say "  - copy-image between regions                                        [one-time: inter-region data transfer]"
if [ "$VISIBILITY" = public ]; then
	say "  - launch permission 'all' on each AMI: any AWS account can launch it; their instances are billed to them."
	say "    The AMI shows this account's id as its owner."
	if [ -n "$DEFER_PUBLIC" ]; then
		say "    Not now: DEFER_PUBLIC=yes leaves the AMIs private; public-amis.sh makes them public as the quota allows."
	else
		say "  - checked first in each region: the account's public AMIs plus this one fit its quota"
	fi
	if [ "$UNBLOCK_PUBLIC_AMIS" = yes ]; then
		say "  - account setting: block public access for AMIs turned OFF in each of those regions where it is on"
		say "    (aws ec2 disable-image-block-public-access; it stays off until turned on again)"
	fi
fi
if [ -n "$DEPRECATE_AT" ]; then
	say "  - deprecation time $DEPRECATE_AT on each AMI (DEPRECATE_AFTER_DAYS=$DEPRECATE_AFTER_DAYS): it still launches by id"
fi
say "To remove: aws ec2 deregister-image and aws ec2 delete-snapshot in each region (ids are kept in $STATE/aws.tsv)."
say ""
publish_gate

# wait_ami REGION AMI: until the AMI is available (copies can take longer
# than the CLI waiter's 10 minutes)
wait_ami() {
	if [ -n "$DRY_RUN" ]; then say "+ poll: aws ec2 describe-images --region $1 --image-ids $2   # until State is available"; return 0; fi
	_i=0
	while :; do
		_st=$(aws ec2 describe-images --region "$1" --image-ids "$2" --query 'Images[0].State' --output text) || _st=unknown
		case $_st in
		available) return 0 ;;
		failed|error|invalid|deregistered|disabled) die "$1: AMI $2 is $_st" ;;
		esac
		_i=$((_i + 1)); [ "$_i" -le 240 ] || die "$1: AMI $2 not available after 60 minutes (state $_st)"
		sleep 15
	done
}

# 0. read-only checks in every region, then the account setting if allowed
if [ "$VISIBILITY" = public ]; then
	BLOCKED=""
	for R in $PUBLISH_REGIONS; do
		cap EBD aws ec2 get-ebs-encryption-by-default --region "$R" --query EbsEncryptionByDefault --output text
		case $EBD in
		True|true) die "region $R: EBS encryption by default is on, so the snapshot there would be encrypted and the AMI could not be public. Nothing was created." ;;
		esac
		cap BPA aws ec2 get-image-block-public-access-state --region "$R" --query ImageBlockPublicAccessState --output text
		if [ "$BPA" = block-new-sharing ]; then BLOCKED="$BLOCKED $R"; fi
	done
	# the public AMI quota: one more AMI per region must fit (public-amis.sh
	# counts it itself when the AMIs are made public later)
	if [ -n "$DEFER_PUBLIC" ]; then
		say "# public AMI quota: not checked here (DEFER_PUBLIC=yes)"
	elif [ -n "$DRY_RUN" ]; then
		say "# in each region: stop if the account's public AMIs plus this one exceed its quota"
		say "+ QUOTA=\$(aws service-quotas get-service-quota --region <R> --service-code ec2 --quota-code L-0E3CBAB9 --query Quota.Value --output text)   # 5 if unreadable"
		say "+ PUBLIC=\$(aws ec2 describe-images --region <R> --owners self --include-deprecated --filters Name=is-public,Values=true --query 'length(Images)' --output text)"
	else
		FULL=""
		for R in $PUBLISH_REGIONS; do
			QUOTA=$(aws service-quotas get-service-quota --region "$R" --service-code ec2 --quota-code L-0E3CBAB9 \
			        --query Quota.Value --output text 2>/dev/null) || QUOTA=""
			QUOTA=${QUOTA%%.*}
			case $QUOTA in ''|*[!0-9]*) QUOTA=5; QNOTE=" (quota not readable, AWS's default assumed)" ;; *) QNOTE="" ;; esac
			cap PUBLIC aws ec2 describe-images --region "$R" --owners self --include-deprecated \
				--filters Name=is-public,Values=true --query 'length(Images)' --output text
			case $PUBLIC in ''|*[!0-9]*) die "region $R: could not count the account's public AMIs ($PUBLIC). Nothing was created." ;; esac
			say "$R: $PUBLIC public AMIs of a quota of $QUOTA$QNOTE"
			[ $((PUBLIC + 1)) -le "$QUOTA" ] || FULL="$FULL $R ($PUBLIC of $QUOTA)"
		done
		[ -z "$FULL" ] || die "the public AMI quota is full in:$FULL. Nothing was created. Raise it (Service Quotas, ec2 L-0E3CBAB9 'Public AMIs', per region), or make older public AMIs private (aws ec2 modify-image-attribute --launch-permission 'Remove=[{Group=all}]'), then run again"
	fi
	if [ -n "$DRY_RUN" ]; then
		if [ "$UNBLOCK_PUBLIC_AMIS" = yes ]; then
			say "# in each region that says block-new-sharing:"
			say "+ aws ec2 disable-image-block-public-access --region <R>"
			say "+ poll: aws ec2 get-image-block-public-access-state --region <R>   # until unblocked (AWS: up to 10 minutes)"
		else
			say "# stop here if any region says block-new-sharing (UNBLOCK_PUBLIC_AMIS=yes lifts it)"
		fi
	elif [ -n "$BLOCKED" ] && [ "$UNBLOCK_PUBLIC_AMIS" != yes ]; then
		die "block public access for AMIs is on in:$BLOCKED. Nothing was created. To lift it (the owner's decision): UNBLOCK_PUBLIC_AMIS=yes, or aws ec2 disable-image-block-public-access --region R"
	else
		for R in $BLOCKED; do
			aws ec2 disable-image-block-public-access --region "$R" >/dev/null
			_i=0
			until [ "$(aws ec2 get-image-block-public-access-state --region "$R" --query ImageBlockPublicAccessState --output text)" = unblocked ]; do
				_i=$((_i + 1)); [ "$_i" -le 60 ] || die "region $R: still not unblocked after 15 minutes"
				sleep 15
			done
			say "$R: block public access for AMIs is now off"
		done
	fi
fi

# 1. upload and import as a snapshot
if [ -z "$SNAPSHOT_ID$AMI_ID" ]; then
	if [ -z "$DRY_RUN" ] && ! aws iam get-role --role-name vmimport >/dev/null 2>&1; then
		say "# note: no IAM role 'vmimport' could be read; import-snapshot needs it (docs/DISTRIBUTION.md)"
	fi
	run aws s3 cp "$IMG" "s3://$BUCKET/$KEY"
	cap TASK aws ec2 import-snapshot --description "$AMI_NAME" \
		--disk-container "Description=$AMI_NAME,Format=RAW,UserBucket={S3Bucket=$BUCKET,S3Key=$KEY}" \
		--query ImportTaskId --output text
	if [ -n "$DRY_RUN" ]; then
		say "+ poll: aws ec2 describe-import-snapshot-tasks --import-task-ids <TASK>   # until completed"
		SNAPSHOT_ID="<SNAPSHOT_ID>"
	else
		i=0
		while :; do
			ST=$(aws ec2 describe-import-snapshot-tasks --import-task-ids "$TASK" \
			     --query 'ImportSnapshotTasks[0].SnapshotTaskDetail.[Status,SnapshotId]' --output text)
			case $ST in
			completed*) SNAPSHOT_ID=$(printf '%s\n' "$ST" | awk '{print $2}'); break ;;
			deleted*|deleting*) die "import task $TASK failed: $ST" ;;
			esac
			i=$((i + 1)); [ "$i" -le 240 ] || die "import task $TASK did not finish in 60 minutes"
			sleep 15
		done
	fi
	run aws s3 rm "s3://$BUCKET/$KEY"
fi

# 2. the AMI in the home region (parameters of scripts/baremetal/2-make-ami.sh)
if [ -n "$AMI_ID" ]; then
	AMI=$AMI_ID
else
	if [ "$VISIBILITY" = public ]; then
		cap ENC aws ec2 describe-snapshots --snapshot-ids "$SNAPSHOT_ID" --query 'Snapshots[0].Encrypted' --output text
		case $ENC in True|true) die "snapshot $SNAPSHOT_ID is encrypted: its AMI cannot be public" ;; esac
	fi
	set --
	[ "$IMDS_SUPPORT" = none ] || set -- --imds-support "$IMDS_SUPPORT"
	cap AMI aws ec2 register-image --name "$AMI_NAME" --description "$DESC" \
		--architecture "$AWS_ARCH" --boot-mode uefi --ena-support --virtualization-type hvm --root-device-name /dev/xvda \
		--block-device-mappings "DeviceName=/dev/xvda,Ebs={SnapshotId=$SNAPSHOT_ID,VolumeType=gp3,DeleteOnTermination=true}" \
		"$@" --query ImageId --output text
	[ -n "$DRY_RUN" ] || { mkdir -p "$STATE"; printf '%s\t%s\t%s\n' "$AWS_REGION" "$AMI" "$SNAPSHOT_ID" >> "$STATE/aws.tsv"; }
fi
wait_ami "$AWS_REGION" "$AMI"

# 3. a copy per region, 4. public
LIST=""
[ -n "$DRY_RUN" ] || mkdir -p "$STATE"
for R in $PUBLISH_REGIONS; do
	if [ "$R" = "$AWS_REGION" ]; then
		RAMI=$AMI
	else
		cap RAMI aws ec2 copy-image --region "$R" --source-region "$AWS_REGION" --source-image-id "$AMI" \
			--name "$AMI_NAME" --description "$DESC" \
			--query ImageId --output text
		[ -n "$DRY_RUN" ] || printf '%s\t%s\t%s\n' "$R" "$RAMI" "(snapshot of the copy)" >> "$STATE/aws.tsv"
		wait_ami "$R" "$RAMI"
	fi
	if [ -n "$DEPRECATE_AT" ]; then
		run aws ec2 enable-image-deprecation --region "$R" --image-id "$RAMI" --deprecate-at "$DEPRECATE_AT"
	fi
	if [ "$VISIBILITY" = public ] && [ -z "$DEFER_PUBLIC" ]; then
		run aws ec2 modify-image-attribute --region "$R" --image-id "$RAMI" --launch-permission "Add=[{Group=all}]"
	fi
	say "$R: $RAMI ($VISIBILITY${DEFER_PUBLIC:+, made public later})"
	LIST="$LIST$R $RAMI
"
done

# 5. the list for the release (public AMIs only; public-amis.sh writes it
# for deferred ones)
if [ "$VISIBILITY" = public ] && [ -z "$DEFER_PUBLIC" ]; then
	cap OWNER_ID aws ec2 describe-images --region "$AWS_REGION" --image-ids "$AMI" --query 'Images[0].OwnerId' --output text
	if [ -n "$DRY_RUN" ]; then
		say "+ write $IMG.aws.txt: one line per region with its AMI id, the owner account and the image's sha256"
	else
		{
			say "# $AMI_NAME: public AMIs of $RAWNAME (sha256 $ISHA), owner account $OWNER_ID"
			printf '%s' "$LIST"
		} > "$IMG.aws.txt"
		say "$IMG.aws.txt written (gh release upload v$VERSION $IMG.aws.txt)"
	fi
fi
