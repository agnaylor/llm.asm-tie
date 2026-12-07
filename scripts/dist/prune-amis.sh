#!/bin/sh
# prune-amis.sh [--dry-run] REGION... -- keep the AMIs of the newest KEEP
# release versions of each model row and architecture, in each region given,
# and the newest public AMI of each there, so a region never loses its last
# public AMI of a row to a newer one that the quota left private;
# deregister the others and delete their snapshots.
#
#   KEEP=2           release versions kept per row and architecture
#   VERSION          the release being published: its AMIs are never touched,
#                    whatever their rank (default: the tag v* on HEAD)
#   PUBLISH=yes      needed to change anything (publish_gate)
#
# Only AMIs owned by the account the credentials are for (sts
# get-caller-identity, describe-images --owners self) whose name is
# PROJECT-ROW-vX.Y.Z-ARCH are considered; any other name, including a version
# with a suffix, is left alone. Versions are ordered by number (0.6.0 >
# 0.5.10 > 0.5.9). An AMI that is not "available" is left alone. A snapshot
# is deleted only if the account owns it and no other AMI uses it. Every
# action and every AMI left in place is logged; the plan is printed before
# anything changes.
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || die "usage: prune-amis.sh [--dry-run] REGION..."
: "${PROJECT:=tie}"
check_name PROJECT "$PROJECT"
dist_version
: "${KEEP:=2}"
case $KEEP in ''|*[!0-9]*|0) die "KEEP is a number of release versions, 1 or more" ;; esac
for R in "$@"; do
	case $R in [a-z][a-z]-*-[0-9]|[a-z][a-z]-gov-*-[0-9]) ;; *) die "'$R' is not an AWS region name" ;; esac
done
need_tool aws "the AWS CLI"
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
TAB=$(printf '\t')

ACCOUNT=$(aws sts get-caller-identity --query Account --output text) || die "sts get-caller-identity failed"
case $ACCOUNT in ''|*[!0-9]*) die "could not read the account id ($ACCOUNT)" ;; esac
say "account $ACCOUNT; keeping the newest $KEEP versions of each $PROJECT row and architecture, and v$VERSION"

PLAN=$(mktemp "${TMPDIR:-/tmp}/prune-amis.XXXXXX")
trap 'rm -f "$PLAN"' EXIT

# plan: one line per action, REGION<TAB>deregister<TAB>AMI<TAB>NAME or
# REGION<TAB>delete-snapshot<TAB>SNAP<TAB>NAME
for R in "$@"; do
	LIST=$(aws ec2 describe-images --region "$R" --owners self --include-deprecated \
	       --filters "Name=name,Values=$PROJECT-*-v*" \
	       --query 'Images[].[Name,ImageId,State,OwnerId,Public,join(`,`,BlockDeviceMappings[].Ebs.SnapshotId)]' \
	       --output text) || die "$R: describe-images failed"
	if [ -z "$LIST" ]; then say "$R: no $PROJECT AMIs"; continue; fi
	# NAME ID STATE OWNER PUBLIC SNAPS -> ROW ARCH MAJ MIN PAT NAME ID STATE OWNER PUBLIC SNAPS
	# (names that are not PROJECT-ROW-vX.Y.Z-ARCH go out as "skip NAME ID")
	PARSED=$(printf '%s\n' "$LIST" | awk -F '\t' -v OFS='\t' -v p="$PROJECT-" '
		{
			n = $1; ok = 0
			if (index(n, p) == 1) {
				a = n; sub(/.*-/, "", a)                 # after the last -
				rest = substr(n, 1, length(n) - length(a) - 1)
				v = rest; sub(/.*-/, "", v)              # vX.Y.Z
				row = substr(rest, length(p) + 1, length(rest) - length(p) - length(v) - 1)
				if (a ~ /^[a-z0-9_]+$/ && v ~ /^v[0-9]+\.[0-9]+\.[0-9]+$/ && row ~ /^[a-z0-9._-]+$/) ok = 1
			}
			if (!ok) { print "skip", n, $2; next }
			split(substr(v, 2), x, ".")
			print row, a, x[1] + 0, x[2] + 0, x[3] + 0, n, $2, $3, $4, $5, $6
		}')
	printf '%s\n' "$PARSED" | awk -F '\t' -v r="$R" '$1 == "skip" { print r ": left alone, name not PROJECT-ROW-vX.Y.Z-ARCH: " $2 " " $3 }'
	# rank the versions of each row and architecture, newest first, and mark
	# the newest public AMI of each (NP=1)
	RANKED=$(printf '%s\n' "$PARSED" | awk -F '\t' '$1 != "skip"' |
		sort -t "$TAB" -k1,1 -k2,2 -k3,3nr -k4,4nr -k5,5nr |
		awk -F '\t' -v OFS='\t' '{
			g = $1 SUBSEP $2; v = $3 "." $4 "." $5
			if (g != lg) { k = 0; lv = ""; seen = 0 }
			if (v != lv) k++
			lg = g; lv = v
			np = 0
			if (!seen && tolower($10) == "true") { np = 1; seen = 1 }
			print k, np, v, $0
		}')
	[ -n "$RANKED" ] || continue
	while IFS=$TAB read -r RANK NP V ROW ARCH _maj _min _pat NAME AMI STATE OWNER _pub SNAPS; do
		if [ "$V" = "$VERSION" ]; then say "$R: keep $NAME $AMI (the release being published)"; continue; fi
		if [ "$RANK" -le "$KEEP" ]; then say "$R: keep $NAME $AMI (version $RANK of $ROW $ARCH)"; continue; fi
		if [ "$NP" = 1 ]; then say "$R: keep $NAME $AMI (the newest public AMI of $ROW $ARCH here)"; continue; fi
		if [ "$OWNER" != "$ACCOUNT" ]; then say "$R: left alone, owner $OWNER is not $ACCOUNT: $NAME $AMI"; continue; fi
		if [ "$STATE" != available ]; then say "$R: left alone, state $STATE: $NAME $AMI"; continue; fi
		say "$R: remove $NAME $AMI (version $RANK of $ROW $ARCH)"
		printf '%s\t%s\t%s\t%s\n' "$R" deregister "$AMI" "$NAME" >> "$PLAN"
		for S in $(printf '%s' "$SNAPS" | tr ',' ' '); do
			MINE=$(aws ec2 describe-snapshots --region "$R" --owner-ids self --snapshot-ids "$S" \
			       --query 'Snapshots[0].SnapshotId' --output text 2>/dev/null) || MINE=""
			if [ "$MINE" != "$S" ]; then say "$R:   snapshot $S kept: not owned by $ACCOUNT"; continue; fi
			OTHERS=$(aws ec2 describe-images --region "$R" --owners self --include-deprecated \
			         --filters "Name=block-device-mapping.snapshot-id,Values=$S" \
			         --query "Images[?ImageId!='$AMI'].ImageId" --output text) || die "$R: describe-images for $S failed"
			if [ -n "$OTHERS" ] && [ "$OTHERS" != None ]; then say "$R:   snapshot $S kept: used by $OTHERS"; continue; fi
			say "$R:   and its snapshot $S"
			printf '%s\t%s\t%s\t%s\n' "$R" delete-snapshot "$S" "$NAME" >> "$PLAN"
		done
	done <<EOF
$RANKED
EOF
done

N=$(grep -c "${TAB}deregister${TAB}" "$PLAN" || true)
M=$(grep -c "${TAB}delete-snapshot${TAB}" "$PLAN" || true)
say "plan: deregister $N AMIs, delete $M snapshots"
{ echo "### pruned AMIs (keep $KEEP versions, and v$VERSION)"; } >> "$SUMMARY"
if [ "$N" -eq 0 ]; then echo "- nothing to remove" >> "$SUMMARY"; exit 0; fi
publish_gate

FAIL=0
while IFS=$TAB read -r R WHAT ID NAME; do
	case $WHAT in
	deregister)
		say "$R: deregister $ID ($NAME)"
		if run aws ec2 deregister-image --region "$R" --image-id "$ID"; then
			echo "- $R: deregistered $NAME $ID" >> "$SUMMARY"
		else
			say "::error::$R: deregister-image $ID ($NAME) failed"; FAIL=$((FAIL + 1))
			BAD="${BAD:-} $R/$NAME"
		fi ;;
	delete-snapshot)
		case " ${BAD:-} " in *" $R/$NAME "*) say "$R: snapshot $ID kept: its AMI is still registered"; continue ;; esac
		say "$R: delete snapshot $ID ($NAME)"
		# the AMI's deregistration can take a moment to free its snapshot
		OK=""
		for T in 0 5 15 30; do
			[ "$T" -eq 0 ] || [ -n "$DRY_RUN" ] || sleep "$T"
			if run aws ec2 delete-snapshot --region "$R" --snapshot-id "$ID"; then OK=1; break; fi
		done
		if [ -n "$OK" ]; then
			echo "- $R: deleted snapshot $ID of $NAME" >> "$SUMMARY"
		else
			say "::error::$R: delete-snapshot $ID ($NAME) failed"; FAIL=$((FAIL + 1))
		fi ;;
	esac
done < "$PLAN"
[ "$FAIL" -eq 0 ] || die "$FAIL actions failed"
say "done"
