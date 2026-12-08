#!/bin/sh
# 0-check.sh [TYPE] -- look, change nothing: is gcloud signed in, are the two
# APIs on, does the network exist, do the zone and the quota allow the
# machine types. Prints the command for whatever is missing.
. "$(dirname "$0")/config.sh"
if [ "$ARCH" = x86_64 ]; then TYPE=${1:-n2-standard-2}; else TYPE=${1:-c4a-standard-4}; fi
bad=0
say() { echo "MISSING: $1"; echo "   $2"; bad=1; }

command -v gcloud >/dev/null || { echo "gcloud is not installed" >&2; exit 1; }
ACCT=$(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null | head -1)
[ -n "$ACCT" ] || say "no signed-in account in $CLOUDSDK_CONFIG" "CLOUDSDK_CONFIG=$CLOUDSDK_CONFIG gcloud auth login"
gcloud projects describe "$PROJECT" --format='value(projectId)' >/dev/null 2>&1 \
	|| say "project $PROJECT cannot be read by this account" "gcloud projects list"
for api in compute.googleapis.com storage.googleapis.com; do
	gcloud services list --enabled --filter="config.name=$api" --format='value(config.name)' 2>/dev/null | grep -q . \
		|| say "API $api is not enabled" "gcloud services enable $api --project $PROJECT"
done
gcloud compute networks describe "$NETWORK" --format='value(name)' >/dev/null 2>&1 \
	|| say "network $NETWORK does not exist" "gcloud compute networks create $NETWORK --subnet-mode=auto --project $PROJECT   (or NETWORK=<name>)"
gcloud compute machine-types describe "$TYPE" --zone "$ZONE" --format='value(name,guestCpus,memoryMb)' 2>/dev/null \
	|| say "machine type $TYPE is not offered in $ZONE" "gcloud compute machine-types list --filter='name=$TYPE' --format='value(zone)'   (then ZONE=<zone>)"
gcloud services list --enabled --filter="config.name=iap.googleapis.com" --format='value(config.name)' 2>/dev/null | grep -q . \
	|| echo "note: API iap.googleapis.com is not enabled; if the IAP tunnel of 5-http-test.sh is refused: gcloud services enable iap.googleapis.com --project $PROJECT"
echo "quota in $REGION:"
gcloud compute regions describe "$REGION" --format=json 2>/dev/null | python3 -c '
import json, sys
want = ("CPUS", "C4A_CPUS", "N4A_CPUS", "T2A_CPUS", "N2_CPUS", "E2_CPUS", "INSTANCES", "IN_USE_ADDRESSES")
for q in json.load(sys.stdin).get("quotas", []):
    if q["metric"] in want:
        print("   %-18s limit %-8s in use %s" % (q["metric"], q["limit"], q["usage"]))' || true
if exists bucket "$BUCKET"; then echo "bucket gs://$BUCKET exists"; else echo "bucket gs://$BUCKET will be created"; fi
[ "$bad" = 0 ] && echo "ready: project $PROJECT, zone $ZONE, test type $TYPE"
exit $bad
