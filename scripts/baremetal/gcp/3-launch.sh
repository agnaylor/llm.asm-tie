#!/bin/sh
# 3-launch.sh TYPE -- start one instance of TYPE (e.g. c4a-standard-4,
# n4a-standard-4, t2a-standard-4; with ARCH=x86_64 n2-standard-2, e2-standard-2)
# from the image. No SSH key, no service
# account: the image has neither SSH nor a use for credentials. Secure Boot
# stays off (the image is not signed).
# The instance has no external address; its HTTP port is reached through IAP
# TCP forwarding (5-http-test.sh opens the tunnel), and the firewall rule
# admits IAP's range only. EXTERNAL_IP=1 gives it an external address
# instead and opens the port to this machine's public address only.
# User data: USERDATA=file passes that file as the user-data attribute;
# otherwise an image built with TOKEN_FROM=metadata gets TIE_TOKEN=<the run's
# token> there.
. "$(dirname "$0")/config.sh"
need image 1-prebuilt.sh
TYPE=${1:?usage: 3-launch.sh MACHINE_TYPE}
INST="$NAME-$TYPE"

OLD=$(get instance)
if [ -n "$OLD" ] && [ "$OLD" != "$INST" ]; then
	echo "instance $OLD of this run still exists: ./6-cleanup.sh --keep-image first" >&2; exit 1
fi
if [ -n "$EXTERNAL_IP" ]; then
	NIC="network=$NETWORK,nic-type=$NIC_TYPE"
else
	NIC="network=$NETWORK,nic-type=$NIC_TYPE,no-address"
fi
if ! exists firewall "$NAME"; then
	if [ -n "$EXTERNAL_IP" ]; then FROM="${MYIP:-$(curl -fsS https://checkip.amazonaws.com)}/32"; else FROM=$IAP_RANGE; fi
	put firewall "$NAME"
	gcloud compute firewall-rules create "$NAME" --network "$NETWORK" --direction INGRESS \
		--allow "tcp:$HTTP_PORT" --source-ranges "$FROM" --target-tags "$NAME" \
		--description "llm.asm bare-metal test: HTTP from $FROM"
fi
put firewall "$NAME"
set --
if [ -n "${USERDATA:-}" ]; then
	set -- --metadata-from-file "user-data=$USERDATA"
elif [ "$(get token-from)" = metadata ]; then
	printf 'TIE_TOKEN=%s\n' "$(get token)" > "$OUT/userdata.txt"
	set -- --metadata-from-file "user-data=$OUT/userdata.txt"
fi
if ! exists instance "$INST"; then
	put instance "$INST"
	put instance-started "$(date -u +%s)"
	# shellcheck disable=SC2046
	gcloud compute instances create "$INST" --zone "$ZONE" --machine-type "$TYPE" --image "$(get image)" \
		--boot-disk-size 10GB --boot-disk-type "$(disk_type "$TYPE")" \
		--network-interface "$NIC" --tags "$NAME" \
		--no-service-account --no-scopes --no-shielded-secure-boot \
		--labels "$LABELS" $(limit_flags) "$@"
fi
put instance "$INST"
IP=$(gcloud compute instances describe "$INST" --zone "$ZONE" \
     --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
put ip "$IP"
if [ -n "$IP" ]; then echo "instance $INST at $IP; HTTP port $HTTP_PORT open to this address only"
else echo "instance $INST, no external address; HTTP port $HTTP_PORT through IAP (5-http-test.sh)"; fi
