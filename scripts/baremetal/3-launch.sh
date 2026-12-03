#!/bin/sh
# 3-launch.sh TYPE -- start one instance of TYPE (e.g. c7g.xlarge) from the
# AMI, in a security group that opens the HTTP port to this machine's public
# address only. No key pair: the image has no SSH. A power-off inside the
# instance terminates it.
# User data: USERDATA=file passes that file as it is; otherwise an image built
# with TOKEN_FROM=metadata gets TIE_TOKEN=<the run's token>. IMDS_V2_ONLY=1
# launches with IMDSv1 turned off (HttpTokens=required).
. "$(dirname "$0")/config.sh"
need ami 2-make-ami.sh
TYPE=${1:?usage: 3-launch.sh INSTANCE_TYPE}

set --
if [ -n "${USERDATA:-}" ]; then
	set -- --user-data "file://$USERDATA"
elif [ "$(get token-from)" = metadata ]; then
	printf 'TIE_TOKEN=%s\n' "$(get token)" > "$OUT/userdata.txt"
	set -- --user-data "file://$OUT/userdata.txt"
fi
[ -n "${IMDS_V2_ONLY:-}" ] && set -- "$@" --metadata-options HttpTokens=required,HttpEndpoint=enabled
SG=$(ensure_sg)
ID=$(aws ec2 run-instances --image-id "$(get ami)" --instance-type "$TYPE" --security-group-ids "$SG" \
     --instance-initiated-shutdown-behavior terminate --associate-public-ip-address "$@" \
     --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=llm-asm-baremetal-$RUN}]" \
     --query 'Instances[0].InstanceId' --output text)
put instance "$ID"
put instance-started "$(date -u +%s)"
aws ec2 wait instance-running --instance-ids "$ID"
IP=$(aws ec2 describe-instances --instance-ids "$ID" \
     --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
put ip "$IP"
echo "instance $ID ($TYPE) at $IP; HTTP port $HTTP_PORT open to this address only"
