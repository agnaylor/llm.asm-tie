#!/bin/bash
# linux-userdata.sh -- user data of the instance the Linux baseline AMI is
# baked from (arm64 Amazon Linux 2023). @RUN@, @BUCKET@, @PREFIX@,
# @MODEL_KEY@ are filled in by 8-linux-baseline.sh. Needs S3 read/write on
# the bucket (instance profile).
#
# Installs the same engine and model behind the repo's Go server as a systemd
# service that starts at boot, so an AMI made from this instance needs no
# installation when it boots. A second, tiny service publishes /proc/meminfo
# and the thread count on port 8081 for the memory comparison.
set -uxo pipefail
S3="s3://@BUCKET@/@PREFIX@/@RUN@"
W=/var/tmp/bm
mkdir -p $W && cd $W
exec > >(tee $W/linux.log) 2>&1
finish() {
	aws s3 cp $W/linux.log "$S3/linux.log" || true
	echo "$1" | aws s3 cp - "$S3/linux-status" || true
}
trap 'finish failed' ERR
set -e

dnf install -y binutils make golang tar gzip python3
aws s3 cp "$S3/src.tgz" src.tgz
mkdir -p src && tar -xzf src.tgz -C src && cd src
make inference-a64-fast
make build/server/server
install -d /opt/llm-asm /run/llm-asm
install -m 755 build/a64/fast/asm-llm build/server/server /opt/llm-asm/
aws s3 cp "s3://@BUCKET@/@MODEL_KEY@" /opt/llm-asm/model.asmbin

cat > /opt/llm-asm/start.sh <<'SH'
#!/bin/sh
# the engine's own rule for -t: every usable CPU, at most 32
T=$(nproc); [ "$T" -lt 1 ] && T=1; [ "$T" -gt 32 ] && T=32
mkdir -p /run/llm-asm && echo "$T" > /run/llm-asm/threads
exec /opt/llm-asm/server --listen :8080 --engine /opt/llm-asm/asm-llm --model /opt/llm-asm/model.asmbin \
     --model-name @MODEL_NAME@ --threads "$T"
SH
cat > /opt/llm-asm/meminfo.sh <<'SH'
#!/bin/sh
# snapshot for the workstation: whole-system memory and the two processes
mkdir -p /run/llm-asm && cd /run/llm-asm
( while :; do
	{ cat /proc/meminfo; echo "---"; ps -eo rss=,comm= | grep -E ' (asm-llm|server)$'; } > meminfo.tmp
	mv meminfo.tmp meminfo
	sleep 5
  done ) &
exec python3 -m http.server 8081 --directory /run/llm-asm
SH
chmod 755 /opt/llm-asm/start.sh /opt/llm-asm/meminfo.sh

cat > /etc/systemd/system/llm-asm.service <<'UNIT'
[Unit]
Description=llm.asm server
After=network-online.target
Wants=network-online.target
[Service]
ExecStart=/opt/llm-asm/start.sh
Restart=on-failure
[Install]
WantedBy=multi-user.target
UNIT
cat > /etc/systemd/system/llm-asm-meminfo.service <<'UNIT'
[Unit]
Description=llm.asm memory snapshot
After=llm-asm.service
[Service]
ExecStart=/opt/llm-asm/meminfo.sh
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now llm-asm.service llm-asm-meminfo.service
for i in $(seq 1 120); do
	curl -fsS -m 2 http://127.0.0.1:8080/readyz && break
	sleep 1
done
curl -fsS -m 5 http://127.0.0.1:8080/readyz
# user data must not run again on instances made from the AMI
cloud-init clean --logs || true
trap - ERR
finish linux-ready
