#!/bin/sh
# 1-upload-source.sh -- pack the checked-out tree and the boot configuration
# for the helper instance. Run on the workstation.
# TOKEN_FROM=metadata leaves token= out of LLM.CFG; 3-launch.sh then passes
# the token as user data (TIE_TOKEN=...).
. "$(dirname "$0")/config.sh"

RUN=$(date -u +%Y%m%d-%H%M%S)
put run "$RUN"
TOKEN=$(LC_ALL=C tr -dc 'a-z0-9' < /dev/urandom | head -c 24)
put token "$TOKEN"
put model-key "$MODEL_KEY"
put model-name "$MODEL_NAME"
put token-from "${TOKEN_FROM:-}"

# LLM.CFG of the image: server mode, every bring-up step on the console
cat > "$OUT/llm.cfg" <<CFG
mode=server
model=MODEL.BIN
port=$HTTP_PORT
name=$MODEL_NAME
trace=1
CFG
[ "${TOKEN_FROM:-}" = metadata ] || echo "token=$TOKEN" >> "$OUT/llm.cfg"

git -C "$REPO" archive --format=tar.gz HEAD > "$OUT/src.tgz"
aws s3 cp "$OUT/src.tgz" "$S3/$RUN/src.tgz"
aws s3 cp "$OUT/llm.cfg" "$S3/$RUN/llm.cfg"
echo "model s3://$BUCKET/$MODEL_KEY, reported as $MODEL_NAME"
echo "run $RUN: source at $S3/$RUN/ (commit $(git -C "$REPO" rev-parse --short HEAD))"
