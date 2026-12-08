#!/bin/sh
# 1-make-vhd.sh [DISK.img] -- the disk image as a fixed-size VHD in out/disk.vhd.
# Run on the workstation; talks to nothing.
#
# Without an argument the image is built from the checked-out tree:
#   ENGINE=echo ./1-make-vhd.sh                    no model: platform and network only
#   MODEL=/path/x.asmbin ./1-make-vhd.sh           the inference engine with that model
# BUILD=make uses the local toolchain (docs/BAREMETAL.md, "Build and boot under
# QEMU"), BUILD=docker a linux/arm64 container with that toolchain; the default
# is docker on macOS and make elsewhere. ARCH=x64 builds the x86-64 image
# (make baremetal-image-x86; with docker in a linux/amd64 container, since
# the x86 engine's objects are built on an x86-64 host only).
#
# With an argument that image is used as it is; give its bearer token as
# TOKEN= (the token= of its LLM.CFG) for 5-http-test.sh.
# TOKEN_FROM=metadata leaves token= out of LLM.CFG; 3-launch.sh then passes
# the token as user data (TIE_TOKEN=...).
. "$(dirname "$0")/config.sh"
IMG=${1:-}

RUN=$(date -u +%Y%m%d-%H%M%S)
put run "$RUN"
put token-from "${TOKEN_FROM:-}"

if [ -n "$IMG" ]; then
	[ -f "$IMG" ] || { echo "no such image: $IMG" >&2; exit 1; }
	put token "${TOKEN:-}"
else
	TOKEN=$(LC_ALL=C tr -dc 'a-z0-9' < /dev/urandom | head -c 24)
	put token "$TOKEN"
	# LLM.CFG of the image: server mode, every bring-up step on the console
	cat > "$OUT/llm.cfg" <<CFG
mode=server
model=MODEL.BIN
port=$HTTP_PORT
name=$MODEL_NAME
trace=1
CFG
	[ "${TOKEN_FROM:-}" = metadata ] || echo "token=$TOKEN" >> "$OUT/llm.cfg"
	CFG_REL=${OUT#"$REPO"/}/llm.cfg
	if [ "$ENGINE" = echo ]; then
		TAGDIR="echo"
	else
		[ -f "$MODEL" ] || { echo "MODEL=file.asmbin is needed (or ENGINE=echo)" >&2; exit 1; }
		TAGDIR=asmllm-fast
	fi
	if [ "$ARCH" = x64 ]; then
		[ "$ENGINE" = echo ] || TAGDIR=asmllm
		MK="baremetal-image-x86 BMX_ENGINE=$([ "$ENGINE" = echo ] && echo echo || echo asmllm) BMX_CFG=$CFG_REL"
		PKGS="make nasm binutils mtools dosfstools gdisk"
		PLATFORM=linux/amd64
	else
		MK="baremetal-image-a64 BM_ENGINE=$([ "$ENGINE" = echo ] && echo echo || echo asmllm) BM_CFG=$CFG_REL"
		[ "$ENGINE" = echo ] || MK="baremetal-image-a64 BM_CFG=$CFG_REL"
		PKGS="make binutils mtools dosfstools gdisk"
		PLATFORM=linux/arm64
	fi
	: "${BUILD:=$([ "$(uname -s)" = Darwin ] && echo docker || echo make)}"
	if [ "$BUILD" = docker ]; then
		set -- -v "$REPO:/src"
		MARG=""
		if [ "$ENGINE" != echo ]; then
			MDIR=$(cd "$(dirname "$MODEL")" && pwd)
			set -- "$@" -v "$MDIR:/model:ro"
			MARG="MODEL=/model/$(basename "$MODEL")"
		fi
		docker run --rm --platform "$PLATFORM" "$@" -w /src "$DOCKER_IMAGE" sh -c \
		  "apt-get -qq update && apt-get -qq install -y $PKGS >/dev/null && make $MK $MARG"
	elif [ "$ENGINE" = echo ]; then
		make -C "$REPO" $MK
	else
		make -C "$REPO" $MK MODEL="$MODEL"
	fi
	if [ "$ARCH" = x64 ]; then IMG="$REPO/build/x86/bm/$TAGDIR/disk.img"; else IMG="$REPO/build/a64/bm/$TAGDIR/disk.img"; fi
fi

python3 "$HERE/vhd.py" "$IMG" "$OUT/disk.vhd"
echo "run $RUN: $OUT/disk.vhd from $IMG (commit $(git -C "$REPO" rev-parse --short HEAD))"
