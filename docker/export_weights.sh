#!/bin/sh
# Weights stage of the Dockerfile: produce one .asmbin at $OUT from
#   - a pre-exported .asmbin in $WEIGHTS_IN (copied as is; a Kev head file
#     NAME.asmbin.kev beside it goes to $EXTRA_OUT/model.asmbin.kev), or
#   - one stock .gguf file in $WEIGHTS_IN (copied as is: both engines read
#     it; a Qwen3.5 file needs MODEL_ARCH=qwen35 for the x86-64 engine), or
#   - Hugging Face files of a Qwen3 model with tied embeddings (Qwen3-0.6B,
#     -1.7B, -4B) in $WEIGHTS_IN: config.json, tokenizer.json and either
#     model.safetensors or the shards model-0000N-of-0000M.safetensors (with or
#     without model.safetensors.index.json), exported with
#     scripts/export_weights.py, or
#   - with HF_DOWNLOAD=1 only: the same files of $HF_REPO fetched from
#     huggingface.co (the shards listed in model.safetensors.index.json when
#     the repository has one, model.safetensors otherwise). HF_ENDPOINT
#     (default https://huggingface.co) selects a mirror.
# No network access unless HF_DOWNLOAD=1.
set -eu

WEIGHTS_IN=${WEIGHTS_IN:-/weights}
OUT=${OUT:-/out/model.asmbin}
SCALE_DTYPE=${SCALE_DTYPE:-fp16}
HF_DOWNLOAD=${HF_DOWNLOAD:-0}
HF_REPO=${HF_REPO:-Qwen/Qwen3-0.6B}
HF_REVISION=${HF_REVISION:-main}
HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
EXTRA_OUT=${EXTRA_OUT:-$(dirname "$OUT")/extra}
EXPORT_PY=${EXPORT_PY:-/src/scripts/export_weights.py}

mkdir -p "$(dirname "$OUT")" "$EXTRA_OUT"

have_hf() {  # config + tokenizer + one file or shards
    [ -f "$1/config.json" ] && [ -f "$1/tokenizer.json" ] || return 1
    [ -f "$1/model.safetensors" ] && return 0
    [ -f "$1/model.safetensors.index.json" ] && return 0
    [ -n "$(find "$1" -maxdepth 1 -name 'model-*-of-*.safetensors' -type f 2>/dev/null | head -1)" ]
}

n_asmbin=$(find "$WEIGHTS_IN" -maxdepth 1 \( -name '*.asmbin' -o -name '*.gguf' \) -type f 2>/dev/null | wc -l)
have=1
have_hf "$WEIGHTS_IN" || have=0

if [ "$have" = 0 ] && [ "$n_asmbin" = 1 ]; then
    src=$(find "$WEIGHTS_IN" -maxdepth 1 \( -name '*.asmbin' -o -name '*.gguf' \) -type f)
    echo "weights: using $src as it is"
    cp "$src" "$OUT"
    if [ -f "$src.kev" ]; then
        echo "weights: Kev head $src.kev"
        cp "$src.kev" "$EXTRA_OUT/model.asmbin.kev"
    fi
    exit 0
fi

fetch() {  # fetch <file> <dest dir>; exit 3 if the file does not exist (404)
    python3 - "$HF_ENDPOINT/$HF_REPO/resolve/$HF_REVISION/$1" "$2/$1" <<'PY'
import shutil, sys, urllib.error, urllib.request
url, dst = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, headers={"User-Agent": "llm-asm-docker-build"})
try:
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
        n = f.tell()
except urllib.error.HTTPError as e:
    if e.code == 404:
        sys.exit(3)
    raise
print("  %s: %d bytes" % (dst.rsplit("/", 1)[-1], n))
PY
}

if [ "$have" = 0 ]; then
    if [ "$HF_DOWNLOAD" != 1 ]; then
        echo "weights: $WEIGHTS_IN has neither the Hugging Face files (config.json, tokenizer.json," >&2
        echo "  model.safetensors or model-*-of-*.safetensors) nor exactly one .asmbin or .gguf." >&2
        echo "  Pass the directory with --build-context hf-weights=DIR (make image-* WEIGHTS=DIR)," >&2
        echo "  or opt in to a download from huggingface.co with --build-arg HF_DOWNLOAD=1." >&2
        exit 1
    fi
    WEIGHTS_IN=$(mktemp -d)
    echo "weights: downloading $HF_REPO@$HF_REVISION from $HF_ENDPOINT"
    fetch config.json "$WEIGHTS_IN"
    fetch tokenizer.json "$WEIGHTS_IN"
    rc=0
    fetch model.safetensors.index.json "$WEIGHTS_IN" || rc=$?
    if [ "$rc" = 0 ]; then
        shards=$(python3 -c 'import json,sys; print(" ".join(sorted(set(json.load(open(sys.argv[1]))["weight_map"].values()))))' \
                 "$WEIGHTS_IN/model.safetensors.index.json")
        for s in $shards; do fetch "$s" "$WEIGHTS_IN"; done
    elif [ "$rc" = 3 ]; then
        fetch model.safetensors "$WEIGHTS_IN"
    else
        exit "$rc"
    fi
fi

echo "weights: exporting $WEIGHTS_IN -> $OUT (scale dtype $SCALE_DTYPE)"
python3 "$EXPORT_PY" --model-dir "$WEIGHTS_IN" --out "$OUT" --scale-dtype "$SCALE_DTYPE"
