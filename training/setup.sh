#!/usr/bin/env bash
# Fetch, patch and build everything needed to fine-tune TinyASR on a DGX Spark. Safe to run again.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export WORK=${WORK:-$HERE/work}
TINYASR=0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
mkdir -p "$WORK"

checkout() { # folder, repository, commit, patch
    [ -e "$WORK/$1/.done" ] && return
    git init -q "$WORK/$1"
    git -C "$WORK/$1" fetch -q --depth 1 "$2" "$3"
    git -C "$WORK/$1" checkout -q -f FETCH_HEAD
    [ -z "${4:-}" ] || git -C "$WORK/$1" apply "$HERE/patches/$4"
    touch "$WORK/$1/.done"
}
checkout nvtx https://github.com/NVIDIA/NVTX.git aeda87dd3a913acce29407b6555ddebff98a9e53
checkout icefall https://github.com/k2-fsa/icefall.git b7d623af542d6100cbe0e982bf69ca36dbc5fe83 icefall.patch
checkout k2 https://github.com/k2-fsa/k2.git 1e5678ee158044affeef522c8416e6bb5a2a3c12 k2-gb10.patch

if [ ! -e "$WORK/tinyasr/.done" ]; then
    uvx --from huggingface-hub hf download TelegramMessenger/TinyASR --revision "$TINYASR" --local-dir "$WORK/tinyasr" \
        --include "train/*" --include "checkpoints/float32/hi-mr-ur/*"
    git -C "$WORK/tinyasr" init -q
    git -C "$WORK/tinyasr" apply "$HERE/patches/tinyasr-train.patch"
    touch "$WORK/tinyasr/.done"
fi

"$HERE/container.sh" uv venv --quiet --allow-existing --system-site-packages
"$HERE/container.sh" uv sync --no-progress
mkdir -p "$WORK/cuda/nvvm/lib64"
NVVM=$HERE/.venv/lib/python3.12/site-packages/nvidia/cu13
ln -sfn "$NVVM/lib/libnvvm.so.4" "$WORK/cuda/nvvm/lib64/libnvvm.so.4" # numba only finds the versioned name
ln -sfn "$NVVM/nvvm/libdevice" "$WORK/cuda/nvvm/libdevice"

if [ ! -e "$WORK/k2-build/.done" ]; then
    "$HERE/container.sh" bash -c "cd '$WORK/k2' && python3 setup.py build --build-base '$WORK/k2-build'" > "$WORK/k2-build.log" 2>&1
    touch "$WORK/k2-build/.done"
fi
echo "Ready. Check it with: ./container.sh uv run python checks/loadtest.py"
