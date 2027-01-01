#!/usr/bin/env bash
# Run a command inside NVIDIA's vLLM image, which has PyTorch, CUDA, cmake and ffmpeg built for the DGX Spark.
#     ./container.sh uv run python checks/loadtest.py
# In a copy on another computer, SAME_AS=PATH gives this folder the path that it has on the first one, because the cuts,
# the .venv and k2 hold that path. A computer without uv runs .venv/bin/python instead of "uv run python".
# MASTER_ADDR, set by trial_both.sh, opens the fast network between two computers.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/work}
mkdir -p "$WORK/cache"
IN=${SAME_AS:-$HERE} UV=$(command -v uv || true)
W=${WORK/#"$HERE"/$IN}
exec docker run --rm --gpus all --ipc host --network host --entrypoint "" --user "$(id -u):$(id -g)" \
  ${NAME:+--name "$NAME"} -v "$HERE:$IN" -v "$WORK:$W" ${UV:+-v "$UV:/usr/local/bin/uv:ro"} -w "$IN" \
  -e HOME="$W/cache" -e WORK="$W" -e UV_PYTHON=/usr/bin/python3 -e UV_PYTHON_DOWNLOADS=never -e UV_LINK_MODE=copy \
  -e PYTHONPATH="$W/k2-build/lib.linux-aarch64-cpython-312" -e CUDA_HOME="$W/cuda" \
  -e CPLUS_INCLUDE_PATH="$W/nvtx/c/include" -e K2_MAKE_ARGS=-j12 \
  ${PREPARED:+-e PREPARED="$PREPARED"} ${WORKERS:+-e WORKERS="$WORKERS"} \
  ${MASTER_ADDR:+--device /dev/infiniband --ulimit memlock=-1 -e MASTER_ADDR -e MASTER_PORT -e RANK -e WORLD_SIZE} \
  ${MASTER_ADDR:+-e NCCL_SOCKET_IFNAME} \
  -e K2_CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release -DK2_ENABLE_TESTS=OFF -DK2_ENABLE_BENCHMARK=OFF -UTORCH_LIBRARY" \
  "${IMAGE:-nvcr.io/nvidia/vllm:26.10-py3}" "$@"
