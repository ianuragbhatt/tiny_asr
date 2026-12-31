#!/usr/bin/env bash
# Run a command inside NVIDIA's vLLM image, which has PyTorch, CUDA, cmake and ffmpeg built for the DGX Spark.
#     ./container.sh uv run python checks/loadtest.py
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/work}
mkdir -p "$WORK/cache"
exec docker run --rm --gpus all --ipc host --network host --entrypoint "" --user "$(id -u):$(id -g)" \
  ${NAME:+--name "$NAME"} -v "$HERE:$HERE" -v "$WORK:$WORK" -v "$(command -v uv):/usr/local/bin/uv:ro" -w "$HERE" \
  -e HOME="$WORK/cache" -e WORK="$WORK" -e UV_PYTHON=/usr/bin/python3 -e UV_PYTHON_DOWNLOADS=never -e UV_LINK_MODE=copy \
  -e PYTHONPATH="$WORK/k2-build/lib.linux-aarch64-cpython-312" -e CUDA_HOME="$WORK/cuda" \
  -e CPLUS_INCLUDE_PATH="$WORK/nvtx/c/include" -e K2_MAKE_ARGS=-j12 \
  -e K2_CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release -DK2_ENABLE_TESTS=OFF -DK2_ENABLE_BENCHMARK=OFF -UTORCH_LIBRARY" \
  "${IMAGE:-nvcr.io/nvidia/vllm:26.10-py3}" "$@"
