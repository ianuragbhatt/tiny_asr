# Training on a DGX Spark

These scripts prepare the fine-tuning of the TinyASR Hindi model.

**Not proven end to end.** The last run of `setup.sh` was stopped during the k2 build at 54%. Earlier one-off builds and a short training run worked, see [experiment 002](../docs/experiments/002-spark-build.md) and [003](../docs/experiments/003-smoke-training.md). No checkpoint has been saved or exported.

## What you need

- A DGX Spark (GB10, aarch64). Tried with driver 580 and CUDA 13.0.
- Docker with GPU access, and NVIDIA's image `nvcr.io/nvidia/vllm:26.10-py3`. It has PyTorch, CUDA, cmake and ffmpeg for this GPU.
- `uv` and `git` on the host, and network access.

## Set up

```sh
cd training
./setup.sh
```

The script fetches fixed versions of NVTX, icefall, k2 and the TinyASR training files with the Hindi checkpoint. It applies the patches, makes the environment and builds k2. Everything goes to `training/work/`, which Git ignores. You can run it again.

The k2 log is `work/k2-build.log`.

## Check the setup

```sh
./container.sh uv run python checks/loadtest.py         # the checkpoint fits the trainer
./container.sh uv run python checks/shadowed.py         # no package hides one of the image
./container.sh uv run python checks/cudnn.py            # which operations fail with cuDNN on
./container.sh uv run python checks/convcheck.py clip.wav   # GPU against CPU; any 16 kHz mono speech
```

None of these has run in its current form. The goal of `shadowed.py` is `0 shadowed`.

## Run

A small test with tiny data, to prove that the pipeline runs. It must never train a real model.

```sh
./container.sh uv run python smoke_data.py
for part in a b dev; do
  ./container.sh uv run python work/tinyasr/train/prepare_cuts.py --input work/smoke/$part.jsonl \
    --lang hi --out-cuts work/smoke/$part.jsonl.gz
done
./run.sh smoke work/smoke/mix.json work/smoke/dev.jsonl.gz
```

`./run.sh NAME MIX DEV [END_STEP] [MAX_DURATION]` starts a new experiment in `work/exp/NAME`. The step count starts at 1000, so an `END_STEP` of 1200 trains 200 steps. `MAX_DURATION` is the seconds of audio in one step.

Settings for `container.sh`: `WORK` (work folder), `IMAGE` (container image), `NAME` (container name).

## Use your own data

1. Write one JSON line for each clip: `{"audio": "clip.wav", "text": "..."}`. Audio is 16 kHz mono, 0.5 to 30 seconds. A relative path starts at the folder of the JSON file.
2. Make the cuts with `prepare_cuts.py --input FILE.jsonl --lang hi --out-cuts FILE.jsonl.gz`, as above.
3. Write a mix file with at least two cut files and their shares: `{"/path/a.jsonl.gz": 0.5, "/path/b.jsonl.gz": 0.5}`.

Keep the files under `training/work/`, so that the container can see them. Read the [data rules](../docs/fine-tuning/data.md#rules) first.

## Files

| File | What it does |
|---|---|
| `setup.sh` | Fetches, patches and builds |
| `container.sh` | Runs a command inside the image |
| `run.sh` | Starts a training run |
| `recipe.json` | Trainer settings for the Hindi model |
| `smoke_data.py` | Makes the tiny test data from FLEURS |
| `pyproject.toml`, `uv.lock` | Packages that the image lacks |
| `checks/model.py` | Loads the Hindi model in the trainer, for the other checks |
| `checks/loadtest.py`, `shadowed.py`, `cudnn.py`, `convcheck.py` | The checks above |

## Patches

| File | What it changes | Why |
|---|---|---|
| `patches/k2-gb10.patch` | k2 CMake architecture detection | Accept `sm_121` |
| `patches/icefall.patch` | Checkpoints save no sampler state | lhotse 2 cannot save it |
| `patches/tinyasr-train.patch` | Turns cuDNN off in the trainer | cuDNN fails on this GPU in `backward()` |
| | `if` branches for two-argument `min` and `max` in the GPU loss | numba 0.68 rejects them |
| | Adds `import os` to the exporter | The export cannot import without it |

## Known errors

| Error | Cause and fix |
|---|---|
| `nvtx3/nvToolsExt.h: No such file` | The image lacks the header. `container.sh` adds it with `CPLUS_INCLUDE_PATH` |
| `could not find TARGET torch_cuda` when packaging k2 | No wheel can be made. `container.sh` puts the build folder on `PYTHONPATH` |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` | The image's compiler library is too new for the driver. `nvidia-nvvm==13.0.88` and `CUDA_HOME` fix it |
| `libnvvm.so: cannot open shared object file` | numba needs the link name `libnvvm.so.4` |
| `CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE` | Apply the trainer patch |
| `at least two iterables to multiplex` | Give the mix file at least two cut files |

More detail, including what was checked with cuDNN off, is in [experiment 002](../docs/experiments/002-spark-build.md).
