# Training on a DGX Spark

These scripts prepare the fine-tuning of the TinyASR Hindi model.

**State on 2026-12-31.** `setup.sh` runs to the end, the checks ran and the untrained weights export. A short training run with these scripts ended and saved checkpoints. A checkpoint from step 100 exported and ran in the `stt` command. A setup in an empty folder was not finished. See [experiment 005](../docs/experiments/005-training-setup.md).

## What you need

- A DGX Spark (GB10, aarch64). Tried with driver 580 and CUDA 13.0.
- Docker with GPU access, and NVIDIA's image `nvcr.io/nvidia/vllm:26.10-py3`. It has PyTorch, CUDA, cmake and ffmpeg for this GPU.
- `uv` and `git` on the host, and network access.
- `ffmpeg` on the host, only to try a model with `stt`.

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

`loadtest.py` reports 795 of 795 tensors that fit. `shadowed.py` prints `0 shadowed`. The results of the other two are in [experiment 005](../docs/experiments/005-training-setup.md).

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

`./run.sh NAME MIX DEV [END_STEP] [MAX_DURATION]` starts a new experiment in `work/exp/NAME`.

Name a run after its page in [the experiment log](../docs/experiments/README.md): run `007-first-trial` belongs to page `007-...`. Two runs of one page end in `-a` and `-b`. `smoke` is only the setup test. Upload each run that ended to Hugging Face under its name, or write on its page: ``Not uploaded: `NAME`: reason.`` [`hub.json`](hub.json) names the repository and the folder of the runs. The step count starts at 1000, so an `END_STEP` of 1200 trains 200 steps. `MAX_DURATION` is the seconds of audio in one step.

After a finished run, keep the final checkpoint and delete the older ones. The maintainer gave a standing yes for this on 2027-01-01.

Pack an ended run before the upload. It writes `work/hub/NAME` with the small model, the log and the checkpoint. The small model is the 8-bit file, or the 4-bit one of a run that made only that. It removes folder paths, the computer's name and the optimizer. `1500` is the step of the checkpoint.

```sh
./container.sh .venv/bin/python pack_run.py NAME 1500
```

Settings for `container.sh`: `WORK` (work folder), `IMAGE` (container image), `NAME` (container name).

## Export a model

```sh
./container.sh uv run python export.py work/exp/smoke/checkpoint-200.pt work/exp/smoke/hi-mr-ur.tzf.gz
./container.sh uv run python export.py published work/exp/published/hi-mr-ur.tzf.gz    # the untrained weights
```

To try the model, run this from the main folder:

```sh
TINYASR_MODELS=training/work/exp/smoke uv run stt file talk.mp3 -l hi
```

Two checks of an exported model, also from the main folder:

```sh
uv run python training/checks/compare_export.py training/work/exp/published/hi-mr-ur.tzf.gz   # against the published file
TINYASR_MODELS=training/work/exp/smoke uv run python training/checks/smoke_wer.py             # error rate on the smoke clips
```

## Trial runs

From `training/`. `make_mix.py` picks the clips, and each share is a number of hours. `trial.sh` starts a run in the background, or goes on with one that stopped. [Experiment 007](../docs/experiments/007-first-trial.md) has all commands and the rule for "better".

```sh
./container.sh .venv/bin/python make_mix.py work/trials/mix mucs/train.filtered.jsonl=70 ami/train.marked.jsonl=38
./trial.sh 007-first-trial-a 0.0045 1500 work/trials/mix
```

`trial_both.sh` takes the same four values and trains one model on the GPUs of two computers. Each GPU takes half of the audio of a step, so the steps and the rate stay the same. The second computer needs Docker, the image and a fast network to this one. The script copies the setup, the clips and the last checkpoint there, so the first start takes longer. Use the same command to go on with a run that stopped.

```sh
OTHER=second-computer THERE=tiny-asr ./trial_both.sh 007-first-trial-a 0.0045 1500 work/trials/mix
```

If another tool that follows links filled the folder on the second computer, first remove `.venv` and the tool folders under `work/` there (`tinyasr`, `icefall`, `k2-build`, `cuda`, `nvtx`). The script copies links as links and cannot replace real folders.

A fifth value, `CHECKPOINT`, trains for the 4-bit file. The run starts from that checkpoint, such as an averaged one. Each step sees the weights rounded as `export.py` rounds them, the decoder and the joiner do not change, and the rate falls over the whole run. Export the last checkpoint as it is, without `average.py`. **Such a run cannot be resumed.** Delete its folder or take a new name. `trial_both.sh` takes the value too. See [experiment 013](../docs/experiments/013-four-bit-training.md).

Compare a model with the published one from the main folder, with `training/checks/heldout.py` (`choose`, `run MODEL`, `judge NAME`).

### Watch a long run

[`checks/quality.py`](checks/quality.py) scores one checkpoint on conversation, and it works alone. The maintainer also runs it from the training monitor of pstack, a private tool of the maintainer. This command runs from the main folder, and `<pstack>` is the folder of the tool:

```sh
node <pstack>/skills/poteto-mode/scripts/monitor.mjs watch --quality 'uv run --no-sync python training/checks/quality.py' --baseline 27.24 --better lower --tolerance 0.02 --checkpoints '^checkpoint-\d+000\.pt$' training/work/exp/NAME/run.log
```

For a run on two computers, give only `run.log`. Otherwise each checkpoint is scored twice. The values are explained in [experiment 014](../docs/experiments/014-conversation-trials.md#monitor).

## Get the training speech

Run this from the main folder. It downloads about 115 GB to `training/work/data/`, and it is safe to stop and run again.

```sh
uv run hf auth login                        # once, after you accept the terms of IndicVoices on its page
uv run python training/fetch_data.py        # or one set: spring, indicvoices, mucs, ami
```

The sets and their licences are in [the data page](../docs/fine-tuning/data.md#chosen-sets). Then prepare the clips. The command takes every set that is downloaded whole, or the sets that you name. It needs the benchmark sets of [bench/](../bench/README.md).

```sh
uv run --no-sync python training/prepare_data.py            # or name a set: mucs, ami, indicvoices, spring
```

The result goes to `training/work/prepared/SET/`, see [the data page](../docs/fine-tuning/data.md#prepared-clips). Name `spring` for SPRING-INX, which has its own reader in `prepare_spring.py`.

To add punctuation to the labels, run this for each file. Use `en` for AMI. Keep `OUT.jsonl` in the folder of the input, so that the audio paths still work. For the run on the full data, see [experiment 006](../docs/experiments/006-punctuation.md).

```sh
uv run --no-sync python training/punctuate.py training/work/prepared/mucs/train.jsonl hi training/work/prepared/mucs/OUT.jsonl
```

For SPRING-INX and MUCS, name the output `FILE.marked.jsonl`. Then drop the clips whose label lacks speech. This writes `FILE.filtered.jsonl`.

```sh
uv run --no-sync python training/prepare_spring.py FILE.marked.jsonl
```

To repair the spelling of the labels with the published model, run this. It writes `train.spelled.jsonl` beside each input, see [experiment 008](../docs/experiments/008-label-spelling.md). [Experiment 009](../docs/experiments/009-fourth-trial.md) trained on them and found little effect.

```sh
uv run --no-sync python training/respell.py training/work/prepared/spring/train.filtered.jsonl
```

## Use your own data

1. Write one JSON line for each clip: `{"audio": "clip.wav", "text": "..."}`. Write English words in Latin letters. Audio is 16 kHz mono, 0.5 to 30 seconds. A relative path starts at the folder of the JSON file.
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
| `fetch_data.py` | Downloads the training speech at fixed versions |
| `labels.py`, `labels_*.txt` | The writing rule for training labels, and its word lists |
| `prepare_data.py` | Turns the downloaded sets into training clips |
| `prepare_spring.py` | Reads SPRING-INX for `prepare_data.py` |
| `punctuate.py` | Copies the punctuation of the published model into the labels |
| `respell.py` | Takes the spelling of the published model into the labels |
| `drop_early.py` | Leaves out clips whose label stops before the speech does |
| `smoke_data.py` | Makes the tiny test data from FLEURS |
| `hub.json` | The Hugging Face repository and the folder of the runs |
| `finetune.py`, `trial.sh` | A fine-tuning run from the published weights |
| `trial_both.sh` | The same run on the GPUs of two computers |
| `make_mix.py` | Picks and joins the clips of a run |
| `pick_kinds.py` | Makes a clip list with set hours of conversation and of other speech |
| `checks/heldout.py` | Scores on held-out clips, and the rule for "better" |
| `checks/against.py` | Compares a model with an earlier fine-tuned one on every held-out set and on the conversation score (rules 3 and 4 of experiment 012) |
| `checks/quality.py` | The conversation score of one checkpoint, for `--quality` of pstack's training monitor. An alarm only |
| `export.py` | Turns a checkpoint into a model file for the engine |
| `average.py` | Averages a fine-tuned checkpoint with the published weights |
| `pack_run.py` | Packs an ended run for Hugging Face, without private details |
| `model-card.md` | The model card of [the Hugging Face repository](https://huggingface.co/ianuragbhatt/tiny-asr-hindi-english) |
| `pyproject.toml`, `uv.lock` | Packages that the image lacks |
| `checks/hindi_model.py` | Loads the Hindi model in the trainer, for the other checks |
| `checks/loadtest.py`, `shadowed.py`, `cudnn.py`, `convcheck.py` | The checks of the setup |
| `checks/compare_export.py`, `smoke_wer.py` | The checks of an exported model |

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
| `could not find TARGET torch_cuda` | A second CMake configure of the same k2 folder skips `find_package(Torch)`, because the first one saved `TORCH_LIBRARY`. `container.sh` passes `-UTORCH_LIBRARY` |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` | The image's compiler library is too new for the driver. `nvidia-nvvm==13.0.88` and `CUDA_HOME` fix it |
| `libnvvm.so: cannot open shared object file` | numba needs the link name `libnvvm.so.4` |
| `CUDNN_STATUS_NOT_SUPPORTED_SUBLIBRARY_UNAVAILABLE` | Apply the trainer patch |
| `FileNotFoundError` for `ffmpeg` from `stt` | The host has no `ffmpeg`. Install it |
| `at least two iterables to multiplex` | Give the mix file at least two cut files |

More detail is in [experiment 002](../docs/experiments/002-spark-build.md) and [005](../docs/experiments/005-training-setup.md).
