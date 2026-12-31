# 005. Training setup from end to end

Date: 2026-12-31. Status: done. A setup in an empty folder is still not proven.

## Question

Do the scripts in `training/` set up a DGX Spark, train, save and export a model that the `stt` tool can use?

## Done when

- `setup.sh` runs to the end.
- The four checks in `training/checks/` pass.
- A short run trains, saves a checkpoint and exports it.
- The exported model works in `stt`.

## Setup

A DGX Spark, with the image and versions of [experiment 002](002-spark-build.md). The test data comes from `training/smoke_data.py`: 100 and 99 training clips, and 40 clips to validate. It tests the pipeline and must never train a real model.

## Command

```sh
cd training
./setup.sh
./container.sh uv run python checks/loadtest.py
./container.sh uv run python checks/shadowed.py
./container.sh uv run python checks/cudnn.py
./container.sh uv run python checks/convcheck.py clip.wav
./container.sh uv run python export.py published work/exp/published/hi-mr-ur.tzf.gz
```

The training run used the commands in the [training README](../../training/README.md#run). Its settings in `work/exp/smoke/launch.json` match `run.sh` with the default end step and duration.

## Result

**Setup.** `setup.sh` ran to the end with exit 0. A second run ends at once with `Ready`. The last part of the k2 build, from 54% to 100%, took about 9 minutes with 12 jobs. A run in a new empty folder was started and stopped at 75% of the k2 build, cause not known. So it is not proven.

**Checks.**

- `loadtest.py`: 795 of 795 tensors fit. 4 are new (`simple_am_proj`, `simple_lm_proj`). Three test sentences pass the tokenizer.
- `shadowed.py`: `0 shadowed`.
- `cudnn.py`: with cuDNN on, the 3x3, 3x3 stride 2 and 1x1 convolutions and the LSTM fail. The 7x7 and 31-wide depthwise convolutions work. With cuDNN off, all agree with the CPU to 4e-07 or better.
- `convcheck.py`, GPU against CPU with cuDNN off:

| Compared | Difference |
|---|---|
| First convolutions | 6.0e-07 |
| Encoder | 1.4e-06 |
| Decoder | 6.7e-06 |
| Gradients, CPU against CPU with two seeds | 0.16 |
| Gradients, CPU against GPU with random draws fixed | 0.0019 |

**Export of the untrained weights.** The file is 30.3 MiB.

`uv run python training/checks/compare_export.py training/work/exp/published/hi-mr-ur.tzf.gz`, run from the main folder, compares it with the published file.

- Its format, settings, texts and tensor names are the same as in the published `hi-mr-ur` file.
- 793 of 795 tensors are byte for byte the same. The other two are `self_attn_weights.in_proj` of encoder stacks 1 and 3. The cause is not checked.
- On `fleurs-hi` (418 clips), the output file is byte for byte the same as with the published model: 7.5% forgiving WER, 12.2% exact. This passes the export mark of the [plan](../fine-tuning/plan.md) (within 0.5 points).

**Training run.** It ran to the end (`Done!` in the trainer log), about 8 minutes from the start of training. The exit code was not recorded.

- 795 of 795 tensors loaded, plus 4 new ones.
- It saved `checkpoint-100.pt` and `checkpoint-200.pt` (about 1.0 GB each), `epoch-1.pt` and two `best-*.pt` files in `work/exp/smoke`.
- Peak GPU memory at batch 0: 23,619 MB.
- About 2.3 s for each step (batch 0 to batch 150 took 345 s).

| At | Total loss | Main loss (`pruned_loss`) |
|---|---|---|
| Batch 0 | 1.568 | 0.381 |
| Batch 50 | 0.278 | 0.451 |
| Batch 100 | 0.239 | 0.120 |
| Batch 150 | 0.201 | 0.094 |

The losses are those of single training batches. The validation loss was computed only at batch 0 (1.565), so **this does not show learning** on held-out clips. The data is far too small for that anyway.

The numbers come from `work/exp/smoke/log/`, which Git ignores.

**Export of a trained checkpoint.** `checkpoint-100.pt` exported: 795 tensors, 30.3 MiB.

```sh
./container.sh uv run --no-sync python export.py work/exp/smoke/checkpoint-100.pt work/exp/smoke-100/hi-mr-ur.tzf.gz
```

The engine loaded this file with `TINYASR_MODELS=training/work/exp/smoke-100`, through the Python class `Recognizer`. The same comparison shows that 15 of its 795 tensors are still those of the published file. These commands, from the main folder, give the scores:

```sh
uv run python training/checks/smoke_wer.py
TINYASR_MODELS=training/work/exp/smoke-100 uv run python training/checks/smoke_wer.py
```

| Clips | Published model, exact / forgiving WER | After 100 steps |
|---|---|---|
| 199 used in training | 11.9% / 7.8% | 10.1% / 8.6% |
| 40 held out | 9.9% / 5.5% | 9.4% / 6.6% |

No transcript was empty. This is **not an improvement**: on the held-out clips the exact score is a little better and the forgiving score is worse, on 40 clips and one run.

**The `stt` command** ran with the trained export on one held-out clip. It ended with exit 0 and gave Hindi text.

```sh
TINYASR_MODELS=training/work/exp/smoke-100 uv run stt file CLIP -l hi
```

Not done: `checkpoint-200.pt` was not exported.

## What went wrong

**A second run of `setup.sh` failed in seconds** with `set_property could not find TARGET torch_cuda` (`work/k2-build.log`).

- Cause: `cmake/torch.cmake` in k2 calls `find_package(Torch)` only if `TORCH_LIBRARY` is not defined. The first configure saves `TORCH_LIBRARY` in `CMakeCache.txt`. So every later configure of the same folder fails.
- Fix: `-UTORCH_LIBRARY` in `K2_CMAKE_ARGS` in `training/container.sh`.
- This is likely also why packaging failed in [experiment 002](002-spark-build.md). Not tested.

**15 packages hid packages of the image** (`shadowed.py`).

- 14 were plain copies. Never-true overrides in `training/pyproject.toml` remove them.
- `nvidia-nvvm` replaces the image's version on purpose. The script now leaves it out (`ON_PURPOSE`).

**`loadtest.py` and `convcheck.py` failed** with `cannot import name AsrModel from partially initialized module model`.

- Cause: our `checks/model.py` had the same name as `model.py` of the official trainer.
- Fix: renamed to `checks/hindi_model.py`.

**`stt` stopped with `FileNotFoundError` for `ffmpeg`.**

- Cause: the DGX Spark has no `ffmpeg` of its own. The training image has it, but `stt` runs outside the image.
- Fix: install `ffmpeg`. For this test a temporary wrapper, not in the repository, ran `ffmpeg` from the image.

## Where models go

Trained models and checkpoints will go to [ianuragbhatt/tiny-asr-hindi-english](https://huggingface.co/ianuragbhatt/tiny-asr-hindi-english) on Hugging Face. It holds only a model card for now. The model from this setup test stays local.

Not uploaded: `smoke`: it only proves the setup.

The checkpoints of this run were deleted on 2026-12-31, before `checkpoint-200.pt` was exported. The log, the settings and the exported model from step 100 stay in `training/work/exp/`. `run.sh` makes such a run again.

## Retro

**Expected and happened.** We expected setup, training, saving, export and a test in `stt`. All of these happened, on tiny data. The model did not clearly improve. A setup in an empty folder did not finish.

**What cost time.** The three failures under "What went wrong". How long each one took is not recorded.

**What we would do another way.**

- Record the exit code of the training run.
- Write the scoring script into the repository before the first score. It is there now.

**The next run changes.**

- Validate again after the first steps, because one validation at batch 0 cannot show learning.
- Take the name of its experiment page, so that each run has one page. See [training README](../../training/README.md#run).

## Next step

Choose the training speech and check its licences, step 3 of the [plan](../fine-tuning/plan.md). Still open: a setup in an empty folder.
