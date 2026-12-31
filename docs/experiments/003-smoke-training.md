# 003. Short training run on tiny data

Date: 2026-12-31. Status: training steps run. Nothing saved or exported.

## Question

Does the published Hindi checkpoint load into the official trainer, and do training steps run?

## Setup

- Trainer `zapformer_v10`, set to build a Zipformer. Reasons are in [model.md](../fine-tuning/model.md).
- Start weights: the dequantized `hi-mr-ur` checkpoint.
- Data: 199 clips from the FLEURS Hindi validation split, in two files. For a pipeline test only, never for a real model.
- One GPU, `--max-duration 600`, 2 data workers, `base-lr` 0.045. The stack is from [experiment 002](002-spark-build.md).

## Command

A one-off script ran `train/run.py`. The same settings are now in `training/recipe.json` and `training/run.sh`. Those files have not run yet.

**2026-12-31, later:** they have run, see [experiment 005](005-training-setup.md).

## Result

Numbers are from the trainer logs of the runs. The logs are not in the repository.

- The checkpoint loaded: 795 of 795 tensors, plus 4 new ones for the helper loss. The model has 63,053,052 parameters.
- About 2.1 s for each step (batch 0 to batch 50 took 107 s).
- Peak GPU memory 23,636 MB.

| At | Total loss | Main loss (`pruned_loss`) |
|---|---|---|
| Batch 0 | 1.577 | 0.464 |
| Batch 50 | 0.279 | 0.450 |

**This does not show learning.** The main loss hardly moved. Most of the fall in the total is probably from the four new tensors. A time limit of 170 s stopped the run, so no checkpoint was saved.

## What went wrong before this run

| Symptom | Cause | Fix |
|---|---|---|
| `There have to be at least two iterables to multiplex` | The data mix had one source | Give the mix at least two files |
| `DynamicBucketingSampler checkpointing requires indexed lazy inputs` | lhotse 2 cannot save this sampler's state | `training/patches/icefall.patch` saves no sampler state |

The GPU errors are in [experiment 002](002-spark-build.md).

## Lesson

- Read a log from the first error, not the last. A failure while saving hid the GPU error in one run.
- A falling total loss is not proof. Watch the main loss.

## Next step

Train long enough to save a checkpoint, export it and load it in the engine. Test lower learning rates: the rate reached 1.29e-2.
