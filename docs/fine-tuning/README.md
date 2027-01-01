# Fine-tuning TinyASR for Hindi and Hindi-English conversations, meetings included

The goal is fewer errors on Hindi and Hindi-English conversations, meetings included, with a small model that we can publish and measure on public benchmarks.

## Status

As of 2027-01-01. **There are experimental fine-tuned models. None is recommended yet.**

| Item | State |
|---|---|
| Public baselines | Measured, [experiment 001](../experiments/001-public-baselines.md). Vaani was scored later, [benchmarks](../../bench/README.md#scores) |
| Training stack on a DGX Spark | Worked by hand, [experiment 002](../experiments/002-spark-build.md) |
| Training steps | Run on tiny data, learning not shown, [experiment 003](../experiments/003-smoke-training.md) |
| Save | A short test run saved checkpoints, [experiment 005](../experiments/005-training-setup.md) |
| Export | A test checkpoint exported and ran in `stt` |
| Setup scripts in `training/` | Ran to the end. A run in an empty folder did not finish |
| Trial runs | Done: the averaged model of the fourth trial passes the rule ([009](../experiments/009-fourth-trial.md)). Full training done, its averaged model is recommended for mixed Hindi-English speech ([010](../experiments/010-full-training.md)) |
| Training data | All four sets prepared, with punctuation, [data.md](data.md#prepared-clips) |
| Licence | Code: [Apache 2.0](../../LICENSE). Published models: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

## Pages

- [plan.md](plan.md): the seven steps and the open decisions.
- [data.md](data.md): training data, licences and rules.
- [model.md](model.md): the base model, the trainer and the export.
- [community.md](community.md): recipes from other people.
- [../../training/README.md](../../training/README.md): how to set up and run.
