# tiny-asr

Fine-tune Telegram's [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) speech model for Hindi and Hindi-English conversations, meetings included, on a DGX Spark. This repository holds the training setup, the benchmarks and the experiment log.

The goal is fewer errors on Hindi and Hindi-English conversations, meetings included, with a small model that we can publish and measure on public benchmarks.

## Status

- **One fine-tuned model is recommended for mixed Hindi-English speech:** `010-full-training-half`. All other models of the training runs are experimental, also a smaller 4-bit file of about 32 MB, `013-four-bit-b` ([experiment 013](docs/experiments/013-four-bit-training.md)) ([Hugging Face](https://huggingface.co/ianuragbhatt/tiny-asr-hindi-english)).
- A newer full training with more conversation, `015-conversation-full-half`, passes its rules. Its recommendation is open. On public sets it is better than `010-full-training-half` on MUCS (11.2% against 12.0%) and slightly worse on Common Voice and Kathbath (forgiving) ([experiment 015](docs/experiments/015-conversation-full-training.md)).
- The scores of the shipped models are measured. They are the starting point.
- Four trial runs are done. None passes the rule for "better" alone ([experiment 007](docs/experiments/007-first-trial.md)). The fourth passes it after averaging with the published weights ([experiment 009](docs/experiments/009-fourth-trial.md)). The full training is done. Its averaged model passes the rule and is recommended for mixed Hindi-English speech: 12.0% against 14.9% on the MUCS benchmark, and 6.9% to 9.2% against 7.1% to 9.1% on three read Hindi benchmarks (forgiving) ([experiment 010](docs/experiments/010-full-training.md)).
- A short run on tiny data saved checkpoints. It does not show learning. A trained checkpoint exported and ran in `stt`. No improvement is shown ([experiment 005](docs/experiments/005-training-setup.md)).
- Licence: [Apache 2.0](LICENSE) for the code, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for published models.

## Starting scores

Word error rate of the shipped Hindi and English models on public sets, lower is better. "Forgiving" accepts spelling variants and a word in the other script.

| Speech | Model | Forgiving WER | Exact WER |
|---|---|---|---|
| Hindi mixed with English (MUCS 2021 blind) | `hi` | 14.9% | 19.4% |
| Hindi (FLEURS) | `hi` | 7.5% | 12.2% |
| English (FLEURS) | `en` | 6.8% | 7.4% |

All sets, scoring rules and limits are in [bench/README.md](bench/README.md).

## How the work goes

| Step | What happens | State | Read |
|---|---|---|---|
| Data | Choose speech with a licence that allows publishing | Four sets prepared, with punctuation | [data.md](docs/fine-tuning/data.md) |
| Train | Fine-tune the Hindi model on a DGX Spark | A short test run works. Setup in an empty folder not finished | [training/](training/README.md) |
| Measure | Score the model on public benchmarks | Starting scores measured | [bench/](bench/README.md) |
| Export | Write the model in the format of the engine | Works in a test, also in `stt` | [model.md](docs/fine-tuning/model.md#export) |

The order of the work and the open decisions are in the [plan](docs/fine-tuning/plan.md). Each experiment has a page in [docs/experiments/](docs/experiments/README.md).

## Where things are

| Path | What it holds |
|---|---|
| `training/` | [Training setup](training/README.md) for a DGX Spark |
| `bench/` | [Public benchmarks](bench/README.md) and accuracy checks |
| `docs/` | [All documentation](docs/README.md): the fine-tuning plan, experiments and lessons |
| `tests/` | Tests of the scorer |
| `laptop/` | [Try a model on your laptop](laptop/README.md): the `stt` command, its tests and a Swift example |

`bench/` uses the Python package in `laptop/src/`, so one `uv` project at the root installs both.

## Start

To measure the shipped models, you need [uv](https://docs.astral.sh/uv/), Rust (`cargo`) and `git`.

```sh
git clone https://github.com/ianuragbhatt/tiny_asr.git
cd tiny_asr
./setup.sh                                       # builds the engine, installs the Python packages
uv run python bench/public.py fetch              # public sets, about 1.9 GB
uv run python bench/public.py run fleurs-hi hi   # one set, one model
uv run python bench/public.py score
```

To train, you need a DGX Spark with Docker and NVIDIA's image. Follow [training/README.md](training/README.md).

## Contribute

Read [CONTRIBUTING.md](CONTRIBUTING.md). It says which checks to run, where new files go and which clips must never be used for training.

## Licence

The [Apache License 2.0](LICENSE) covers the code in this repository. Our published models use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), because one training set (MUCS) has a share-alike licence. No model is published yet.

Data sets keep their own licences. These can limit what you may do with a model that is trained on them. See [data.md](docs/fine-tuning/data.md).

The patches in `training/patches/` change [k2](https://github.com/k2-fsa/k2), [icefall](https://github.com/k2-fsa/icefall) and the training scripts of [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR). All three use Apache 2.0. The original code in the patches belongs to its authors.

## Try a model on your laptop

The `stt` command transcribes a file or your microphone. See [laptop/README.md](laptop/README.md).
