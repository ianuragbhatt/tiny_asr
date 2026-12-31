---
license: apache-2.0
language:
- hi
- en
base_model: TelegramMessenger/TinyASR
pipeline_tag: automatic-speech-recognition
tags:
- speech-recognition
- hindi
- hinglish
- code-switching
- tinyasr
---

# TinyASR for Hindi and Hindi-English meetings

**There is no fine-tuned model here yet.** This repository will hold the models and checkpoints of a fine-tune of [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) for Hindi and mixed Hindi-English meeting speech.

Code, plan and experiment log: [github.com/ianuragbhatt/tiny_asr](https://github.com/ianuragbhatt/tiny_asr)

## Scores to beat

Word error rate of the published Hindi model `hi-mr-ur`, before any fine-tuning. Lower is better.

| Test set | Exact | Forgiving |
|---|---|---|
| MUCS 2021 blind test, Hindi with English | 19.4% | 14.9% |
| FLEURS Hindi | 12.2% | 7.5% |
| Common Voice Hindi | 15.3% | 9.1% |
| Kathbath Hindi | 12.6% | 7.1% |

"Forgiving" accepts Hindi spelling variants and an English word written in Hindi letters. The data versions and rules are in [the benchmark page](https://github.com/ianuragbhatt/tiny_asr/blob/main/bench/README.md). [Experiment 001](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/001-public-baselines.md) holds the first measurement.

## Known limits

- None of the test sets above has real meetings.
- The forgiving score also accepts a few wrong words. See [experiment 004](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/004-baseline-validation.md).
- The training data is not chosen yet.

## What will be here

- `RUN/hi-mr-ur.tzf.gz`: the small model for the TinyASR engine.
- `RUN/checkpoint-STEP.pt`: the training checkpoints, to start from or to repeat the work.
- The scores of each run on the test sets above.

Each run has the name of its page in [the experiment log](https://github.com/ianuragbhatt/tiny_asr/tree/main/docs/experiments).

## How to use a model

There is no model to use yet. When there is one, put `hi-mr-ur.tzf.gz` in a folder and name it in `TINYASR_MODELS`:

```sh
TINYASR_MODELS=FOLDER uv run stt file talk.mp3 -l hi
```

Run it from the code repository. See [the laptop page](https://github.com/ianuragbhatt/tiny_asr/blob/main/laptop/README.md).

## Licence

The code and our own models use [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), as the base model does. Data sets keep their own licences, which can limit what you may do with a trained model.
