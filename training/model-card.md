---
license: cc-by-sa-4.0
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

**These are experimental models. None is recommended.** They come from five fine-tuning runs of [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) for Hindi and mixed Hindi-English speech. Three pass our rule for "better than the published model": `009-fourth-trial-half`, `010-full-training-half` and `010-full-training`. The planned model of the long run is `010-full-training-half`, the average of that run and the published weights.

In short: the fine-tuned runs are better on Hindi-English software tutorials and worse on read Hindi. An averaged model keeps most of the gain and loses little on read Hindi.

Code, plan and experiment log: [github.com/ianuragbhatt/tiny_asr](https://github.com/ianuragbhatt/tiny_asr). The full record is in [experiment 007](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/007-first-trial.md) (runs `a`, `b`, `c`), [experiment 009](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/009-fourth-trial.md) (the fourth run) and [experiment 010](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/010-full-training.md) (the long run).

## Files

| Folder | What it is | Passes our rule |
|---|---|---|
| `007-first-trial-a` | Run, highest learning rate 0.0045 | No |
| `007-first-trial-b` | Run, rate 0.0015 | No |
| `007-first-trial-c` | Run, rate 0.0005 | No |
| `009-fourth-trial` | Run, rate 0.0015, labels with repaired spelling | No |
| `009-fourth-trial-half` | Half `009-fourth-trial`, half the published weights | Yes |
| `010-full-training` | Long run, 10,000 steps. Not the planned model | Yes |
| `010-full-training-half` | Half `010-full-training`, half the published weights. The planned model | Yes |

Each folder has:

- `hi-mr-ur.tzf.gz`: the small model for the TinyASR engine, 8 bits, 54 to 57 MB.
- `checkpoint-1500.pt`, or `checkpoint-10000.pt` for the long run: the weights and settings without the optimizer. A run cannot resume from it.
- `run.log`: the training log. In a `-half` folder it is the log of the run that was averaged.

## Scores

Word error rate in percent, forgiving / exact. Lower is better. All at 8 bits with the setting `hi`. "Published" is the Hindi model `hi-mr-ur` before fine-tuning. "Forgiving" accepts Hindi spelling variants and an English word written in Hindi letters. The data versions and rules are in [the benchmark page](https://github.com/ianuragbhatt/tiny_asr/blob/main/bench/README.md).

| Test set | Published | 009 average | 010 average | 010 alone |
|---|---|---|---|---|
| MUCS 2021 blind test, Hindi with English | 14.9 / 19.4 | 12.5 / 15.6 | 12.0 / 15.0 | 12.4 / 15.6 |
| FLEURS Hindi, read | 7.5 / 12.2 | 7.8 / 14.3 | 7.9 / 14.4 | 9.1 / 17.6 |
| Common Voice Hindi, read | 9.1 / 15.3 | 9.1 / 17.5 | 9.2 / 18.5 | 11.4 / 23.9 |
| Kathbath Hindi | 7.1 / 12.6 | 7.0 / 14.4 | 6.9 / 15.0 | 8.0 / 17.9 |

The scores of runs `a`, `b` and `c` are in [experiment 007](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/007-first-trial.md#public-benchmarks). The run `009-fourth-trial` alone was not measured on these sets. The long run adds little on these sets: the average of the short run `b` with the published weights scored 12.1 / 15.1 on MUCS and the same within 0.1 points on the other three (forgiving). That model is not uploaded.

## Training data

| Runs | Clips | Hours, with pauses |
|---|---|---|
| The four runs of 1,500 steps | 136,390 | about 249 |
| `010-full-training` | 554,264 | 1,101 |

Half of the clips in the short runs are joined into pieces of 10 to 28 seconds. The fourth run and the long run have repaired spelling in the Hindi labels. In the long run the small sets repeat, so that the shares stay as in the short runs.

| Set | Hours, short runs | Hours, long run | Licence |
|---|---|---|---|
| [IndicVoices Hindi](https://huggingface.co/datasets/ai4bharat/IndicVoices) | 92.8 | 645.3 | CC BY 4.0 |
| [MUCS 2021 Hindi-English](https://www.openslr.org/104/) | 60.8 | 71.1 | CC BY-SA 4.0 |
| [SPRING-INX Hindi](https://asr.iitm.ac.in/dataset) | 56.0 | 313.9 | CC BY 4.0 |
| [AMI, headset part](https://huggingface.co/datasets/edinburghcstr/ami) | 39.1 | 71.0 | CC BY 4.0 |

The punctuation in the labels was copied from the output of the published model.

## Known limits

- No test on real meetings.
- The MUCS training data and the MUCS test are both Spoken Tutorial recordings. Some short texts occur in both.
- On our own held-out clips, the MUCS gain of `010-full-training-half` is 4.4 points with our choice of clips and 0.6 points on the clips that the published model hears. See [experiment 010](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/010-full-training.md#the-second-condition).
- On public read Hindi, exact WER is 2.2 to 3.2 points worse than the published model.
- The models write fewer numbers as digits. Numbers come out as words more often. This is strongest in `010-full-training`.
- Only an 8-bit model file is given. A 4-bit export was not measured.
- `fleurs-en` and the setting `hi,en,ar` were not measured.
- The forgiving score also accepts a few wrong words. See [experiment 004](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/004-baseline-validation.md).

## How to use

Set up [the code repository](https://github.com/ianuragbhatt/tiny_asr/blob/main/laptop/README.md) first. Then download one model and name its folder in `TINYASR_MODELS`:

```sh
hf download ianuragbhatt/tiny-asr-hindi-english 010-full-training-half/hi-mr-ur.tzf.gz --local-dir models
TINYASR_MODELS=$PWD/models/010-full-training-half uv run stt file talk.mp3 -l hi
```

`010-full-training-half` is in the example because it is the planned model of the long run. That is not a recommendation.

## Licence

Our models here use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), because one training set has a share-alike licence. The base model TinyASR uses [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), and so does our code. Data sets keep their own licences.
