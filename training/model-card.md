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

**These are experimental models. None is recommended.** They come from four short fine-tuning runs of [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) for Hindi and mixed Hindi-English speech. Only one passes our rule for "better than the published model": `009-fourth-trial-half`, the average of a fine-tuned run and the published weights. A longer training run has started. It has no result yet.

In short: the fine-tuned runs are better on Hindi-English software tutorials and worse on read Hindi. Averaging keeps most of the gain and loses little on read Hindi.

Code, plan and experiment log: [github.com/ianuragbhatt/tiny_asr](https://github.com/ianuragbhatt/tiny_asr). The full record is in [experiment 007](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/007-first-trial.md) (runs `a`, `b`, `c`) and [experiment 009](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/009-fourth-trial.md) (the fourth run).

## Files

| Folder | What it is | Passes our rule |
|---|---|---|
| `007-first-trial-a` | Run, highest learning rate 0.0045 | No |
| `007-first-trial-b` | Run, rate 0.0015 | No |
| `007-first-trial-c` | Run, rate 0.0005 | No |
| `009-fourth-trial` | Run, rate 0.0015, labels with repaired spelling | No |
| `009-fourth-trial-half` | Half `009-fourth-trial`, half the published weights | Yes |

Each folder has:

- `hi-mr-ur.tzf.gz`: the small model for the TinyASR engine, 8 bits, 54 to 57 MB.
- `checkpoint-1500.pt`: the weights and settings after 1,500 steps, without the optimizer. A run cannot resume from it.
- `run.log`: the training log. In `009-fourth-trial-half` it is the log of the run that was averaged.

## Scores

Word error rate in percent, forgiving / exact. Lower is better. All at 8 bits with the setting `hi`. "Published" is the Hindi model `hi-mr-ur` before fine-tuning. "Forgiving" accepts Hindi spelling variants and an English word written in Hindi letters. The data versions and rules are in [the benchmark page](https://github.com/ianuragbhatt/tiny_asr/blob/main/bench/README.md).

| Test set | Published | `a` | `b` | `c` | 009 average |
|---|---|---|---|---|---|
| MUCS 2021 blind test, Hindi with English | 14.9 / 19.4 | 12.4 / 15.4 | 12.1 / 15.1 | 11.9 / 14.8 | 12.5 / 15.6 |
| FLEURS Hindi, read | 7.5 / 12.2 | 10.8 / 19.7 | 9.1 / 17.6 | 8.5 / 16.5 | 7.8 / 14.3 |
| Common Voice Hindi, read | 9.1 / 15.3 | 14.2 / 25.9 | 11.2 / 22.8 | 9.8 / 20.8 | 9.1 / 17.5 |
| Kathbath Hindi | 7.1 / 12.6 | 10.1 / 19.2 | 8.2 / 17.1 | 7.5 / 16.2 | 7.0 / 14.4 |

The run `009-fourth-trial` alone was not measured on these sets.

The MUCS training data and the MUCS test are both Spoken Tutorial recordings, with no shared talk. A loose one-time check found 87 test clips with a text that is also in the training data. Without them the gain of `a`, `b` and `c` stays: 15.1 published, 12.5, 12.3 and 12.1 (forgiving).

One finding: averaging the weights of `b` with the published weights scored 12.1 on MUCS, 0.4 points better than the average of 009, and the same on read Hindi (forgiving). That model is not uploaded. It was not planned before the runs. See [experiment 007](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/007-first-trial.md#extra-test-averaging-b-with-the-published-weights).

## Training data

136,390 clips, about 249 hours with pauses, the same for all four runs. The fourth run has repaired spelling in the Hindi labels. Half of the clips are joined into pieces of 10 to 28 seconds. Test clips of the benchmarks are not training clips, but some texts occur in both, see above.

| Set | Hours used | Licence |
|---|---|---|
| [IndicVoices Hindi](https://huggingface.co/datasets/ai4bharat/IndicVoices) | 92.8 | CC BY 4.0 |
| [MUCS 2021 Hindi-English](https://www.openslr.org/104/) | 60.8 | CC BY-SA 4.0 |
| [SPRING-INX Hindi](https://asr.iitm.ac.in/dataset) | 56.0 | CC BY 4.0 |
| [AMI, headset part](https://huggingface.co/datasets/edinburghcstr/ami) | 39.1 | CC BY 4.0 |

The punctuation in the labels was copied from the output of the published model.

## Known limits

- No test on real meetings.
- The models write fewer numbers as digits. Numbers come out as words more often.
- Only an 8-bit model file is given. A 4-bit export was not measured.
- `fleurs-en` and the setting `hi,en,ar` were not measured.
- The forgiving score also accepts a few wrong words. See [experiment 004](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/004-baseline-validation.md).

## How to use

Set up [the code repository](https://github.com/ianuragbhatt/tiny_asr/blob/main/laptop/README.md) first. Then download one model and name its folder in `TINYASR_MODELS`:

```sh
hf download ianuragbhatt/tiny-asr-hindi-english 009-fourth-trial-half/hi-mr-ur.tzf.gz --local-dir models
TINYASR_MODELS=$PWD/models/009-fourth-trial-half uv run stt file talk.mp3 -l hi
```

`009-fourth-trial-half` is in the example because it is the only model here that passes our rule. That is not a recommendation.

## Licence

Our models here use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), because one training set has a share-alike licence. The base model TinyASR uses [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), and so does our code. Data sets keep their own licences.
