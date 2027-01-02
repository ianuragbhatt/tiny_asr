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

# TinyASR for Hindi and Hindi-English conversations, meetings included

**`015-conversation-full-half` is recommended for Hindi and Hindi-English conversation.** All other models here are experimental. For read Hindi, or one person who speaks alone, consider the earlier recommended model, `010-full-training-half`: it is slightly better there.

Against the published model, forgiving WER (full table in [Scores](#scores)):

- Mixed speech (MUCS): 11.2% against 14.9%.
- Spontaneous Hindi (Vaani): 11.8% against 13.9%.
- Read Hindi (three sets): 7.3% to 9.5%, against 7.1% to 9.1%.
- Weak points: exact WER on read Hindi is 2.2 to 3.3 points worse, and slightly worse on Vaani. It writes fewer numbers as digits on most of our held-out sets. It has no test on private real recordings.
- Smaller file: `016-four-bit-conversation` is about 32 MB, against about 56 MB. It is experimental, see [The small file](#the-small-file).

These models come from thirteen fine-tuning runs of [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) for Hindi and mixed Hindi-English speech. Fourteen models pass our rule for "better than the published model", see [Files](#files). The planned model of the first long run is `010-full-training-half`, the average of that run and the published weights.

In short: the fine-tuned runs are better on Hindi-English software tutorials and worse on read Hindi. An averaged model keeps most of the gain and loses little on read Hindi.

Code, plan and experiment log: [github.com/ianuragbhatt/tiny_asr](https://github.com/ianuragbhatt/tiny_asr). The full record is in [experiment 007](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/007-first-trial.md) (runs `a`, `b`, `c`), [experiment 009](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/009-fourth-trial.md) (the fourth run), [experiment 010](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/010-full-training.md) (the long run), [experiment 012](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/012-vaani-trials.md) (the two trials with Vaani), [experiment 014](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/014-conversation-trials.md) (the two trials with more conversation), [experiment 015](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/015-conversation-full-training.md) (the full training with more conversation), [experiment 013](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/013-four-bit-training.md) (the two runs for a 4-bit file) and [experiment 016](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/016-four-bit-conversation.md) (the 4-bit file of the recommended model).

## Files

| Folder | What it is | Passes our rule | Status | Model file: bits, MB |
|---|---|---|---|---|
| `007-first-trial-a` | Run, highest learning rate 0.0045 | No | Experimental | 8, 57.2 |
| `007-first-trial-b` | Run, rate 0.0015 | No | Experimental | 8, 55.8 |
| `007-first-trial-c` | Run, rate 0.0005 | No | Experimental | 8, 54.0 |
| `009-fourth-trial` | Run, rate 0.0015, labels with repaired spelling | No | Experimental | 8, 55.7 |
| `009-fourth-trial-half` | Half `009-fourth-trial`, half the published weights | Yes | Experimental | 8, 54.5 |
| `010-full-training` | Long run, 10,000 steps. Not the planned model | Yes | Experimental | 8, 57.2 |
| `010-full-training-half` | Half `010-full-training`, half the published weights. The planned model | Yes | Experimental. The earlier recommended model | 8, 56.3 |
| `012-vaani-trial-a` | Run with 20% Vaani | Yes | Experimental | 8, 55.7 |
| `012-vaani-trial-a-half` | Half `012-vaani-trial-a`, half the published weights | Yes | Experimental | 8, 54.5 |
| `012-vaani-trial-b` | Run with 40% Vaani | Yes | Experimental | 8, 55.7 |
| `012-vaani-trial-b-half` | Half `012-vaani-trial-b`, half the published weights | Yes | Experimental | 8, 54.5 |
| `013-four-bit-a` | From `010-full-training-half`, trained for 4 bits, rate 0.0005 | Yes | Experimental | 4 and 8, 31.8 |
| `013-four-bit-b` | The same, rate 0.0015. The earlier small file | Yes | Experimental | 4 and 8, 31.8 |
| `014-conversation-trial-a` | Run with 40% conversation | Yes | Experimental | 8, 55.7 |
| `014-conversation-trial-a-half` | Half `014-conversation-trial-a`, half the published weights | Yes | Experimental | 8, 54.5 |
| `014-conversation-trial-b` | Run with 60% conversation | No | Experimental | 8, 55.8 |
| `014-conversation-trial-b-half` | Half `014-conversation-trial-b`, half the published weights | Yes | Experimental | 8, 54.5 |
| `015-conversation-full` | Long run with more conversation, 10,000 steps | No | Experimental | 8, 57.2 |
| `015-conversation-full-half` | Half `015-conversation-full`, half the published weights | Yes | Recommended for Hindi and Hindi-English conversation | 8, 56.4 |
| `016-four-bit-conversation` | From `015-conversation-full-half`, trained for 4 bits. The small file | Yes | Experimental | 4 and 8, 31.8 |

The two `014` averages do better on our conversation clips than `009-fourth-trial-half`, and worse on our MUCS clips. The four `014` models were not measured on the public benchmarks below.

The four `012` models did not improve conversation over `009-fourth-trial-half`. They were not measured on the public benchmarks below. They trained on Vaani data, so the Vaani benchmark is less independent for them.

Each folder has:

- `hi-mr-ur.tzf.gz`: the small model for the TinyASR engine. "8" is 8 bits, 54 to 57 MB. "4 and 8" is 4 bits for the encoder and 8 for the rest, as in the published file, about 32 MB (30.3 MiB).
- `checkpoint-1500.pt`, or `checkpoint-10000.pt` for the two long runs: the weights and settings without the optimizer. A run cannot resume from it.
- `run.log`: the training log. In a `-half` folder it is the log of the run that was averaged.

## Scores

Word error rate in percent, forgiving / exact. Lower is better. All with the setting `hi`. Our models in this table are at 8 bits. "Published" is the shipped Hindi model `hi-mr-ur` before fine-tuning, with 4 bits for the encoder and 8 bits for the rest. "Forgiving" accepts Hindi spelling variants and an English word written in Hindi letters. The data versions and rules are in [the benchmark page](https://github.com/ianuragbhatt/tiny_asr/blob/main/bench/README.md).

| Test set | Published | 009 average | 010 average | 015 average | 010 alone |
|---|---|---|---|---|---|
| MUCS 2021 blind test, Hindi with English | 14.9 / 19.4 | 12.5 / 15.6 | 12.0 / 15.0 | 11.2 / 14.4 | 12.4 / 15.6 |
| FLEURS Hindi, read | 7.5 / 12.2 | 7.8 / 14.3 | 7.9 / 14.4 | 8.0 / 14.4 | 9.1 / 17.6 |
| Common Voice Hindi, read | 9.1 / 15.3 | 9.1 / 17.5 | 9.2 / 18.5 | 9.5 / 18.6 | 11.4 / 23.9 |
| Kathbath Hindi | 7.1 / 12.6 | 7.0 / 14.4 | 6.9 / 15.0 | 7.3 / 15.2 | 8.0 / 17.9 |
| Vaani Hindi, spontaneous (picture descriptions) | 13.9 / 22.3 | 12.2 / 23.1 | 11.8 / 22.8 | 11.8 / 22.9 | not measured |

Vaani is spontaneous speech of one person, not a talk between people. The closest of three human texts counts, so do not compare with the leaderboard of its publisher.

The scores of runs `a`, `b` and `c` are in [experiment 007](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/007-first-trial.md#public-benchmarks). The run `009-fourth-trial` alone was not measured on any of these sets. The first long run adds little on the first four sets: the average of the short run `b` with the published weights scored 12.1 / 15.1 on MUCS and the same within 0.1 points on the three sets of read Hindi (forgiving). That model is not uploaded.

## The small file

`016-four-bit-conversation` is the small file. It was made from `015-conversation-full-half` with quantization-aware training, so that it keeps its gain at 4 bits. "4 bits" here means 4 bits for the encoder and 8 bits for the rest. It is experimental. Forgiving / exact WER in percent:

| Test set | Published, 4 bits | `015-conversation-full-half`, 8 bits | `016-four-bit-conversation`, 4 bits | `013-four-bit-b`, 4 bits (earlier) |
|---|---|---|---|---|
| MUCS | 14.9 / 19.4 | 11.2 / 14.4 | 11.5 / 14.7 | 12.0 / 15.1 |
| Vaani | 13.9 / 22.3 | 11.8 / 22.9 | 12.3 / 23.5 | 12.0 / 23.2 |
| FLEURS Hindi | 7.5 / 12.2 | 8.0 / 14.4 | 8.4 / 15.7 | 7.9 / 15.7 |
| Common Voice Hindi | 9.1 / 15.3 | 9.5 / 18.6 | 9.5 / 20.3 | 9.7 / 20.9 |
| Kathbath Hindi | 7.1 / 12.6 | 7.3 / 15.2 | 7.4 / 16.3 | 7.1 / 16.4 |

Limits of the small file:

- On Vaani it is 0.50 points worse than the 8-bit file. Our limit was 0.5, so it passes by 2 words, and the 95% interval (+0.33 to +0.67) goes beyond the limit. FLEURS loses 0.43 points and MUCS 0.30.
- On our own conversation clips it is weaker than the 8-bit file: 23.0% against 22.1% (forgiving).
- Its exact WER on read Hindi is worse than with the 8-bit file and the published model.
- Against `013-four-bit-b` it is better on conversation (23.0% against 23.9%), MUCS and Common Voice, and worse on FLEURS, Kathbath and Vaani.

See [experiment 016](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/016-four-bit-conversation.md).

## More conversation

`015-conversation-full-half` was trained with more Hindi conversation than `010-full-training-half`. It passes our rules, and the maintainer made it the recommended model on 2027-01-02. Forgiving WER on our own held-out clips:

| Measure | `010-full-training-half` | `015-conversation-full-half` |
|---|---|---|
| Conversation score (two conversation groups) | 22.70% | 22.06% |
| IndicVoices, conversation | 16.6% | 15.5% |
| SPRING-INX, conversation | 28.8% | 28.6% |
| IndicVoices, extempore | 11.4% | 11.9% |
| IndicVoices, read (22 clips) | 6.3% | 9.4% |

- The conversation score is 0.64 points lower (95% interval 0.1 to 1.2). The gain is in IndicVoices conversation. SPRING-INX conversation shows no clear change.
- Extempore Hindi from IndicVoices is 0.42 points worse (95% interval 0.1 to 0.8). Read Hindi from IndicVoices is 3.14 points worse (0.9 to 5.7), on only 22 clips. These intervals are from a one-time calculation.
- On the public sets (see [Scores](#scores)) it is better than `010-full-training-half` on MUCS, and slightly worse on Common Voice and Kathbath. No intervals were calculated there.

- For one person who speaks alone, such as read Hindi, it is slightly worse than `010-full-training-half`.

See [experiment 015](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/015-conversation-full-training.md).

## By kind of speech

Our own held-out clips from the training sources, split by the label of the publisher. Forgiving WER in percent. This was looked at after the results were known.

| Kind | Published | 009 average | 010 average |
|---|---|---|---|
| IndicVoices, conversation | 21.6 | 18.9 | 16.6 |
| IndicVoices, extempore | 14.0 | 12.0 | 11.4 |
| SPRING-INX, conversation (our reading of the file names) | 32.9 | 30.6 | 28.8 |
| SPRING-INX, monologue (our reading of the file names) | 18.4 | 17.0 | 16.6 |
| SPRING-INX, phone calls | 17.8 | 16.4 | 15.9 |

The gain is biggest on conversation. The public sets above hold no set labelled as conversation. Vaani is spontaneous speech, but not conversation. Details: [experiment 010](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/010-full-training.md#held-out-clips-by-kind-of-speech).

## Training data

| Runs | Clips | Hours, with pauses |
|---|---|---|
| The four runs of 1,500 steps | 136,390 | about 249 |
| `010-full-training` | 554,264 | 1,101 |
| `012-vaani-trial-a` | 178,699 | about 312 |
| `012-vaani-trial-b` | 249,298 | about 417 |
| `013-four-bit-a` and `b` | the clips of `009-fourth-trial` | about 249 |
| `014-conversation-trial-a` | 155,469 | about 250 |
| `014-conversation-trial-b` | 168,262 | about 250 |
| `015-conversation-full` | 306,650 | about 464 |
| `016-four-bit-conversation` | a random part of the clips of `015-conversation-full` | part of about 464 |

Half of the clips in the short runs are joined into pieces of 10 to 28 seconds. The fourth run, the long run, the Vaani trials and the conversation trials have repaired spelling in the Hindi labels. In the long run the small sets repeat, so that the shares stay as in the short runs.

| Set | Hours, short runs | Hours, long run | Licence |
|---|---|---|---|
| [IndicVoices Hindi](https://huggingface.co/datasets/ai4bharat/IndicVoices) | 92.8 | 645.3 | CC BY 4.0 |
| [MUCS 2021 Hindi-English](https://www.openslr.org/104/) | 60.8 | 71.1 | CC BY-SA 4.0 |
| [SPRING-INX Hindi](https://asr.iitm.ac.in/dataset) | 56.0 | 313.9 | CC BY 4.0 |
| [AMI, headset part](https://huggingface.co/datasets/edinburghcstr/ami) | 39.1 | 71.0 | CC BY 4.0 |

The two `012` runs used the hours of the short runs, plus [Vaani, Hindi](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part) (CC BY 4.0): 62.9 h in `a` and 168.7 h in `b`.

The `014` runs used 60 h of MUCS, 38 h of AMI and 152 h of IndicVoices and SPRING-INX, with more of it conversation and phone calls.

The `015` run used 71.1 h of MUCS, 130.8 h of IndicVoices, 191.5 h of SPRING-INX and 71.0 h of AMI, with pauses.

The punctuation in the labels was copied from the output of the published model.

## Known limits

- No test on private real recordings, of meetings or everyday talk.
- The MUCS training data and the MUCS test are both Spoken Tutorial recordings. Some short texts occur in both.
- On our own held-out clips, the MUCS gain of `010-full-training-half` is 4.4 points with our choice of clips and 0.6 points on the clips that the published model hears. See [experiment 010](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/010-full-training.md#the-second-condition).
- On public read Hindi, exact WER of `015-conversation-full-half` is 2.2 to 3.3 points worse than the published model.
- The models write fewer numbers as digits. Numbers come out as words more often. This is strongest in `010-full-training`.
- A plain export to 4 bits, without the training for it, keeps about a quarter of the gain on our held-out clips ([experiment 011](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/011-four-bits.md)). For a small file, use `016-four-bit-conversation`, with [its limits](#the-small-file).
- `fleurs-en` and the setting `hi,en,ar` were not measured.
- The forgiving score also accepts a few wrong words. See [experiment 004](https://github.com/ianuragbhatt/tiny_asr/blob/main/docs/experiments/004-baseline-validation.md).

## How to use

Set up [the code repository](https://github.com/ianuragbhatt/tiny_asr/blob/main/laptop/README.md) first. Then download one model and name its folder in `TINYASR_MODELS`:

```sh
hf download ianuragbhatt/tiny-asr-hindi-english 015-conversation-full-half/hi-mr-ur.tzf.gz --local-dir models
TINYASR_MODELS=$PWD/models/015-conversation-full-half uv run stt file talk.mp3 -l hi
```

`015-conversation-full-half` is in the example because it is the recommended model. For the small file, use `016-four-bit-conversation` in both places.

## Licence

Our models here use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), because one training set has a share-alike licence. The base model TinyASR uses [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), and so does our code. Data sets keep their own licences.
