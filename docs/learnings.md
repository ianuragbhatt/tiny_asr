# What we learned about the model

Tested on 31 December 2026, on an Apple M4 Pro with 24 GB of memory. "WER" is the share of words that are wrong, missed or added. Lower is better. These findings matter for the fine-tune. Tests of the laptop tool are in [laptop/learnings.md](../laptop/learnings.md).

## Goal

Transcribe meetings for a meetings app. People speak Hindi, English and Arabic in the same conversation.

- **Accuracy matters most.** It means the right words are captured. An English word in Hindi or Arabic script is not an error.
- **It must be fast,** so only small models are considered. Larger models were ruled out before any test (see "Models we did not test").

## Decision

Use TinyASR for the text. It is the model that we fine-tune.

- TinyASR made fewer errors than NVIDIA's small speech model on Arabic and on both kinds of mixed speech. Hindi and English were ties.
- TinyASR is smaller and faster.

Look at this again if a recording of real use gives a different result. No test so far used a real conversation.

## TinyASR against NVIDIA Nemotron 3.5 ASR (0.6B)

Both models got the same clips, with the language given.

| Test | Clips | TinyASR | NVIDIA |
|---|---|---|---|
| Hindi, read | 40 | 9.0% | 9.5% |
| English, read | 40 | 8.6% | 8.8% |
| Arabic, read | 40 | 5.2% | 7.2% |
| Hindi mixed with English | 80 | 20.4% | 23.5% |
| Arabic mixed with English | 33 | 34.5% | 41.5% |

- These scores forgive Hindi and Arabic spelling differences. The mixed rows compare words by a rough sound key, so the same word in another script is not an error.
- Without that, the mixed rows are 24.5% against 46.0% (Hindi) and 36.0% against 44.8% (Arabic).
- This does not affect the decision, but it is easier to read: TinyASR kept 76% of the English words in the Hindi clips in English letters. NVIDIA kept 0%, or 4% with automatic language detection.
- The three TinyASR language models total about 97 MB. NVIDIA's model is 1.3 GB.
- The comparison script was a one-off and is not in this repository. Later [public benchmarks](../bench/README.md) use a saved scorer and more clips, so do not compare their numbers with these.

## Hint words

The engine takes a list of words to lean towards (`tinyasr_file_set_context`, `tinyasr_session_set_context`). It needs no training. The [`stt` command](../laptop/README.md) does not use it yet.

Test: 50 Hindi words that the model often got wrong, on 100 FLEURS clips, spelling differences forgiven. The words occur 66 times.

| Score | Hint words right | Wrongly added | WER |
|---|---|---|---|
| No hints | 9 | 0 | 8.9% |
| Default | 21 | 0 | 8.4% |
| 3 | 27 | 7 | 8.3% |
| 5 | 32 | 794 | 44.4% |

- Use the default score. A high score ruins the text.
- Hints fix specific words, such as names. They do not make Hindi better in general.
- This is a best case, because we chose words that the model missed. Some gains may be a preferred spelling.
- Not tested: live mode, Arabic, and English words inside Hindi. A user reports that hints do nothing in Italian ([issue 134](https://github.com/dkaraush/tinyasr/issues/134)).

## Before you fine-tune

Try hint words and score a real meeting too: they may be enough for some uses.

- The [official scripts](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/train/README.md) need Linux and an NVIDIA graphics card. A Mac cannot run them.
- The Hindi checkpoint is rebuilt from the small shipped model, so training needs `--partial-init`.
- The scripts need fixes. See the [open fix](https://huggingface.co/TelegramMessenger/TinyASR/discussions/1) and the list on the [Hinglish model page](https://huggingface.co/Hithere07/vani-tinyasr-en-hi-te-roman).

What other people report (we did not check it):

- [Tamil with English](https://huggingface.co/brightdesk-solutions/tinyasr-tamil-finetune): WER on conversations fell from 61.5% to 29.4%. On FLEURS read speech it rose from 25.7% to 27.8%.
- Hinglish in Latin letters: 139 hours of audio, about $4.50 of rented GPU time. No WER is published.
- Persian: WER halved on its own test set, but the author of TinyASR saw no difference on FLEURS and Common Voice ([issue 20](https://github.com/dkaraush/tinyasr/issues/20)). Judge a fine-tuned model on audio from a different source than its training data.
- [BuilderHelm/TinyASR-Hindi](https://huggingface.co/BuilderHelm/TinyASR-Hindi) is an unmodified copy, not a fine-tuned model.

Open data to look at: [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) and [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices).

The plan and its state are in [fine-tuning/](fine-tuning/README.md).

## Training runs

From the runs on a DGX Spark, [experiment 003](experiments/003-smoke-training.md) and [005](experiments/005-training-setup.md).

- A falling total loss does not prove learning. Watch the main loss, and validate on held-out clips more than once.
- Compare the trained model with the published model on the same clips.
- Judge the average with the published weights too. A run alone can fail on read Hindi while its average passes ([experiments 009](experiments/009-fourth-trial.md), [014](experiments/014-conversation-trials.md) and [015](experiments/015-conversation-full-training.md)).
- Read the first logged step before you say that a run started. A start can fail while files are copied.

## Dropped words

The engine sometimes drops words ([issue 107](https://github.com/dkaraush/tinyasr/issues/107)). Two workarounds are in [`engine.py`](../laptop/src/tiny_asr/engine.py):

- 0.5 s of silence goes before every recording. On clips that start right on speech, missed words fell from 49 to 27 in English and from 68 to 50 in Hindi.
- An empty result is tried once more with beam 1. One very quiet clip needed this.

It can still lose a clause. Remove the workarounds when the issue is fixed, after you run the benchmark again.

## Choices we made

- **We build the official engine and call its C API.** The `tinyasr` package on PyPI is an independent project. When we checked, it was older than the engine's change to one language per run.
- **The engine and both sets of model files are fixed at known versions.** Run the benchmarks before you change one.

## Models we did not test

| Model | Download | Note |
|---|---|---|
| Whisper large-v3 (MLX, 16-bit) | 3.1 GB | covers all three languages |
| Qwen3-ASR 1.7B (MLX, 8-bit) | 2.5 GB | covers all three languages |
| Cohere Transcribe 2.0 (MLX, 8-bit) | 2.6 GB | Arabic and English, no Hindi |
| NVIDIA Nemotron 3.5 Transcribe 30B | 20.4 GB plus 1.7 GB for audio | too large for a Mac with 24 GB |

They may be more accurate. We did not measure that, because the app needs small, fast models.

## Test audio

- [FLEURS](https://huggingface.co/datasets/google/fleurs): people reading sentences. NVIDIA lists it in its training data. The joined conversations are built from it.
- [MUCS Hinglish](https://huggingface.co/datasets/dianavdavidson/mucs-hinglish-blindtest): Hindi with English words, mostly software tutorials in the samples we read.
- [Arabic-English](https://huggingface.co/datasets/MohamedRashad/arabic-english-code-switching): casual Arabic with English words. It reads like Egyptian dialect.

We do not know if either model was trained on the two mixed sets.

## Not tested yet

The next step is one real meeting of 2 to 5 minutes, scored by hand.

- A real conversation, with interruptions and people talking over each other
- Noisy rooms and phone calls
- Gulf and other Arabic dialects
