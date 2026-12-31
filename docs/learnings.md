# What we learned

Tested on 31 December 2026, on an Apple M4 Pro with 24 GB of memory. "WER" is the share of words that are wrong, missed or added. Lower is better.

## Goal

Transcribe meetings for a meetings app. People speak Hindi, English and Arabic in the same conversation.

- **Accuracy matters most.** It means the right words are captured. An English word in Hindi or Arabic script is not an error.
- **It must be fast,** so only small models are considered. Larger models were ruled out before any test (see "Models we did not test").

## Decision

Use TinyASR for the text and NVIDIA Nemotron 3 Diarization for the speakers.

- TinyASR made fewer errors than NVIDIA's small speech model on Arabic and on both kinds of mixed speech. Hindi and English were ties.
- TinyASR is smaller and faster.

Look at this again if a recording of real use gives a different result. No test so far used a real conversation.

## Which command to use

| Situation | Command |
|---|---|
| Hindi, English and Arabic in one conversation | `stt mic` or `stt file talk.mp3` |
| Several people | add `--speakers` |
| One language, or Hindi with some English words | `-l hi` |
| Mostly Arabic with some English words | `-l ar` |

Name the language when you know it. On the mixed Arabic clips, WER was 34.5% with `-l ar` and 38.1% with detection.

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

## TinyASR alone

| Language | Clips | Our WER | Published WER |
|---|---|---|---|
| Arabic | 106 | 4.6% | 5.0% |
| Hindi | 100 | 10.6% | 10.4% |
| English | 147 | 9.7% | 7.8% |

Our clips and text clean-up differ from the publisher's. Some English references lack words that the speaker says, which adds false errors.

## Conversations that change language

150 clips joined into conversations. The same clips one by one, with the language given, score 9.1%.

| Silence between turns | WER | WER with `--speakers` |
|---|---|---|
| 0.5 s | 10.7% | 11.3% |
| 0.3 s | 15.2% | not measured |
| 0.2 s | 31.9% | 14.5% |

- **The detector's score is not a confidence.** Many right answers score low. A cutoff of 0.7 replaced right answers with the previous language. The cutoff is now 0.1 (`UNSURE`).
- **Join neighbours in the same language before transcribing a file.** Separate pieces scored about 2 points worse.
- **Fast hand-overs fail because two languages land in one piece.** Cutting at speaker changes fixes most of it.
- The settings were tuned on these clips, so expect somewhat worse results on other audio.

## Dropped words

The engine sometimes drops words ([issue 107](https://github.com/dkaraush/tinyasr/issues/107)). Two workarounds are in `engine.py`:

- 0.5 s of silence goes before every recording. On clips that start right on speech, missed words fell from 49 to 27 in English and from 68 to 50 in Hindi.
- An empty result is tried once more with beam 1. One very quiet clip needed this.

It can still lose a clause. Remove the workarounds when the issue is fixed, after you run the benchmark again.

## Speakers

- 16 conversations of 4 people: the tool found 4 speakers every time.
- On 8 of them, all speech went to the right person. On 8 harder ones, it was 96% for files and 94% live. Only the first 8 are in `bench/speakers.py`.
- 75 clips of one person: one speaker every time.
- NVIDIA's demo with 8 computer voices: 6 found.
- When voices overlap, only the clearest one is written.

## Hint words

The engine takes a list of words to lean towards (`tinyasr_file_set_context`, `tinyasr_session_set_context`). It needs no training. The `stt` command does not use it yet.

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

## Fine-tuning

A Hindi and English fine-tune is planned. Training steps have run on a DGX Spark with tiny data. There is no fine-tuned model yet. See [fine-tuning/](fine-tuning/README.md).

Try hint words and score a real meeting too: they may be enough for some uses.

- The [official scripts](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/train/README.md) need Linux and an NVIDIA graphics card. This Mac cannot run them.
- The Hindi checkpoint is rebuilt from the small shipped model, so training needs `--partial-init`.
- The scripts need fixes. See the [open fix](https://huggingface.co/TelegramMessenger/TinyASR/discussions/1) and the list on the [Hinglish model page](https://huggingface.co/Hithere07/vani-tinyasr-en-hi-te-roman).

What other people report (we did not check it):

- [Tamil with English](https://huggingface.co/brightdesk-solutions/tinyasr-tamil-finetune): WER on conversations fell from 61.5% to 29.4%. On FLEURS read speech it rose from 25.7% to 27.8%.
- Hinglish in Latin letters: 139 hours of audio, about $4.50 of rented GPU time. No WER is published.
- Persian: WER halved on its own test set, but the author of TinyASR saw no difference on FLEURS and Common Voice ([issue 20](https://github.com/dkaraush/tinyasr/issues/20)). Judge a fine-tuned model on audio from a different source than its training data.
- [BuilderHelm/TinyASR-Hindi](https://huggingface.co/BuilderHelm/TinyASR-Hindi) is an unmodified copy, not a fine-tuned model.

Open data to look at: [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani) and [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices).

## Models we did not test

| Model | Download | Note |
|---|---|---|
| Whisper large-v3 (MLX, 16-bit) | 3.1 GB | covers all three languages |
| Qwen3-ASR 1.7B (MLX, 8-bit) | 2.5 GB | covers all three languages |
| Cohere Transcribe 2.0 (MLX, 8-bit) | 2.6 GB | Arabic and English, no Hindi |
| NVIDIA Nemotron 3.5 Transcribe 30B | 20.4 GB plus 1.7 GB for audio | too large for a Mac with 24 GB |

They may be more accurate. We did not measure that, because the app needs small, fast models.

## Speed and memory

For a 10-minute file:

| Mode | Time | Peak memory |
|---|---|---|
| One language | 4.3 s | not measured |
| Three languages | 8.4 to 8.7 s | about 830 MB |
| Three languages with speakers | 9.0 s | about 2.3 GB |

Smaller audio chunks did not lower the memory use.

## For the meetings app

- **Live text comes at each pause.** With `--speakers` it comes about one second later.
- **Memory is the main cost of speakers.** An option is live text without speakers, then speakers after the meeting.
- **Let people choose the main language of the meeting.** This helps most for Arabic.
- **A Swift app does not need Python.** `examples/swift` links the engine as a static library. On short computer-voice clips, three models and the language detector loaded in 0.24 s and peak memory was 249 MB.
- **Check the platform first.** The TinyASR engine supports mobile, desktop and browser. The speaker model here is the MLX version, which needs Apple Silicon. Other versions exist (ONNX, Core ML, GGUF), and we have not tried them.
- **Licenses.** TinyASR is Apache 2.0. The model card of Nemotron 3 Diarization allows commercial use.

## Choices we made

- **We build the official engine and call its C API.** The `tinyasr` package on PyPI is an independent project. When we checked, it was older than the engine's change to one language per run.
- **The engine and both sets of model files are fixed at known versions.** Run the benchmarks before you change one.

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
- Accuracy on the microphone. It works, but nobody has scored it.
