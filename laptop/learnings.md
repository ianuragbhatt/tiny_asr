# What we learned about the laptop tool

Tested on 31 December 2026, on an Apple M4 Pro with 24 GB of memory. "WER" is the share of words that are wrong, missed or added. Lower is better. Why we use TinyASR, and what else matters for the fine-tune, is in [docs/learnings.md](../docs/learnings.md).

## Which command to use

| Situation | Command |
|---|---|
| Hindi, English and Arabic in one conversation | `stt mic` or `stt file talk.mp3` |
| Several people | add `--speakers` |
| One language, or Hindi with some English words | `-l hi` |
| Mostly Arabic with some English words | `-l ar` |

Name the language when you know it. On the mixed Arabic clips, WER was 34.5% with `-l ar` and 38.1% with detection.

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

## Speakers

We use NVIDIA Nemotron 3 Diarization for the speakers.

- 16 conversations of 4 people: the tool found 4 speakers every time.
- On 8 of them, all speech went to the right person. On 8 harder ones, it was 96% for files and 94% live. Only the first 8 are in `bench/speakers.py`.
- 75 clips of one person: one speaker every time.
- NVIDIA's demo with 8 computer voices: 6 found.
- When voices overlap, only the clearest one is written.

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
- **A Swift app does not need Python.** [`examples/swift`](examples/swift) links the engine as a static library. On short computer-voice clips, three models and the language detector loaded in 0.24 s and peak memory was 249 MB.
- **Check the platform first.** The TinyASR engine supports mobile, desktop and browser. The speaker model here is the MLX version, which needs Apple Silicon. Other versions exist (ONNX, Core ML, GGUF), and we have not tried them.
- **Licenses.** TinyASR is Apache 2.0. The model card of Nemotron 3 Diarization allows commercial use.

## Not tested yet

- Accuracy on the microphone. It works, but nobody has scored it.
