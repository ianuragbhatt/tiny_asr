# tiny-asr

Speech to text on your Mac's command line, with Telegram's [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) models. Audio never leaves the computer. By default it follows a conversation that moves between Hindi, English and Arabic.

## Set up

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), Rust (`cargo`) and `ffmpeg`.

```sh
./setup.sh
```

The script downloads the engine source at a fixed commit, builds it, and installs the Python packages. The first run of each language downloads its model (about 30 to 38 MB).

## Use

```sh
uv run stt file talk.mp3               # Hindi, English and Arabic, detected at each pause
uv run stt mic                         # the same, live from the microphone; Ctrl+C stops
uv run stt file talk.mp3 --speakers    # also say who speaks: Speaker 1, Speaker 2, up to eight
uv run stt mic --speakers              # the same, live; text comes about a second later
uv run stt file talk.mp3 -l hi         # one language: fewer errors when you know it
uv run stt mic -l en                   # one language live, with a draft while you speak
uv run stt file talk.mp3 --json        # words with start and end times
uv run stt langs                       # every language you can pass to -l
```

Text goes to stdout. Progress and speed go to stderr, so `uv run stt file talk.mp3 > talk.txt` saves only the text.

## How a mixed conversation works

The engine takes one language per run. So the tool:

1. cuts the speech at pauses of 0.3 seconds or more (Silero VAD);
2. detects the language of each piece among the ones you listed (tinylid);
3. sends each piece to that language's model.

A change of language with no pause stays in one piece, and one model hears both. With `--speakers`, a change of speaker also cuts the piece, so quick hand-overs between people work better. The Hindi model can still write English words inside a Hindi sentence.

## Who is speaking

`--speakers` uses NVIDIA's [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) in its [MLX version](https://huggingface.co/mlx-community/Nemotron-3-Diarization) for Apple Silicon (199 MB, downloaded on first use). It numbers voices in the order they first speak. It does not know names, and numbers start again for each file or live run. When people talk at the same time, only the clearest voice is written.

## Check the accuracy

```sh
uv run python bench/fleurs.py single hi            # also en, ar
uv run python bench/fleurs.py conversation 0.5     # turns 0.5 seconds apart
uv run python bench/speakers.py                    # who is speaking; add "live" for the microphone settings
uv run python bench/fleurs.py turns                # language detection on short turns
uv run pytest
```

The benchmark downloads about 190 MB of human recordings (FLEURS) on its first run.

## What we learned

[docs/learnings.md](docs/learnings.md) has the test results, why we chose these models, and what is not tested yet.

## Where things are

- `src/tiny_asr/engine.py` calls the engine's C API.
- `src/tiny_asr/conversation.py` cuts speech and picks languages. `PAUSE` and `UNSURE` are the two settings to tune.
- `src/tiny_asr/speakers.py` tells speakers apart.
- `src/tiny_asr/models.py` maps languages to model files, at a fixed revision.
- `src/tiny_asr/audio.py` reads files and the microphone.
- `src/tiny_asr/cli.py` is the `stt` command.
- `examples/swift/run.sh` calls the engine from a Swift program.
