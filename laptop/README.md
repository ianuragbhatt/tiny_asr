# Try a model on your laptop

The `stt` command turns speech into text with the TinyASR models, on your own computer. Audio never leaves it. By default it follows a conversation that moves between Hindi, English and Arabic.

This folder is the side part of the project. The main work is the [fine-tune](../README.md). Run the commands on this page from the root of the repository.

## Set up

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), Rust (`cargo`) and `ffmpeg`.

```sh
./setup.sh
```

The script downloads the engine source at a fixed commit, builds it, and installs the Python packages. The first run of each language downloads its model (about 30 to 38 MB).

On Linux, `setup.sh`, the benchmarks and `stt file -l hi` ran on a DGX Spark. `stt file` needs `ffmpeg`, which the DGX Spark does not have on its own. The microphone was not tried there. The microphone needs PortAudio. `--speakers` needs Apple Silicon.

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

## Test the fine-tuned model

The [model page](https://huggingface.co/ianuragbhatt/tiny-asr-hindi-english#how-to-use) names the recommended fine-tuned model and shows how to download it.

Put the file `hi-mr-ur.tzf.gz` of a model in a folder. Name that folder in the environment variable `TINYASR_MODELS`:

```sh
TINYASR_MODELS=path/to/folder uv run stt file talk.mp3 -l hi
```

The tool then uses that file in place of the published Hindi model. To compare, run the same command without the variable. A few clips are not a score: for that, use the [benchmarks](../bench/README.md).

## How a mixed conversation works

The engine takes one language per run. So the tool:

1. cuts the speech at pauses of 0.3 seconds or more (Silero VAD);
2. detects the language of each piece among the ones you listed (tinylid);
3. sends each piece to that language's model.

A change of language with no pause stays in one piece, and one model hears both. With `--speakers`, a change of speaker also cuts the piece, so quick hand-overs between people work better. The Hindi model can still write English words inside a Hindi sentence.

## Who is speaking

`--speakers` uses NVIDIA's [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) in its [MLX version](https://huggingface.co/mlx-community/Nemotron-3-Diarization) for Apple Silicon (199 MB, downloaded on first use). It numbers voices in the order they first speak. It does not know names, and numbers start again for each file or live run. When people talk at the same time, only the clearest voice is written.

## Check the tool

```sh
uv run python bench/fleurs.py single hi            # small check; also en, ar
uv run python bench/fleurs.py conversation 0.5     # turns 0.5 seconds apart
uv run python bench/fleurs.py turns                # language detection on short turns
uv run python bench/speakers.py                    # who is speaking; add "live" for the microphone settings
uv run pytest
```

The results and the limits of the tool are in [learnings.md](learnings.md).

## Files

| Path | What it holds |
|---|---|
| `src/tiny_asr/` | The `stt` tool. The benchmarks use it too |
| `tests/` | Tests of the tool |
| `examples/swift/` | Calls the engine from a Swift program (`run.sh`) |
| `learnings.md` | What the tests of the tool showed |

In `src/tiny_asr/`:

- `engine.py` calls the engine's C API.
- `conversation.py` cuts speech and picks languages. `PAUSE` and `UNSURE` are the two settings to tune.
- `speakers.py` tells speakers apart.
- `models.py` maps languages to model files, at a fixed revision.
- `audio.py` reads files and the microphone.
- `cli.py` is the `stt` command.
