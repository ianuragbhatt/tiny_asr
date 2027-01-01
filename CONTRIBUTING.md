# Contributing

This repository is about fine-tuning and measuring TinyASR for Hindi and Hindi-English conversations, meetings included. `laptop/` only serves trying a model on a laptop.

## Set up

See [README.md](README.md#start). `./setup.sh` builds the engine and installs the Python packages with `uv`.

## Checks

Run these before you send a change. On each pull request and each push to `main`, GitHub Actions runs both ruff commands and `tests/test_score.py`. The other tests need the built engine, so run them yourself.

```sh
uv run ruff check
uv run ruff format --check
uv run pytest
```

The tests with speech in `laptop/tests/test_stt.py` use the macOS `say` command. They skip on other computers.

## Where new things go

| New thing | Place |
|---|---|
| Training script, patch or check | `training/`, with its row in `training/README.md` |
| Benchmark or scorer | `bench/`, with its section in `bench/README.md` |
| Test of a scorer or of data preparation | `tests/` |
| Experiment or training run | `docs/experiments/NNN-name.md` |
| Fine-tuning plan and decisions | `docs/fine-tuning/plan.md` |
| Lesson that matters for the fine-tune | `docs/learnings.md` |
| Laptop tool code | `laptop/src/tiny_asr/` |
| Test of the laptop tool | `laptop/tests/` |
| Example program | `laptop/examples/` |
| Lesson or test result of the laptop tool | `laptop/learnings.md` |
| Any new documentation page | Add one line to `docs/README.md` |

Keep each fact in one place and link to it.

## Add a benchmark

1. Add the set to `SOURCES` in `bench/public.py`, with a fixed version.
2. If its files have another layout, extend `clips()`.
3. Run `fetch`, `run SET SETTING` and `score`.
4. Add the set, its licence, its version and its scores to [bench/README.md](bench/README.md).

## Record an experiment

Copy the template in [docs/experiments/README.md](docs/experiments/README.md) and add a row to its table. Record failures too.

## Rules

- **No test clip goes into training data.**
- Put a command or a file beside each number.
- Keep each file under 20,000 bytes. Split it before it grows past that.
- Keep audio, models, logs and build output out of Git.
- Pin the version of each download.
- Do not add personal details, computer names or local paths.

## Licence

The code uses the [Apache License 2.0](LICENSE). Your contributions come under the same licence. Published models use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Data sets keep their own licences: see [the licence section](README.md#licence).
