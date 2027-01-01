# 001. Shipped models on public benchmarks

Date: 2026-12-31. Status: done.

## Question

How many errors do the shipped TinyASR models make on public Hindi, English and mixed speech?

## Setup

A DGX Spark. Engine commit `c2e03f2`, model revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. Sets and versions are in [bench/README.md](../../bench/README.md).

## Command

```sh
uv run python bench/public.py fetch
uv run python bench/public.py run SET SETTING    # once for each row of the score table
uv run python bench/public.py score
```

## Result

The full table is in [bench/README.md](../../bench/README.md#scores). Forgiving WER:

- Mixed Hindi and English (`mucs`) with the Hindi model: 14.9%. English words 14.0%, Hindi words 11.4%.
- Hindi sets with the Hindi model: 7.1% to 9.1%.
- English (`fleurs-en`): 6.8% with the English model, 14.0% with the Hindi model.
- The English model on mixed speech: 71.7%. It returned nothing for 812 of 4,026 clips.
- With the Hindi model, 117 of the 4,026 `mucs` clips give no text. They are 1.0 to 10.0 s long (median 4.0 s), and 38 of them are also empty with `en`. These are the rows with an empty `output` in `bench/data/runs/mucs.hi.jsonl` and `mucs.en.jsonl`. The cause is not known.
- Language detection (`hi,en,ar`) costs 0.3 to 2.1 points against `hi` on the Hindi and mixed sets.

## What went wrong

- The first Common Voice run failed, because its clips are 32 and 48 kHz. `transcribe` in `bench/public.py` now resamples them.
- The first version of `like_reference` in `bench/score.py` joined words of different scripts and made scores worse. It is fixed, and `test_words_of_different_scripts_are_not_joined` covers it.
- An earlier test on 80 MUCS clips gave 20.4% mixed WER (see [learnings.md](../learnings.md)). Its script was not saved. It used another scoring method, so do not compare it with 14.9%.

## Lesson

Keep the scorer in the repository, and save each output, so that a score can be made again.

## Next step

A new model must beat these baselines. Score Vaani after its terms are accepted.

**2027-01-01:** Vaani is scored. The published Hindi model gets 13.9% forgiving and 22.3% exact WER on `vaani-hi`, see [the benchmark page](../../bench/README.md#scores).
