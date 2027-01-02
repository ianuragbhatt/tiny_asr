# 012. Two trials with Vaani

Date: 2027-01-02. Status: started, no result yet. This page was written before any result.

## Question

Does Vaani (one speaker who describes pictures) help on real conversation, and at what share of the data?

## Setup

- Two runs of 1,500 steps at rate 0.0015, from the published weights, one on each DGX Spark.
- The four sets, files and hours of [experiment 009](009-fourth-trial.md), plus Vaani. The comparison is experiment 009, which is the same run without Vaani.
- The steps are equal, so more Vaani means less of the other sets.

| Run | Vaani share of the hours | Vaani hours | Mix folder |
|---|---|---|---|
| `012-vaani-trial-a` | 20% | 62.5 | `work/trials/mix-vaani-a` |
| `012-vaani-trial-b` | 40% | 167 | `work/trials/mix-vaani-b` |

## The Vaani clips

[drop_early.py](../../training/drop_early.py) ([test](../../tests/test_drop_early.py)) leaves out clips whose label stops before the speech does. It writes `train.complete.jsonl`.

| | Clips | Hours |
|---|---|---|
| Kept | 559,944 | 829.94 |
| Dropped: the label stops early | 64,901 | 106.36 |
| Dropped: speech that is not in the text | 821 | 1.71 |

## Command

The first line runs in the main folder.

```sh
uv run --no-sync python training/drop_early.py training/work/prepared/vaani/train.spelled.jsonl
cd training
./container.sh .venv/bin/python make_mix.py work/trials/mix-vaani-a mucs/train.spelled.jsonl=60 indicvoices/train.half2.spelled.jsonl=92 spring/train.part1.spelled.jsonl=60 ami/train.marked.jsonl=38 vaani/train.complete.jsonl=62.5
./trial.sh 012-vaani-trial-a 0.0015 1500 work/trials/mix-vaani-a
```

Run `b` uses `mix-vaani-b` and `vaani/train.complete.jsonl=167`. Then `average.py` with share 0.5, `export.py` with `all=8`, `heldout.py run` and `judge`, and `kinds.py`.

## Decided before the start

These rules do not change after a result.

1. The rule judges the average: share 0.5 with the published weights, step 1,500, 8 bits. The run alone is only reported.
2. It must pass the unchanged [rule of experiment 007](007-first-trial.md#the-rule-for-better).
3. The conversation score is the plain mean of two forgiving rates: IndicVoices conversation (358 clips, 22 speakers) and SPRING-INX conversation (370 clips, 10 speakers), on clips kept for both models. It must be at least 0.5 points lower than that of the average of 009. The 95% interval is reported and does not decide.
4. No held-out set may be more than 1.0 point worse than with the average of 009.
5. If both runs pass, the one with the lower conversation score gives the Vaani share of the full training.
6. If none passes, the work stops and the maintainer decides.
7. The full training, if it starts: 10,000 steps on both computers, all usable clips, the share of the better trial. Its average must pass the rule of experiment 007, have a conversation score at least 0.5 points lower than that of the average of 010, and be no more than 1.0 point worse on any held-out set. Otherwise `010-full-training-half` stays the best model.

For the record, the forgiving rates on the two conversation groups:

| | IndicVoices conversation | SPRING-INX conversation |
|---|---|---|
| Average of 009 | 18.9% | 30.6% |
| Average of 010 | 16.6% | 28.8% |

## After the trials

The maintainer approved, on 2027-01-02: the full training right after, only if a trial passes. After that, quantization-aware training for a 4-bit file, on the best model by then.

## Limits

- 0.5 points is small beside the noise of 32 speakers.
- That the SPRING-INX file letters mean conversation is our reading.
- The Vaani benchmark does not decide anything, because pictures are shared with the training data.

## Result

None yet.
