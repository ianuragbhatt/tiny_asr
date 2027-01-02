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

The mixes, made before the start. Hours include pauses.

| Run | Clips | Vaani clips | Vaani hours, share | sha256 of `ids.txt` |
|---|---|---|---|---|
| a | 178,699 | 42,309 | 62.9, 20.2% | `6167ebb00a3c00218ed57beec6859ac90af242e60cd6877f8f24aaef027513b0` |
| b | 249,298 | 112,908 | 168.7, 40.4% | `df4b96bed452dc20c791f55dbc7d9996066e94d1a8d1fadf843e22c4c1a52566` |

The other sets are the same in both: MUCS 60.8, IndicVoices 92.8, SPRING-INX 56.0 and AMI 39.1 hours. Their clips are exactly those of the mix of experiment 009 (compared by sorted ids).

The runs started on 2027-01-02 at about 11:11. The first validation loss is 0.1575 in both. It is not comparable with the 0.1645 of experiment 009, because the validation clips now include Vaani.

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

Run `b` uses `mix-vaani-b` and `vaani/train.complete.jsonl=167`. Then `average.py` with share 0.5, `export.py` with `all=8`, `heldout.py run` and `judge`, and `kinds.py`. [against.py](../../training/checks/against.py) checks rules 3 and 4 below:

```sh
uv run --no-sync python training/checks/against.py 009-fourth-trial-half-8bit 012-vaani-trial-a-half-8bit 012-vaani-trial-b-half-8bit
```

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

- 0.5 points is small beside the noise of 32 speakers. Two earlier runs that differ only in the spelling of the labels are 0.43 points apart on the conversation score (`against.py 009-fourth-trial-half-8bit blend-b-0.5`, run before any result of this page). So a pass just above 0.5 is weak evidence. The limit stays as it is.
- That the SPRING-INX file letters mean conversation is our reading.
- The Vaani benchmark does not decide anything, because pictures are shared with the training data.

## Result

None yet.
