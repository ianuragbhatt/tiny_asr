# 009. Fourth trial: repaired labels, then averaging

Date: 2027-01-01. Status: done. The average passes the rule, the run alone does not. The sections up to "What it is compared with" were written before any result.

## Question

Does a run with the repaired labels of [experiment 008](008-label-spelling.md), averaged half and half with the published weights, pass the unchanged [rule of experiment 007](007-first-trial.md#the-rule-for-better)?

## Setup

- Run `009-fourth-trial`: rate 0.0015, as run `b`, and 1,500 steps.
- The same clips as runs `a` to `c`. Only the spelling of the labels differs. MUCS, IndicVoices and SPRING-INX take the text of `train.spelled.jsonl`. AMI is unchanged.
- Mix folder: `training/work/trials/mix-spelled`. The sha256 of its `ids.txt` is the one of experiment 007, `0f3810f2...`. A one-time check found the same pieces in the same order and with the same length. The text differs in 4,550 of 24,358 pieces of MUCS, 9,711 of 32,873 of IndicVoices and 10,579 of 19,367 of SPRING-INX.
- The mix of experiment 007 was made from parts of IndicVoices and SPRING-INX. `train.half2.spelled.jsonl` and `train.part1.spelled.jsonl` are these parts with the text of `train.spelled.jsonl`.
- [average.py](../../training/average.py) makes the average. From run `b` it makes the same file, byte for byte, as the one-time script of experiment 007.

## Command

```sh
cd training
./container.sh .venv/bin/python make_mix.py work/trials/mix-spelled mucs/train.spelled.jsonl=60 indicvoices/train.half2.spelled.jsonl=92 spring/train.part1.spelled.jsonl=60 ami/train.marked.jsonl=38
./trial.sh 009-fourth-trial 0.0015 1500 work/trials/mix-spelled
./container.sh .venv/bin/python average.py work/exp/009-fourth-trial 1500 0.5 work/exp/009-fourth-trial-half/checkpoint-1500.pt
```

Then `export.py` with `all=8`, and `heldout.py run` and `judge`, as in experiment 007.

## Decided before the start

- The rule judges the average: share 0.5 of the new run and 0.5 of the published model. The run alone is judged and reported too, but it does not decide.
- The share stays 0.5. No other share is tried to make it pass.
- The comparison with run `b`, and with the average of `b`, shows what the spelling changes.
- If the average passes, the full training starts right after: 10,000 steps, about 7 hours (estimate). The maintainer approved this. If it does not pass, nothing starts.
- The average of `b` and the published model is not uploaded before this result.

## How strong a pass would be

The average of `b` already passes the rule, and that was seen before this plan. So a pass here is weaker evidence than a first-time pass.

## What it is compared with

From [experiment 007](007-first-trial.md). Change from the published model on the held-out clips, forgiving WER, in points:

| | `b` | Average of `b` and published |
|---|---|---|
| Average of MUCS, IndicVoices, SPRING-INX and AMI | -3.3 | -3.1 |
| FLEURS (1.0 allowed) | +1.7 | +0.1 |

## Result

**The average passes the rule. The run alone does not**, because FLEURS rose by 1.5 points and 1.0 is allowed. Change from the published model on the held-out clips, forgiving WER, in points:

| | Run 009 alone | Run `b` alone | Average of 009 | Average of `b` |
|---|---|---|---|---|
| Average of MUCS, IndicVoices, SPRING-INX and AMI | -3.3 | -3.3 | -2.9 | -3.1 |
| MUCS | -3.6 | -3.5 | -3.5 | -3.5 |
| IndicVoices | -2.7 | -2.9 | -2.2 | -2.4 |
| SPRING-INX | -1.2 | -1.2 | -1.7 | -1.9 |
| AMI | -5.6 | -5.6 | -4.4 | -4.5 |
| FLEURS | +1.5 | +1.7 | -0.2 | +0.1 |
| IndicVoices, joined | -4.5 | -4.4 | -3.5 | -3.6 |
| F1 of `.`, `,`, `?` | 0.97, 0.75, 0.75 | 0.97, 0.74, 0.73 | 0.97, 0.78, 0.73 | 0.98, 0.78, 0.73 |
| Outputs with a digit, IndicVoices (published 91) | 33 | 38 | 72 | 71 |

## What it shows

- The repaired spelling changes little. Against `b`, FLEURS is 0.2 to 0.3 points better, and the other sets are equal or up to 0.2 points worse. No test shows that these small differences are real.
- So sloppy spelling was **not** the main cause of the loss on read Hindi. The averaging is what makes the model pass.
- The validation loss of run 009 ends higher than that of `b`, 0.1156 against 0.1092 (`run.log`). A likely reason, not proven: the dev labels keep the old spelling.
- As written before the start, a pass here is weaker evidence than a first-time pass.

## Public benchmarks

Measured once, for the average only. The run alone was not measured. Word error rate in percent, forgiving / exact, 8 bits, setting `hi` (`bench/public.py score` on `bench/data/runs/009-fourth-trial-half/`). The other two columns are from [experiment 007](007-first-trial.md#public-benchmarks).

**Note, 2027-01-01.** Our models were compared at 8 bits with the published 4-bit file (4 bits for the encoder, 8 for the rest).

| Set | Published | Average of `b` | Average of 009 |
|---|---|---|---|
| MUCS, Hindi with English | 14.9 / 19.4 | 12.1 / 15.1 | 12.5 / 15.6 |
| FLEURS Hindi | 7.5 / 12.2 | 7.8 / 14.2 | 7.8 / 14.3 |
| Common Voice Hindi | 9.1 / 15.3 | 9.1 / 17.3 | 9.1 / 17.5 |
| Kathbath Hindi | 7.1 / 12.6 | 7.0 / 14.2 | 7.0 / 14.4 |

- Against the published model: 2.4 points better on mixed speech, within 0.3 points on read Hindi (forgiving), and worse on exact WER for read Hindi.
- It is not better than the average of `b`: 0.4 points worse on MUCS, and equal on the other sets (forgiving). The repaired labels did not help here.

## Retro

**Expected and happened.** The repaired labels were meant to help with read Hindi. They changed little. The average passes.

**What cost time.** The run took about 1 hour (`run.log`). Nothing else of note.

**The next run changes.** The full training starts, see [experiment 010](010-full-training.md).

## Next step

[The full training](010-full-training.md).
