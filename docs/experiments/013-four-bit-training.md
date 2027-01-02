# 013. Training for a 4-bit file

Date: 2027-01-02. Status: done. Run `b` passes, and its 4-bit file is published as experimental. The sections up to "Result" were written before any result.

## Question

Can a short run with quantization-aware training give a 4-bit file of the recommended model (about 32 MB) that loses little against its 8-bit file (56 MB)? [Experiment 011](011-four-bits.md) shows that plain rounding loses too much. The maintainer approved this run on 2027-01-02.

## Setup

- Two runs of 1,500 steps at the same time, one on each DGX Spark, from `010-full-training-half/checkpoint-10000.pt`. They differ only in the rate.

| Run | Highest learning rate | Reason |
|---|---|---|
| `013-four-bit-a` | 0.0005 | The official scripts use 0.35 of the fine-tuning rate for this step (0.105 against 0.30), and ours was 0.0015 |
| `013-four-bit-b` | 0.0015 | The rate of our own runs |

Both rates are a judgement, not a measurement.

- Mix: `work/trials/mix-spelled` of [experiment 009](009-fourth-trial.md), about 250 hours with the same shares. It is a part of the clips that experiment 010 trained on.
- A fifth value, `CHECKPOINT`, of `trial.sh` ([finetune.py](../../training/finetune.py)): each step sees the weights rounded as in the export, the decoder and the joiner do not change, and the rate falls over all steps.
- Fixed on the way: the official rounding divides 0 by 0 in the groups of zeros that the published weights have. The loss was NaN from the first step.

**Test before the start:** 50 steps on the GPU ended with `exit 0`. 799 of 799 tensors loaded, 22 parameters were frozen and the first validation loss was 0.1313. Its 4-bit export works: 30.3 MiB, 31,797,926 bytes.

**Start:** both runs started on 2027-01-02 at about 12:27, from code `add3ab4`. Both have a first validation loss of 0.1313, measured with the rounded weights. The start checkpoint and the code have equal checksums on both computers.

## Command

```sh
cd training
./trial.sh 013-four-bit-a 0.0005 1500 work/trials/mix-spelled work/exp/010-full-training-half/checkpoint-10000.pt
./container.sh .venv/bin/python export.py work/exp/013-four-bit-a/checkpoint-1500.pt work/exp/013-four-bit-a/4bit/hi-mr-ur.tzf.gz
```

Then `heldout.py run` and `judge`. There is no `average.py` step. Run `b` uses rate 0.0015.

## Decided before the start

1. The run with the lower average of the four held-out sets is chosen.
2. The chosen 4-bit file must pass the unchanged [rule of experiment 007](007-first-trial.md#the-rule-for-better).
3. It loses at most 0.5 points against the 8-bit file of `010-full-training-half` on each of the five public sets, as in [experiment 011](011-four-bits.md).
4. The public sets run once, for the chosen file only.
5. If it passes, it is published as a second, smaller, experimental file. If not, only the 8-bit file stays recommended and the result is recorded. To call it recommended needs the maintainer.

## Result

**Run `b` passes every rule, so its 4-bit file is published as a second, smaller, experimental file** (folder `013-four-bit-b`). `010-full-training-half` stays the only recommended model. Run `a` is uploaded too, as the other finished run.

Both runs ended with `exit 0` after 56 minutes. Validation loss went from 0.1313 to 0.1200 in run `a` (best 0.1157), and to 0.1132 in run `b`. The 4-bit file is 30.3 MiB, against 53.7 MiB for the 8-bit file.

### Rule 1: which run

Held-out clips, forgiving WER (`heldout.py judge`). The 8-bit row is from [experiment 010](010-full-training.md):

| Model | Bits | Average of the four sets | Change from published (95% interval) | FLEURS change |
|---|---|---|---|---|
| Run `a` | 4 | 15.2% | -3.5 (-4.2 to -2.9) | +0.3 |
| Run `b` | 4 | **15.0%** | -3.6 (-4.3 to -3.0) | +0.5 |
| `010-full-training-half`, plain rounding | 4 | 17.1% | -1.1 (-1.5 to -0.7) | +0.7 |
| `010-full-training-half` | 8 | 14.6% | -4.0 (-4.7 to -3.4) | 0.0 |

Run `b` has the lower average, so it is chosen.

### Rule 2: the rule of experiment 007

Run `b` passes every item. The average falls by 3.6 points, and the worst set is FLEURS with +0.5.

### Rule 3: at most 0.5 points lost on each public set

Forgiving WER of run `b` at 4 bits against `010-full-training-half` at 8 bits, not rounded, with 95% intervals over clips:

| Set | 8 bits | 4 bits | Loss in points |
|---|---|---|---|
| MUCS | 11.97% | 11.97% | -0.01 (-0.31 to +0.28) |
| FLEURS | 7.88% | 7.87% | -0.01 (-0.33 to +0.30) |
| Common Voice | 9.18% | 9.66% | +0.47 (+0.17 to +0.80) |
| Kathbath | 6.91% | 7.14% | +0.23 (+0.03 to +0.44) |
| Vaani | 11.82% | 12.02% | +0.21 (+0.05 to +0.35) |

All are within 0.5, so the rule passes. **Common Voice passes only by 4 words:** it has 78 more errors, and 82 were allowed of 16,550 words. Its interval goes beyond 0.5.

### Public benchmarks

Forgiving / exact WER in percent, setting `hi`:

| Set | Published, 4 bits | 010 average, 8 bits | Run `b`, 4 bits |
|---|---|---|---|
| MUCS | 14.9 / 19.4 | 12.0 / 15.0 | 12.0 / 15.1 |
| Vaani | 13.9 / 22.3 | 11.8 / 22.8 | 12.0 / 23.2 |
| FLEURS | 7.5 / 12.2 | 7.9 / 14.4 | 7.9 / 15.7 |
| Common Voice | 9.1 / 15.3 | 9.2 / 18.5 | 9.7 / 20.9 |
| Kathbath | 7.1 / 12.6 | 6.9 / 15.0 | 7.1 / 16.4 |

### For the record, not part of the rules

- On conversation, run `b` is weaker than the 8-bit file: a conversation score of 23.91% against 22.70% (+1.21, +0.6 to +1.9). With plain rounding to 4 bits it was 26.18% (`against.py`).
- Exact WER on read Hindi is worse than with both other files. On Common Voice it is 20.9%, against 18.5% at 8 bits and 15.3% published.

## What it shows

Quantization-aware training keeps most of the gain at 4 bits, where plain rounding did not. The small file is not as good as the 8-bit file: it loses on conversation and on exact WER for read Hindi.

## Retro

**Expected and happened.** We expected a 4-bit file that loses little. Run `b` gives one, with a narrow pass on Common Voice.

**What cost time.** Each run took 56 minutes.

**The next run changes.** Not decided.

## Next step

The small file is experimental. To call it recommended needs the maintainer. A larger share of the conversation that we already have is [proposed, not approved](../fine-tuning/plan.md#next-steps).
