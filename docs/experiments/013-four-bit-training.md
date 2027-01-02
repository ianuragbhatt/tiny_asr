# 013. Training for a 4-bit file

Date: 2027-01-02. Status: started, no result yet. This page was written before any result.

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

None yet.
