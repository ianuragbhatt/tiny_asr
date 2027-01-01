# 010. Full training

Date: 2027-01-01. Status: planned. No result yet. This page was written before the start.

## Question

Does a long run on all usable clips, averaged half and half with the published weights, beat the average of [experiment 009](009-fourth-trial.md) and pass the unchanged [rule](007-first-trial.md#the-rule-for-better)?

## Setup

- Run `010-full-training`: 10,000 steps, rate 0.0015, 600 s of audio for each step.
- Data: all usable clips, with the repaired labels of [experiment 008](008-label-spelling.md). 554,264 clips, 1,101 hours with pauses. The sha256 of `training/work/trials/mix-full/ids.txt` is `b70ead5f24be9b67fe975c38cbf5d02cc78a1c3f4f1c03a365c844d218503ff9`.
- The shares of the sets are the same as in the trials, so the small sets repeat.

| Set | Hours, with pauses |
|---|---|
| MUCS | 71.1 |
| IndicVoices | 645.3 |
| SPRING-INX | 313.9 |
| AMI | 71.0 |

```sh
cd training
./container.sh .venv/bin/python make_mix.py work/trials/mix-full mucs/train.spelled.jsonl=999:60.8 indicvoices/train.spelled.jsonl=999:92.8 spring/train.spelled.jsonl=999:56.0 ami/train.marked.jsonl=999:39.1
```

One-time checks of the mix:

- No held-out clip and no dev clip is in it.
- No whole text is shared with FLEURS, Common Voice or Kathbath.
- 342 clips share a short stock phrase with MUCS. 282 of them were in the trial mix.

The run uses one DGX Spark or both. A short measurement decides.

## Decided before the start

- The model that is judged is the average, share 0.5, of the last checkpoint (step 10,000) and the published weights.
- It must pass the unchanged rule. Its average of the four sets must also be lower than that of the average of experiment 009.
- The averages of steps 2,500, 5,000 and 7,500 are judged for the record. They do not replace the last one.
- The public benchmarks run once, after that.

## Result

None yet.
