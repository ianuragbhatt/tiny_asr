# 010. Full training

Date: 2027-01-01. Status: started on 2027-01-01. No result yet. This page was written before the start.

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

The run uses both DGX Sparks (code as of commit `15d5743`):

```sh
OTHER=second-computer THERE=FOLDER ./trial_both.sh 010-full-training 0.0015 10000 work/trials/mix-full
```

A short test before the start (`training/work/trials/both-test/logs/`):

| Measure | One computer | Both |
|---|---|---|
| Time for each step, steps 22 to 80 | 2.25 s | 1.22 s |
| Validation loss at step 80 | 0.1412 | 0.1378 |
| Audio for each GPU in a step | 553 s | 275 s and 274 s |

- Both together are 1.85 times as fast. The two GPUs read different clips.
- The weights on both computers had equal checksums every 20 steps. A network test gave 162 Gbit/s.
- Failures were tested. When one side was killed, the run ended in 3 s. When one side froze, it ended in about 2 minutes. A run from both can continue with `trial.sh` on one GPU.
- **Limit.** The trials ran on one GPU. On two, the gradients of the two halves are averaged, so the run is not exactly a longer trial.

The estimate for 10,000 steps is 3.4 to 3.7 hours.

## Decided before the start

- The model that is judged is the average, share 0.5, of the last checkpoint (step 10,000) and the published weights.
- It must pass the unchanged rule. Its average of the four sets must also be lower than that of the average of experiment 009.
- The averages of steps 2,500, 5,000 and 7,500 are judged for the record. They do not replace the last one.
- The public benchmarks run once, after that.

## Result

None yet.
