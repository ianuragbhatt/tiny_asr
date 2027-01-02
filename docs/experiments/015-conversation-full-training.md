# 015. Full training with more conversation

Date: 2027-01-02. Status: planned, no result yet. This page was written before any result.

## Question

Does a full training with more conversation make a better model than `010-full-training-half`?

## Why

Both trials of [experiment 014](014-conversation-trials.md) pass. Run `b` has the lower conversation score, so its shares are taken. This was decided on page 014 before the trials. The maintainer approved it on 2027-01-02.

## Setup

- Run `015-conversation-full`: 10,000 steps at rate 0.0015, from the published weights, on both DGX Sparks with `trial_both.sh`, as in [experiment 010](010-full-training.md).
- Mix folder `work/trials/mix-conv-full`, with the shares of `mix-conv-b`.
- All usable conversation and phone call clips: IndicVoices 124 h and SPRING-INX 189.4 h.
- Other speech: only 3.9 h from IndicVoices, the same ratio as in run `b`.
- All usable MUCS and AMI clips.

## Command

306,650 clips, 464 hours with pauses. The sha256 of `ids.txt` is `34ed9f5ba828a193bc747718dc61bbcebd732154902747ac62eae3f2c129f5cb`. No clip is in it twice, no held-out clip is in it, and every clip was in the mix of experiment 010 too.

| Set | Hours, with pauses | Share in the run |
|---|---|---|
| MUCS | 71.1 | 60.77 |
| IndicVoices | 130.8 | 67.45 |
| SPRING-INX | 191.5 | 86.96 |
| AMI | 71.0 | 39.14 |

The shares are the hours with pauses of `mix-conv-b`.

```sh
uv run --no-sync python training/pick_kinds.py indicvoices 124 3.9 convfull
uv run --no-sync python training/pick_kinds.py spring 189.4 0 convfull
cd training
./container.sh .venv/bin/python make_mix.py work/trials/mix-conv-full mucs/train.spelled.jsonl=999:60.77 indicvoices/train.convfull.spelled.jsonl=999:67.45 spring/train.convfull.spelled.jsonl=999:86.96 ami/train.marked.jsonl=999:39.14
OTHER=second-computer THERE=FOLDER ./trial_both.sh 015-conversation-full 0.0015 10000 work/trials/mix-conv-full
```

## Decided before the start

1. The average is judged: share 0.5 of step 10,000, with share 0.5 of the published weights.
2. The rule is rule 4 of [experiment 014](014-conversation-trials.md#decided-before-the-start). The average passes the [rule of experiment 007](007-first-trial.md#the-rule-for-better). Its conversation score is at least 0.5 points lower than that of the average of 010 (22.70%). No held-out set is more than 1.0 point worse than with that average.
3. The public benchmarks run once, after the judging, and are only reported.
4. A pass does not make the model recommended. That needs the maintainer's word.

## Monitor

The run is under the training monitor of pstack, with the quality check at every 1,000th step. It only raises an alarm. The values are on [page 014](014-conversation-trials.md#monitor).

## Risks, known before the start

- The mix has almost no extempore or read Hindi from IndicVoices. Run 010 had much of it (645.3 h of IndicVoices with pauses). So those kinds of speech can get worse.
- In the trials, MUCS got worse by 0.70 points (`a`) and 0.91 points (`b`) against the average of 009. The limit is 1.0.
- The pool of clips is much smaller than in run 010, so the model hears each clip more often.

## Result

None yet.
