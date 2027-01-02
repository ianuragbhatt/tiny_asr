# 015. Full training with more conversation

Date: 2027-01-02. Status: done. The average passes all rules. It is recommended since 2027-01-02. The sections up to "Result" were written before any result.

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

**The average passes all rules: `015-conversation-full-half` does better on conversation than `010-full-training-half`, by a small margin.** On 2027-01-02 the maintainer made it the recommended model for Hindi and Hindi-English conversation. `010-full-training-half` is now the earlier recommended model.

The run started on 2027-01-02 at 15:07 and ended at 18:48 (221 minutes), with `exit 0`. Validation loss went from 0.1656 to 0.1095, and the last value is the best.

### The average (this decides)

Forgiving WER against the average of 010 (`against.py`), change in points with the 95% interval:

| Set | Clips | Average of 010 | Average of 015 | Change |
|---|---|---|---|---|
| MUCS | 1,057 | 11.5% | 11.6% | +0.13 (-0.5 to +0.9) |
| IndicVoices | 959 | 12.8% | 12.9% | +0.03 (-0.3 to +0.4) |
| IndicVoices, conversation | 358 | 16.6% | 15.5% | -1.08 (-1.9 to -0.4) |
| SPRING-INX | 834 | 20.9% | 20.8% | -0.13 (-0.4 to +0.2) |
| SPRING-INX, conversation | 370 | 28.8% | 28.6% | -0.19 (-0.9 to +0.6) |
| AMI | 1,153 | 13.4% | 13.7% | +0.27 (-0.0 to +0.6) |
| FLEURS | 204 | 6.9% | 7.1% | +0.20 (-0.4 to +0.7) |
| IndicVoices, joined | 198 | 13.0% | 13.0% | -0.01 (-0.4 to +0.4) |
| **Conversation score** | | **22.70%** | **22.06%** | **-0.64 (-1.2 to -0.1)** |

| Rule | Result |
|---|---|
| Rule of experiment 007 | Pass: every item. Four-set average -3.9 (-4.5 to -3.4) against published, FLEURS +0.2 |
| Conversation score at least 0.5 below 010 | Pass: -0.64 |
| No set more than 1.0 worse than 010 | Pass: worst is AMI, +0.27 |

Limits of this pass:

- The gain is in IndicVoices conversation. SPRING-INX conversation has an interval over zero, so it shows no clear change. MUCS, AMI, FLEURS and SPRING-INX show no clear change either way.
- The margin of the full run (-0.64 against 010) is smaller than that of trial `b` against 009 (-1.03). The baselines differ, so do not compare the two as equals.

### By kind of speech

Forgiving WER on our held-out clips (`kinds.py`). The change between 010 and 015, with its 95% interval, is from a one-time calculation with the functions of `kinds.py` and `heldout.py`, on the same clips as `against.py`.

| Kind | Clips | Published | Average of 010 | Average of 015 | Change |
|---|---|---|---|---|---|
| IndicVoices, conversation | 358 | 21.6% | 16.6% | 15.5% | -1.08 (-1.9 to -0.4) |
| IndicVoices, extempore | 579 | 14.0% | 11.4% | 11.9% | +0.42 (+0.1 to +0.8) |
| IndicVoices, read | 22 | 8.4% | 6.3% | 9.4% | +3.14 (+0.9 to +5.7) |
| SPRING-INX, conversation | 370 | 32.9% | 28.8% | 28.6% | -0.19 (-0.9 to +0.6) |
| SPRING-INX, monologue | 186 | 18.4% | 16.6% | 16.6% | +0.00 (-0.3 to +0.3) |
| SPRING-INX, phone calls | 278 | 17.8% | 15.9% | 15.7% | -0.17 (-0.5 to +0.1) |

IndicVoices extempore and read speech are worse than with 010. The loss on extempore speech is small but clear. This risk was named before the start. The read group has only 22 clips.

### The run alone (for the record)

The run without averaging fails the rule of experiment 007: FLEURS is 9.3%, +2.4 against published. Against the run 010 alone, its conversation score changes by only -0.30 (-1.0 to +0.3).

### Public benchmarks

One run of the average, after the judging (rule 3: only reported). Forgiving / exact WER in percent, setting `hi`. No intervals were calculated.

| Set | Average of 010 | Average of 015 |
|---|---|---|
| MUCS | 12.0 / 15.0 | 11.2 / 14.4 |
| FLEURS | 7.9 / 14.4 | 8.0 / 14.4 |
| Common Voice | 9.2 / 18.5 | 9.5 / 18.6 |
| Kathbath | 6.9 / 15.0 | 7.3 / 15.2 |
| Vaani | 11.8 / 22.8 | 11.8 / 22.9 |

On MUCS, the errors on English words went from 11.6% to 11.2%, and on Hindi words from 8.2% to 7.7% (forgiving).

```sh
TINYASR_MODELS=$PWD/training/work/hub/015-conversation-full-half uv run --no-sync python bench/public.py run SET hi
TINYASR_MODELS=$PWD/training/work/hub/015-conversation-full-half uv run --no-sync python bench/public.py score
```

### Monitor

The training monitor gave no warning. The quality check scored each 1,000th step (baseline 27.24, lower is better):

| Step (thousands) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Conversation score | 23.29 | 23.35 | 23.35 | 22.95 | 22.61 | 22.41 | 22.41 | 22.49 | 22.31 |

It did not score step 10,000. This is a known gap.

## What it shows

More conversation in a full run helps conversation a little, mostly on IndicVoices. Read and extempore Hindi from IndicVoices get worse. Here too the average with the published weights passes, and the run alone does not.

## Retro

**Expected and happened.** We expected a conversation gain with a risk for extempore and read Hindi. Both happened, and the gain is small.

**Went wrong.** The first start at 15:01 failed while copying (`rsync` error 23). A copy tool had made real folders on the second computer where `trial_both.sh` copies links. The copies were removed and the run started again at 15:07. No training was lost. The run was also reported as started before its log had been read, which was wrong.

**The next run changes.** Read the first logged step before you say that a run started. Data changes are not decided.

## Next step

- Done on 2027-01-02: the maintainer made `015-conversation-full-half` the recommended model.
- A small 4-bit file of it is planned ([experiment 016](016-four-bit-conversation.md)).
