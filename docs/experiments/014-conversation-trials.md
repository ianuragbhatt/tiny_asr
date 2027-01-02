# 014. Two trials with more conversation

Date: 2027-01-02. Status: done. Both trials pass. The sections up to "Result" were written before any result.

## Question

Does a larger share of Hindi conversation make the model better at conversation?

## Setup

- Two runs of 1,500 steps at rate 0.0015, from the published weights, one on each DGX Spark, as in experiments [009](009-fourth-trial.md) and [012](012-vaani-trials.md).
- Run names: `014-conversation-trial-a` and `014-conversation-trial-b`.
- Each mix has 250 h. MUCS (60 h) and AMI (38 h) stay as in experiment 009. The other 152 h, from IndicVoices and SPRING-INX, change.

| Hours | Run `a` | Run `b` |
|---|---|---|
| Conversation and phone calls: IndicVoices + SPRING-INX | 100 (42 + 58) | 150 (64 + 86) |
| Other speech: IndicVoices + SPRING-INX | 52 (45 + 7) | 2 (2 + 0) |
| Conversation share of the mix | 40% | 60% |
| Mix folder | `work/trials/mix-conv-a` | `work/trials/mix-conv-b` |

Conversation share of the mix of experiment 009: 18.1% (44.4 of 245.6 h), a one-time count from its `ids.txt`. Of its IndicVoices part only 11.5% is conversation.

## Command

[pick_kinds.py](../../training/pick_kinds.py) picks the clips by kind of speech, then [make_mix.py](../../training/make_mix.py) makes the mix. From the main folder:

```sh
uv run --no-sync python training/pick_kinds.py indicvoices 42 45 conv40
uv run --no-sync python training/pick_kinds.py spring 58 7 conv40
uv run --no-sync python training/pick_kinds.py indicvoices 64 2 conv60
uv run --no-sync python training/pick_kinds.py spring 86 0 conv60
cd training
./container.sh .venv/bin/python make_mix.py work/trials/mix-conv-a mucs/train.spelled.jsonl=60 indicvoices/train.conv40.spelled.jsonl=999 spring/train.conv40.spelled.jsonl=999 ami/train.marked.jsonl=38
./trial.sh 014-conversation-trial-a 0.0015 1500 work/trials/mix-conv-a
```

Run `b` uses the two `conv60` files and `mix-conv-b`.

| Mix | Clips | sha256 of `ids.txt` |
|---|---|---|
| `mix-conv-a` | 155,469 | `a64f5ffc...` |
| `mix-conv-b` | 168,262 | `5e234e92...` |

No clip is in a mix twice, and no held-out clip, speaker or recording is in a mix. SPRING-INX names no speakers, so only its recordings were compared.

## Decided before the start

Each run is averaged half and half with the published weights ([average.py](../../training/average.py)), exported at 8 bits and judged as in experiment 012. The average must pass all three rules:

1. It passes the unchanged [rule of experiment 007](007-first-trial.md#the-rule-for-better).
2. No held-out set is more than 1.0 point worse than with the average of 009 ([against.py](../../training/checks/against.py)).
3. The conversation score, as defined in [experiment 012](012-vaani-trials.md#decided-before-the-start), is at least 0.5 points lower than that of the average of 009 (24.76%).

- If both runs pass, the one with the lower conversation score is taken.
- If one or both pass, a full training of 10,000 steps starts on both computers, with the shares of the taken run, from all usable clips. Small sets repeat.
- If none passes, no full training starts.

4. The full training is judged by the rule of [experiment 012](012-vaani-trials.md#decided-before-the-start), rule 7, unchanged. Its average passes the rule of experiment 007, has a conversation score at least 0.5 points lower than that of the average of 010 (22.70%), and is no more than 1.0 point worse than that average on any held-out set. Otherwise `010-full-training-half` stays the best model. A pass does not make the model recommended: that needs the maintainer's word.

The maintainer approved, on 2027-01-02: the two trials, the full training right after only if a trial passes, and connecting the training monitor to our transcription test.

## Monitor

Both trials run under the training monitor of pstack. In the long run, a quality check ([quality.py](../../training/checks/quality.py)) scores each checkpoint. It only raises an alarm. It never selects a checkpoint.

The check makes the 8-bit file of the average of a checkpoint with the published weights, on the CPU, and transcribes the conversation clips. It gives the known conversation scores: 22.70% for the average of 010 and 24.76% for the average of 009. It takes 24 s per checkpoint on an idle computer, and 33 to 64 s beside a training.

For the full run: every 1,000th step, baseline 27.24 (the published model) and tolerance 0.02. A baseline of 22.70 would give false alarms, because run 010 scored 23.68, 23.30 and 23.07 at steps 2,500, 5,000 and 7,500. The monitor normally does not score the last checkpoint, and a 4-bit run is not covered.

Side effect on the trials: six scorings ran beside run `a` in its first part (4 full, 2 stopped). They used the CPU only and made the run slower, by about 14 to 25 s each (an estimate). They cannot change its weights.

## Limits

- The clips come from the whole prepared `train.spelled.jsonl` of IndicVoices and SPRING-INX. Experiment 009 used the parts `train.half2` and `train.part1`. So the speakers differ too, and the trials do not separate the effect of more conversation from the effect of other speakers.
- Two earlier runs that are nearly equal differ by 0.43 points on the conversation score ([experiment 012](012-vaani-trials.md#limits)). So a narrow pass can be chance.

## Result

**Both trials pass all three rules.** Run `b` has the lower conversation score, so its shares go to the full training ([experiment 015](015-conversation-full-training.md)).

Both runs ended with `exit 0`, run `a` after 63 minutes and run `b` after 59. Validation loss went from 0.1627 to 0.1176 (`a`) and 0.118 (`b`).

### The averages (these decide)

Forgiving WER against the average of 009 (`against.py`), change in points with the 95% interval:

| Set | Average of 009 | Average of `a` | Average of `b` |
|---|---|---|---|
| MUCS | 12.0% to 12.2% | +0.70 (+0.1 to +1.4) | +0.91 (+0.3 to +1.5) |
| IndicVoices | 13.9% | -0.50 (-0.8 to -0.2) | -0.09 (-0.5 to +0.3) |
| IndicVoices, conversation | 18.9% | -1.30 (-2.3 to -0.5) | -1.16 (-2.2 to -0.3) |
| SPRING-INX | 21.8% | -0.12 (-0.4 to +0.2) | -0.38 (-0.8 to -0.0) |
| SPRING-INX, conversation | 30.6% | +0.05 (-0.5 to +0.7) | -0.90 (-1.9 to +0.0) |
| AMI | 14.8% | +0.36 (-0.1 to +0.9) | +0.10 (-0.2 to +0.5) |
| FLEURS | 6.7% | +0.11 (-0.2 to +0.4) | +0.47 (+0.1 to +0.9) |
| IndicVoices, joined | 14.5% | -0.90 (-1.5 to -0.3) | -0.74 (-1.6 to -0.1) |
| **Conversation score** | **24.76%** | **24.13%, -0.63 (-1.2 to -0.1)** | **23.72%, -1.03 (-1.8 to -0.4)** |

The rate of the average of 009 on a set differs a little between the two comparisons, because each keeps its own clips.

| Rule | Average of `a` | Average of `b` |
|---|---|---|
| 1. Rule of experiment 007 | Pass: four-set average -2.8 against published | Pass: -2.8 |
| 2. No set more than 1.0 worse than 009 | Pass: worst +0.70 | Pass: worst +0.91 |
| 3. Conversation score 0.5 lower | Pass, by 0.13 points | Pass, by 0.53 points |

Run `a` passes rule 3 by only 0.13 points, and `b` by 0.53. Two near-equal runs differ by 0.43 points, so treat both passes with care. MUCS is worse in both.

### The runs alone (for the record)

Against run 009 alone, and against the published model for the rule of experiment 007:

| | Run `a` | Run `b` |
|---|---|---|
| Conversation score (run 009 alone: 24.69%) | 23.17% | 22.95% |
| Rule of experiment 007 | Pass | Fail: FLEURS +1.1, 1.0 allowed |
| Four-set average against published | -3.5 | -3.5 |

Sources: `heldout.py judge`, `against.py`.

## What it shows

A larger share of conversation lowers the conversation score of the averages. It costs some accuracy on MUCS. The trials do not separate more conversation from other speakers (see [Limits](#limits)).

## Retro

**Expected and happened.** We asked if more conversation helps. Both averages pass, `b` more clearly.

**What cost time.** The trainings took about an hour each. The scorings of the quality check made run `a` slower.

**The next run changes.** It takes the shares of `b` with all usable clips.

## Next step

The full training: [experiment 015](015-conversation-full-training.md).
