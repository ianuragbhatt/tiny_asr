# 014. Two trials with more conversation

Date: 2027-01-02. Status: running, no result yet. This page was written before any result.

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

Both trials run under the training monitor of pstack. In the long run, a quality check (`training/checks/quality.py`, being written) scores each checkpoint. It only raises an alarm. It never selects a checkpoint.

## Limits

- The clips come from the whole prepared `train.spelled.jsonl` of IndicVoices and SPRING-INX. Experiment 009 used the parts `train.half2` and `train.part1`. So the speakers differ too, and the trials do not separate the effect of more conversation from the effect of other speakers.
- Two earlier runs that are nearly equal differ by 0.43 points on the conversation score ([experiment 012](012-vaani-trials.md#limits)). So a narrow pass can be chance.

## Result

None yet.
