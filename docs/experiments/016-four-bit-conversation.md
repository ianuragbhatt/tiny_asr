# 016. A 4-bit file of the recommended model

Date: 2027-01-02. Status: done. It passes all rules, and its 4-bit file is the small file, as experimental. The sections up to "Result" were written before any result.

## Question

Does the training of [experiment 013](013-four-bit-training.md) also give a small 4-bit file of `015-conversation-full-half` that loses little?

The maintainer approved this on 2027-01-02.

## Setup

- One run, `016-four-bit-conversation`: 1,500 steps at rate 0.0015, on one DGX Spark. Run `b` of experiment 013 was the better one, so there is no second rate.
- It starts from `015-conversation-full-half/checkpoint-10000.pt`.
- Mix folder `work/trials/mix-conv-full`: 306,650 clips, with the sha256 on [page 015](015-conversation-full-training.md#command).

## Command

```sh
cd training
./trial.sh 016-four-bit-conversation 0.0015 1500 work/trials/mix-conv-full work/exp/015-conversation-full-half/checkpoint-10000.pt
./container.sh .venv/bin/python export.py work/exp/016-four-bit-conversation/checkpoint-1500.pt work/exp/016-four-bit-conversation/4bit/hi-mr-ur.tzf.gz
```

Then `heldout.py run` and `judge`. There is no `average.py` step.

## Decided before the start

1. The 4-bit file must pass the unchanged [rule of experiment 007](007-first-trial.md#the-rule-for-better).
2. It loses at most 0.5 points against the 8-bit file of `015-conversation-full-half` on each of the five public sets, as in experiment 013.
3. Its conversation score is lower than that of `013-four-bit-b` (23.91%), by [against.py](../../training/checks/against.py). Otherwise there is no reason to replace that file.
4. The public sets run once, only if rule 1 passes.
5. If rules 1 to 3 pass, the file is published as experimental, as the small file in place of `013-four-bit-b`. To call it recommended needs the maintainer. If they do not pass, `013-four-bit-b` stays the small file. The finished run is uploaded in both cases.

## Risks, known before the start

- `013-four-bit-b` passed Common Voice by only 4 words. The same rule can fail here.
- In experiment 013, the 4-bit file lost 1.21 points on the conversation score against the 8-bit file.

## Result

**The 4-bit file passes all rules, so it replaces `013-four-bit-b` as the small file, as experimental.** `015-conversation-full-half` stays the recommended model.

The run started on 2027-01-02 at 19:45, ran for 56 minutes and ended with `exit 0`. Validation loss went from 0.1308 to 0.113 (best 0.1124). The file is 31,792,672 bytes (30.3 MiB).

### Rule 1: the rule of experiment 007

Every item passes. The average of the four held-out sets is 3.8 points below the published model (-4.5 to -3.1). The worst set is FLEURS, +0.7.

### Rule 2: at most 0.5 points lost on each public set

Forgiving WER at 4 bits against `015-conversation-full-half` at 8 bits, not rounded, with 95% intervals over clips (a one-time script, which gives the numbers of page 013 for its files):

| Set | 8 bits | 4 bits | Loss in points |
|---|---|---|---|
| MUCS | 11.22% | 11.52% | +0.30 (+0.05 to +0.55) |
| FLEURS | 7.97% | 8.39% | +0.43 (+0.12 to +0.76) |
| Common Voice | 9.45% | 9.54% | +0.09 (-0.17 to +0.36) |
| Kathbath | 7.30% | 7.43% | +0.12 (-0.07 to +0.33) |
| Vaani | 11.79% | 12.29% | +0.50 (+0.33 to +0.67) |

All are within 0.5, so the rule passes. **Vaani passes only by 2 words:** it has 13,670 errors, and 13,672 were allowed. Its loss is 0.497 points. The intervals of Vaani, FLEURS and MUCS go beyond 0.5.

### Rule 3: conversation, against `013-four-bit-b`

The conversation score is 22.98% against 23.91%: -0.92 (-1.5 to -0.4). The gain is in IndicVoices conversation (-1.58, -2.4 to -0.8). SPRING-INX conversation is -0.26 (-1.2 to +0.5), so it shows no clear change.

### Public benchmarks

One run. Forgiving / exact WER in percent, setting `hi`. No intervals were calculated between the two small files.

| Set | Published, 4 bits | 015 average, 8 bits | 016, 4 bits | `013-four-bit-b`, 4 bits |
|---|---|---|---|---|
| MUCS | 14.9 / 19.4 | 11.2 / 14.4 | 11.5 / 14.7 | 12.0 / 15.1 |
| Vaani | 13.9 / 22.3 | 11.8 / 22.9 | 12.3 / 23.5 | 12.0 / 23.2 |
| FLEURS | 7.5 / 12.2 | 8.0 / 14.4 | 8.4 / 15.7 | 7.9 / 15.7 |
| Common Voice | 9.1 / 15.3 | 9.5 / 18.6 | 9.5 / 20.3 | 9.7 / 20.9 |
| Kathbath | 7.1 / 12.6 | 7.3 / 15.2 | 7.4 / 16.3 | 7.1 / 16.4 |

### For the record, not part of the rules

Against its own 8-bit file, the conversation score of the 4-bit file is 0.92 points worse (+0.5 to +1.3): 22.98% against 22.06%. The loss of `013-four-bit-b` against its 8-bit file was 1.21.

Sources: `heldout.py judge`, `against.py`, `public.py`.

## What it shows

The training of experiment 013 works again on a newer model. Against `013-four-bit-b`, the new file is better on conversation, MUCS and Common Voice, and worse on FLEURS, Kathbath and Vaani. 4 bits still cost close to our limit of 0.5.

## Retro

**Expected and happened.** We expected the recipe of experiment 013 to work, with a risk on the public limit. It passed on the first try, and one set passed by 2 words.

**What cost time.** Nothing in the run went wrong.

**The next run changes.** Not decided.

## Next step

The small file is experimental. To call it recommended needs the maintainer.
