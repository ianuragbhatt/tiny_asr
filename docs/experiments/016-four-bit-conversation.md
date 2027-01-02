# 016. A 4-bit file of the recommended model

Date: 2027-01-02. Status: running since 2027-01-02 at 19:45, no result yet. This page was written before any result.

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

None yet.
