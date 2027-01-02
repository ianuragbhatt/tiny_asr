# 011. The recommended model at 4 bits

Date: 2027-01-01. Status: failed. The 4-bit file is not published. The sections up to "Result" were written before the export.

## Question

Does `010-full-training-half` keep its gain at 4 bits, the size in which the published model is shipped?

## Setup

The same weights as in [experiment 010](010-full-training.md), exported with the published scheme: 4 bits for the encoder and 8 bits for the rest. Nothing is trained.

```sh
cd training
./container.sh .venv/bin/python export.py work/exp/010-full-training-half/checkpoint-10000.pt work/exp/010-full-training-half/4bit/hi-mr-ur.tzf.gz
cd ..
uv run --no-sync python training/checks/heldout.py run training/work/exp/010-full-training-half/4bit
uv run --no-sync python training/checks/heldout.py judge 010-full-training-half-8bit 010-full-training-half-4bit
```

Then the public sets `mucs`, `fleurs-hi`, `commonvoice-hi`, `kathbath-hi` and `vaani-hi` run once, with the setting `hi`.

## Decided before the export

The 4-bit file is published beside the 8-bit file when all of this holds (forgiving WER):

1. It passes the unchanged [rule](007-first-trial.md#the-rule-for-better) against the published model.
2. On each of the five public sets it loses at most 0.5 points against the 8-bit file.

If it fails, the result is recorded and only the 8-bit file stays online.

## Result

**The 4-bit file fails limit 2, so it is not published.** Only the 8-bit file stays online.

The 4-bit file is 30.3 MiB, and the 8-bit file is 53.7 MiB. Bits by share of the weights, read from the files (`Reader` in [compare_export.py](../../training/checks/compare_export.py)):

| File | 4 bits | 8 bits | Not packed |
|---|---|---|---|
| Published | 82.9% | 16.8% | 0.3% |
| Ours at 4 bits | 82.9% | 16.8% | 0.3% |
| Ours at 8 bits | 0% | 99.7% | 0.3% |

### Limit 1: the rule against the published model

**Passes, narrowly** (`heldout.py judge 010-full-training-half-8bit 010-full-training-half-4bit`). Change from the published model, forgiving WER, in points:

| Set | 4 bits | 8 bits |
|---|---|---|
| Average of four (needed: -1.0 or lower) | -1.1 (-1.5 to -0.7) | -4.0 |
| MUCS | -1.5 | -4.4 |
| IndicVoices | -1.0 | -3.3 |
| SPRING-INX | -0.8 | -2.7 |
| AMI | -1.2 | -5.8 |
| FLEURS | +0.7 | 0.0 |
| IndicVoices, joined | -0.9 | -5.0 |

### Limit 2: at most 0.5 points lost on each public set

**Fails on three of five.** Forgiving / exact WER in percent, setting `hi` (`bench/public.py score`):

| Set | Published | 8 bits | 4 bits | Forgiving loss against 8 bits |
|---|---|---|---|---|
| MUCS | 14.9 / 19.4 | 12.0 / 15.0 | 13.7 / 16.7 | 1.7 |
| Vaani | 13.9 / 22.3 | 11.8 / 22.8 | 13.1 / 23.9 | 1.3 |
| Kathbath | 7.1 / 12.6 | 6.9 / 15.0 | 7.5 / 14.1 | 0.6 |
| Common Voice | 9.1 / 15.3 | 9.2 / 18.5 | 9.4 / 16.7 | 0.2 |
| FLEURS | 7.5 / 12.2 | 7.9 / 14.4 | 7.7 / 13.5 | -0.2 (better) |

### Conversation

Forgiving WER, published, then 4 bits, then 8 bits (`training/checks/kinds.py`):

- IndicVoices conversation: 21.6, 20.4, 16.6.
- SPRING-INX conversation: 32.9, 31.9, 28.8.

## What it shows

- Plain rounding to 4 bits keeps about a quarter of the held-out gain.
- At equal size our model is only a little better than the published one. It is better on MUCS and Vaani, and slightly worse on the three read Hindi sets. The gain that we publish needs the larger file.
- Likely cause, inferred and not proven: the toolkit trains with the rounding switched on before the export (quantization-aware training, `qat_and_export.sh`). We did not.

## Retro

**Expected and happened.** The question was whether the gain stays at 4 bits. Most of it does not.

**What cost time.** Not recorded.

**The next run changes.** Proposed: a short run with quantization-aware training. It is not approved.

## Next step

The 8-bit file stays the only published one, as decided before the export. The maintainer decides about the quantization-aware run.

**2027-01-02:** solved by [experiment 013](013-four-bit-training.md), which trains for the 4-bit file.
