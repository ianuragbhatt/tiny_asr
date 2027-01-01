# 011. The recommended model at 4 bits

Date: 2027-01-01. Status: planned. This page was written before the export.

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

None yet.
