"""Average the weights of a fine-tuned checkpoint with the published ones it started from.

    ./container.sh .venv/bin/python average.py work/exp/NAME 1500 0.5 work/exp/NAME-half/checkpoint-1500.pt

0.5 is the share of the fine-tuned weights. Fine-tuning makes the model better on speech like the training data and worse
on read Hindi, and the average keeps most of the first and loses most of the second (docs/experiments/007-first-trial.md).
The result has no optimizer, so a run cannot go on from it.
"""

import sys
from pathlib import Path

import torch

folder, step, share, out = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
files = (folder / "init.pt", folder / f"checkpoint-{step}.pt")
start, tuned = (torch.load(file, map_location="cpu", weights_only=False) for file in files)
old, new = start["model"], tuned["model"]
helper = {k for k in new if k.startswith("simple_")}  # layers for the trainer's helper loss, not in the published model
assert old.keys() == new.keys() - helper, f"only in one of the two: {sorted(old.keys() ^ new.keys())}"
for k, v in new.items():
    if k not in helper and v.is_floating_point():
        new[k] = old[k].to(v.dtype) * (1 - share) + v * share
out.parent.mkdir(parents=True, exist_ok=True)
torch.save({k: v for k, v in tuned.items() if k not in ("optimizer", "scheduler", "grad_scaler", "sampler")}, out)
