"""Turn a training checkpoint into a model file for the engine, packed like the published Hindi model.

    ./container.sh uv run python export.py work/exp/smoke/checkpoint-200.pt work/exp/smoke/hi-mr-ur.tzf.gz
    ./container.sh uv run python export.py published work/exp/published/hi-mr-ur.tzf.gz     the untrained weights
    ./container.sh uv run python export.py CHECKPOINT work/exp/NAME/8bit/hi-mr-ur.tzf.gz all=8      to see what 4 bits cost

Use the result from the main folder:  TINYASR_MODELS=training/work/exp/smoke uv run stt file talk.mp3 -l hi
"""

import gzip
import sys
import tempfile
from pathlib import Path

import torch
from checks.hindi_model import PACK, build, settings
from export_tzf2 import main as write_tzf

SCHEME = "all=4g64,join=8,dec=8,embed=8"  # 4 bits for the encoder, 8 for the rest, as in the published file

checkpoint, out = sys.argv[1], Path(sys.argv[2])
scheme = sys.argv[3] if len(sys.argv) > 3 else SCHEME
out.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as folder:
    if checkpoint == "published":
        checkpoint = f"{folder}/published.pt"
        torch.save({**settings(), "model": build()[1]}, checkpoint)
    write_tzf(checkpoint, str(PACK / "tokenizer"), f"{folder}/model.tzf", scheme)
    out.write_bytes(gzip.compress(Path(f"{folder}/model.tzf").read_bytes(), mtime=0))
print(f"{out}: {out.stat().st_size / 2**20:.1f} MiB")
