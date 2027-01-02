"""Pack a finished run for Hugging Face, without private details of this computer.

    ./container.sh .venv/bin/python pack_run.py 007-first-trial-a 1500

It writes work/hub/NAME: the checkpoint with only its weights and settings, the small model and the log. A checkpoint of
the trainer also holds folder paths, the computer's name and the optimizer, which only a resumed run needs.
"""

import gzip
import re
import shutil
import sys
from pathlib import Path

import torch

WORK = Path(__file__).resolve().parent / "work"
PRIVATE = re.compile(rb"/home/\w+|spark-\w+|\d+\.\d+\.\d+\.\d+")

name, step = sys.argv[1:]
run, out = WORK / "exp" / name, WORK / "hub" / name
out.mkdir(parents=True, exist_ok=True)
checkpoint = torch.load(run / f"checkpoint-{step}.pt", map_location="cpu", weights_only=False)
settings = {k: v for k, v in checkpoint.items() if isinstance(v, (int, float, str)) and "/home/" not in str(v)}
torch.save(settings | {"model": dict(checkpoint["model"])}, out / f"checkpoint-{step}.pt")
shutil.copy(max(run.glob("?bit/hi-mr-ur.tzf.gz")), out)  # the 8-bit file, or the 4-bit one of a run that made only that
log = (run / "run.log").read_bytes().replace(bytes(WORK.parents[1]), b".")
(out / "run.log").write_bytes(re.sub(rb'("hostname": "|"IP address": ")[^"]*', rb"\1removed", log))
torch.load(out / f"checkpoint-{step}.pt", weights_only=True)  # opens without running code from the file
for file in out.iterdir():
    data = file.read_bytes()
    found = PRIVATE.findall(gzip.decompress(data) if file.suffix == ".gz" else data) if file.suffix != ".pt" else []
    found += re.findall(rb"/home/\w+", data)
    assert not found, f"{file.name} has private details: {sorted(set(found))[:5]}"
    print(f"{file}: {len(data) / 2**20:.1f} MiB")
