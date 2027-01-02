"""Score one training checkpoint on conversation, for the --quality option of pstack's training monitor.

    CHECKPOINT=training/work/exp/NAME/checkpoint-5000.pt uv run --no-sync python training/checks/quality.py

It makes the 8-bit file of the average of the checkpoint with init.pt of its run (SHARE, 0.5, is the share of the
checkpoint) and transcribes the held-out conversation clips. The last line of its output is the conversation score
of against.py in percent: lower is better. It runs beside a training, so the model is made on the CPU.

This score only raises an alarm. It never selects a checkpoint: its clips also judge the final model.
"""

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from against import talk
from heldout import GAPS, ROOT, WORK, _load, _transcribe, clips, kept, measure, outputs, rate

WORKERS = int(os.environ.get("WORKERS", 4))
MAKE = (
    '.venv/bin/python average.py "$1" "$2" "$3" "$4/average.pt"'
    ' && .venv/bin/python export.py "$4/average.pt" "$4/hi-mr-ur.tzf.gz" all=8'
)


def make_model(checkpoint: Path, folder: Path) -> None:
    step = re.fullmatch(r"checkpoint-(\d+)\.pt", checkpoint.name)
    if not step or not checkpoint.is_file():
        raise FileNotFoundError(f"{checkpoint} is not a checkpoint-N.pt file")
    # CUDA hidden and 4 threads: the training needs the GPU and the cores.
    command = [ROOT / "training/container.sh", "env", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=4"]
    command += ["sh", "-c", MAKE, "sh", checkpoint.parent, step[1], os.environ.get("SHARE", "0.5"), folder]
    name = f"quality-{os.getpid()}"  # the containers of trainings are named tinyasr-RUN
    try:
        environment = os.environ | {"NAME": name, "WORK": str(WORK)}
        subprocess.run(command, env=environment, stdout=sys.stderr, check=True)
    except BaseException:
        # Stopping the docker client leaves the container running, and it would make the temporary folder again.
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        raise
    if not (folder / "hi-mr-ur.tzf.gz").is_file():  # the engine would load the published model in its place
        raise FileNotFoundError(f"no model file came out of {checkpoint}")


def transcribe(folder: Path, rows: list[dict]) -> dict[str, str]:
    os.environ["TINYASR_MODELS"] = str(folder)
    with ProcessPoolExecutor(WORKERS, initializer=_load) as pool:
        return {found["id"]: found["output"] for found in pool.map(_transcribe, rows, chunksize=8)}


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so that the temporary folder goes
    checkpoint = Path(os.environ["CHECKPOINT"]).resolve()
    published = outputs("published")
    talking = {name: [row for row in clips()[name] if kind(row) == "conversation"] for name, kind in talk().items()}
    for old in WORK.glob("quality-*-*"):  # a monitor that stops kills this script before it can tidy up
        if not Path(f"/proc/{old.name.split('-')[1]}").exists():
            shutil.rmtree(old, ignore_errors=True)
    with tempfile.TemporaryDirectory(prefix=f"quality-{os.getpid()}-", dir=WORK) as folder:
        make_model(checkpoint, Path(folder))
        said = transcribe(Path(folder), [row for rows in talking.values() for row in rows])
    scores = [
        rate(measure(kept(name, rows, published, said), said, name in GAPS)["forgiving"])
        for name, rows in talking.items()
    ]
    print(f"{100 * np.mean(scores):.2f}")


if __name__ == "__main__":
    main()
