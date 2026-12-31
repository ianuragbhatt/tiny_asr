"""Fine-tune the Hindi model with the official trainer. trial.sh runs this in the container.

    python finetune.py NAME RATE STEPS MIX_FOLDER

It goes on from the last checkpoint in work/exp/NAME, or starts from the published weights.

The official launcher (run.py --partial-init, used by run.sh) trains the published weights like a new model. For the first
thousands of steps the trainer then skips up to half of the layers' work at random, holds the layer shortcuts at 0.9,
uses dropout of 0.3, and counts the main loss with a weight of 0.1 to 0.8. All of that is over in a trained model. So the
three settings below end these schedules at step 0. icefall's own finetune.py does the first one in the same way.
"""

import os
import re
import sys
from pathlib import Path

from checks.hindi_model import PACK, TRAIN, WORK, recipe, train

VALIDATE = SAVE = 250  # steps
SECONDS = 600  # audio in one step
RAMP = 500  # steps of rising rate at the start (fixed in the trainer) and of falling rate at the end


def last_checkpoint(folder: Path) -> int:
    return max((int(re.search(r"\d+", file.name)[0]) for file in folder.glob("checkpoint-*.pt")), default=0)


def fine_tune_schedules() -> None:
    train.get_adjusted_batch_count = lambda params: params.batch_idx_train + 100_000
    defaults = train.get_params
    train.get_params = lambda: train.AttributeDict(defaults() | {"warm_step": 0, "valid_interval": VALIDATE})


def main(name: str, rate: str, steps: str, mix: str) -> None:
    folder, mix = WORK / "exp" / name, Path(mix).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "init.pt"
    if not weights.exists():
        import subprocess

        source = PACK / "model.dequantized.safetensors"
        subprocess.run([sys.executable, TRAIN / "checkpoint.py", source, "--output", weights], check=True)
    ramp = min(RAMP, int(steps) // 3)
    settings = recipe["args"] | {
        "base-lr": rate,
        "tdt-simple-scale": 0,  # this helper loss needs two layers that the published weights do not have
        "world-size": 1,
        "num-epochs": 1,
        "start-batch": last_checkpoint(folder),
        "exp-dir": folder,
        "v5-tok-dir": PACK / "tokenizer",
        "v5-init": weights,
        "v5-mix": mix / "mix.json",
        "v5-valid": mix / "dev.jsonl.gz",
        "v5-max-steps": steps,
        "v5-steps-per-epoch": steps,
        "v5-cooldown": f"{int(steps) - ramp},{ramp},1e-5",
        "max-duration": SECONDS,
        "save-every-n": SAVE,
    }
    os.environ.update(LHOTSE_DUR_TOL="30.0", OMP_NUM_THREADS="1")
    sys.argv[1:] = [part for key, value in settings.items() for part in (f"--{key}", str(value))]
    fine_tune_schedules()
    train.main()


if __name__ == "__main__":
    main(*sys.argv[1:])
