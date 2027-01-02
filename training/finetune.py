"""Fine-tune the Hindi model with the official trainer. trial.sh runs this in the container.

    python finetune.py NAME RATE STEPS MIX_FOLDER [CHECKPOINT]

It goes on from the last checkpoint in work/exp/NAME, or starts from the published weights. On two computers
trial_both.sh runs it once on each, with RANK 0 and 1. Each GPU then takes half of the audio of a step.

With CHECKPOINT, such as an averaged one, the run starts from its weights and prepares them for the 4-bit file: each step
sees the weights rounded as export.py rounds them. As in the official qat_and_export.sh, the decoder and the joiner do not
change, and the rate falls over the whole run. Export its last checkpoint as it is, without average.py.

The official launcher (run.py --partial-init, used by run.sh) trains the published weights like a new model. For the first
thousands of steps the trainer then skips up to half of the layers' work at random, holds the layer shortcuts at 0.9,
uses dropout of 0.3, and counts the main loss with a weight of 0.1 to 0.8. All of that is over in a trained model. So the
three settings below end these schedules at step 0. icefall's own finetune.py does the first one in the same way.
"""

import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from checks.hindi_model import PACK, SCHEME, TRAIN, WORK, recipe, train

VALIDATE = SAVE = 250  # steps
SECONDS = 600  # audio in one step, on all GPUs together
RANK, GPUS = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
RAMP = 500  # steps of rising rate at the start (fixed in the trainer) and of falling rate at the end


def last_checkpoint(folder: Path) -> int:
    return max((int(re.search(r"\d+", file.name)[0]) for file in folder.glob("checkpoint-*.pt")), default=0)


def fine_tune_schedules() -> None:
    train.get_adjusted_batch_count = lambda params: params.batch_idx_train + 100_000
    defaults = train.get_params
    train.get_params = lambda: train.AttributeDict(defaults() | {"warm_step": 0, "valid_interval": VALIDATE})


def one_gpu_in_each_computer() -> None:
    """The trainer starts all its processes on one computer and gives process N the GPU N. Here each one has only GPU 0."""

    class OneGPU(train.DDP):
        def __init__(self, model, device_ids, **settings):
            super().__init__(model, device_ids=[0], **settings)

    train.DDP = OneGPU
    train.torch = SimpleNamespace(**vars(torch) | {"device": lambda kind, number=0: torch.device(kind, 0)})
    train.setup_dist = lambda rank, size, port: torch.distributed.init_process_group("nccl", rank=rank, world_size=size)
    train.mp = SimpleNamespace(spawn=lambda run, args, **_: run(RANK, *args))


def round_zeros_to_zero() -> None:
    """The trainer's rounding divides 0 by 0 in a group of zeros, which the published weights have. The loss is then NaN."""
    import fake_quant  # on the path since checks.hindi_model

    rounded = fake_quant.fake_quant
    fake_quant.fake_quant = lambda w, bits, group: torch.where(w == 0, w, rounded(w, bits, group))


def main(name: str, rate: str, steps: str, mix: str, checkpoint: str = "") -> None:
    folder, mix = WORK / "exp" / name, Path(mix).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "init.pt"
    if checkpoint:
        if last_checkpoint(folder):  # the trainer would skip the rounded weights in it without a word, and use init.pt
            sys.exit(f"Error: a run with CHECKPOINT cannot go on. Delete {folder} or take a new name.")
        torch.save({"model": torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]}, weights)
    elif not weights.exists():
        import subprocess

        source = PACK / "model.dequantized.safetensors"
        subprocess.run([sys.executable, TRAIN / "checkpoint.py", source, "--output", weights], check=True)
    ramp = min(RAMP, int(steps) // 3)
    settings = recipe["args"] | {
        "base-lr": rate,
        "tdt-simple-scale": 0,  # this helper loss needs two layers that the published weights do not have
        "world-size": GPUS,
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
        "max-duration": SECONDS // GPUS,
        "save-every-n": SAVE,
    }
    if checkpoint:
        settings |= {"qat-scheme": SCHEME, "v5-cooldown": f"0,{steps},1e-5"}
        os.environ["V5_FREEZE_DEC_JOIN"] = "1"
        round_zeros_to_zero()
    os.environ.update(LHOTSE_DUR_TOL="30.0", OMP_NUM_THREADS="1")
    sys.argv[1:] = [part for key, value in settings.items() for part in (f"--{key}", str(value))]
    fine_tune_schedules()
    if GPUS > 1:
        one_gpu_in_each_computer()
    train.main()


if __name__ == "__main__":
    main(*sys.argv[1:])
