"""The Hindi model inside the official trainer, built the way run.py builds it. Used by the other checks."""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parents[1]
WORK = Path(os.environ["WORK"])
TRAIN, PACK = WORK / "tinyasr/train", WORK / "tinyasr/checkpoints/float32/hi-mr-ur"
LANGS = "hi,hi_deva,mr,mr_deva,ur"
SCHEME = "all=4g64,join=8,dec=8,embed=8"  # 4 bits for the encoder, 8 for the rest, as in the published file

recipe = json.loads((HERE / "recipe.json").read_text())
os.environ.update({name: str(value) for name, value in recipe["env"].items()})
os.environ.update(V5_LANGS=LANGS, V5_TOK_SIZE="1536", TRAINING_ROOT=f"{TRAIN}/support", V5_TOK_DIR=f"{PACK}/tokenizer")
sys.path[:0] = [str(TRAIN / "zapformer_v10"), str(TRAIN / "support"), str(TRAIN / "support/tdt"), str(WORK / "icefall")]

import torch  # noqa: E402
import train  # noqa: E402
from asr_datamodule import LibriSpeechAsrDataModule  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from v5tok import Tokenizer  # noqa: E402

tokenizer = Tokenizer(f"{PACK}/tokenizer")


def settings():
    """The trainer's parameters for the Hindi model."""
    parser = train.get_parser()
    LibriSpeechAsrDataModule.add_arguments(parser)
    args = parser.parse_args([part for name, value in recipe["args"].items() for part in (f"--{name}", str(value))])
    params = train.get_params()
    params.update(vars(args))
    params.vocab_size, params.blank_id, params.sos_id, params.eos_id = tokenizer.vocab_size, 0, 1, 1
    return params


def build() -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    """The model with the published Hindi weights, and those weights."""
    params = settings()
    model = train.get_model(params)
    model.lang_embed = torch.nn.Embedding(16, 192)
    model.lang_dec = torch.nn.Embedding(16, params.decoder_dim)
    weights = load_file(PACK / "model.dequantized.safetensors")
    model.load_state_dict(weights, strict=False)
    return model, weights
