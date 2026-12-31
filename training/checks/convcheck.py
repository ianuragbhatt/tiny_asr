"""Compare the model on the GPU with the CPU while cuDNN is off: its outputs, then its gradients.

    ./container.sh uv run python checks/convcheck.py clip.wav       any 16 kHz mono speech

The trainer draws random numbers during training. Two CPU runs with different seeds already differ, so the
gradients are compared with every draw fixed.
"""

import copy
import random
import sys

import soundfile
import torch
from hindi_model import build
from lhotse import Fbank, FbankConfig

torch.backends.cudnn.enabled = False
model, _ = build()
model.eval()
model.encoder.chunk_size = model.encoder.left_context_frames = (-1,)

samples, rate = soundfile.read(sys.argv[1], dtype="float32")
features = torch.as_tensor(Fbank(FbankConfig(num_mel_bins=80)).extract(samples, rate))[None]
length = torch.tensor([features.shape[1]])


def outputs(device: str) -> dict[str, torch.Tensor]:
    here = copy.deepcopy(model).to(device)
    with torch.no_grad():
        found = {
            "first convolutions": here.encoder_embed(features.to(device), length.to(device))[0],
            "encoder": here.forward_encoder(features.to(device), length.to(device))[0],
            "decoder": here.decoder(torch.arange(40, 80)[None].to(device)),
        }
    return {name: tensor.float().cpu() for name, tensor in found.items()}


def gradients(device: str, seed: int) -> dict[str, torch.Tensor]:
    random.seed(seed)
    torch.manual_seed(seed)
    here = copy.deepcopy(model).to(device)
    encoded = here.forward_encoder(features.to(device), length.to(device))[0]
    (encoded * torch.linspace(-1, 1, encoded.shape[-1], device=device)).sum().backward()
    return {name: p.grad.float().cpu() for name, p in here.named_parameters() if p.grad is not None}


def difference(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    a, b = (torch.cat([grads[name].flatten() for name in a]) for grads in (a, b))
    return float((a - b).norm() / a.norm())


cpu, gpu = outputs("cpu"), outputs("cuda")
for name in cpu:
    print(f"{name}: largest difference {float((cpu[name] - gpu[name]).abs().max()):.1e}")
print(f"gradients, CPU seed 1 and CPU seed 2: {difference(gradients('cpu', 1), gradients('cpu', 2)):.2g} apart")

torch.rand_like = lambda tensor, **_: torch.full_like(tensor, 0.5)
torch.rand = lambda *shape, device=None, **_: torch.full(
    shape[0] if len(shape) == 1 and not isinstance(shape[0], int) else shape, 0.5, device=device
)
random.random = lambda: 0.999
print(f"gradients, CPU and GPU, draws fixed: {difference(gradients('cpu', 1), gradients('cuda', 1)):.2g} apart")
