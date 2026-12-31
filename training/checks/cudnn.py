"""Show which operations cuDNN 9.27 cannot run on this GPU, and that they are right with cuDNN off.

./container.sh uv run python checks/cudnn.py
"""

import copy

import torch
from torch import nn

OPERATIONS = {
    "3x3 convolution": (nn.Conv2d(8, 8, 3), (4, 8, 40, 40)),
    "3x3 convolution, stride 2": (nn.Conv2d(8, 32, 3, stride=2), (2, 8, 100, 80)),
    "1x1 convolution": (nn.Conv2d(128, 384, 1), (2, 128, 100, 19)),
    "7x7 depthwise convolution": (nn.Conv2d(128, 128, 7, padding=3, groups=128), (2, 128, 100, 19)),
    "31-wide depthwise convolution": (nn.Conv1d(256, 256, 31, padding=15, groups=256), (4, 256, 300)),
    "LSTM": (nn.LSTM(512, 512, batch_first=True), (4, 40, 512)),
}


def run(layer: nn.Module, data: torch.Tensor, device: str) -> torch.Tensor:
    """The output and all gradients in one vector."""
    layer, data = copy.deepcopy(layer).to(device), data.clone().to(device).requires_grad_()
    output = layer(data)
    output = output[0] if isinstance(output, tuple) else output
    (output * torch.linspace(-1, 1, output.numel(), device=device).view_as(output)).sum().backward()
    parts = [output.detach(), data.grad, *(p.grad for p in layer.parameters())]
    return torch.cat([part.flatten().cpu() for part in parts])


for name, (layer, shape) in OPERATIONS.items():
    data = torch.randn(shape)
    torch.backends.cudnn.enabled = True
    try:
        run(layer, data, "cuda")
        with_cudnn = "works"
    except RuntimeError as error:
        with_cudnn = f"fails ({str(error)[:60]})"
    torch.backends.cudnn.enabled = False
    cpu, gpu = run(layer, data, "cpu"), run(layer, data, "cuda")
    print(f"{name}: with cuDNN {with_cudnn}; without it, {float((cpu - gpu).norm() / cpu.norm()):.0e} from the CPU")
