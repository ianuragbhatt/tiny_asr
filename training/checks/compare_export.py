"""Compare an exported model with the published Hindi model. Run it from the main folder, not in the container.

uv run python training/checks/compare_export.py training/work/exp/published/hi-mr-ur.tzf.gz
"""

import gzip
import math
import struct
import sys
from pathlib import Path

from tiny_asr.models import fetch


class Reader:
    """Reads a TZF2 file: settings, texts, then tensors as (kind, shape, bytes)."""

    def __init__(self, data: bytes):
        self.data, self.at = data, 4
        self.format = data[:4]
        self.settings = {self.name(): self.number("i") for _ in range(self.number("I"))}
        self.texts = {self.name(): self.name() for _ in range(self.number("I"))}
        self.tensors = {self.name(): self.tensor() for _ in range(self.number("I"))}

    def number(self, kind: str) -> int:
        (value,) = struct.unpack_from(f"<{kind}", self.data, self.at)
        self.at += struct.calcsize(f"<{kind}")
        return value

    def name(self) -> str:
        size = self.number("H")
        self.at += size
        return self.data[self.at - size : self.at].decode()

    def align(self) -> None:
        self.at += -self.at % 4

    def tensor(self) -> tuple[str, tuple[int, ...], bytes]:
        packed, dims = self.number("B"), self.number("B")
        shape = tuple(self.number("I") for _ in range(dims))
        if not packed:
            self.align()
            start = self.at
            self.at += 4 * math.prod(shape)
            return "f32", shape, self.data[start : self.at]
        bits, group, two_scales = self.number("B"), self.number("I"), self.number("B")
        self.align()
        row = math.prod(shape[1:])
        row += -row % group
        start, codes = self.at, shape[0] * row
        self.at += (codes + 1) // 2 if bits == 4 else codes
        self.align()
        self.at += shape[0] * (row // group) * (2 if two_scales else 4)
        return f"{bits} bits", shape, self.data[start : self.at]


ours = Reader(gzip.decompress(Path(sys.argv[1]).read_bytes()))
published = Reader(fetch("hi-mr-ur.tzf"))
for part in ("format", "settings", "texts"):
    print(part, "same" if getattr(ours, part) == getattr(published, part) else "DIFFERENT")
print("tensor names", "same" if ours.tensors.keys() == published.tensors.keys() else "DIFFERENT")
differ = [name for name, tensor in published.tensors.items() if ours.tensors.get(name) != tensor]
print(
    f"{len(published.tensors) - len(differ)} of {len(published.tensors)} tensors are the same. Different: {differ[:6]}"
)
