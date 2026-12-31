"""Audio in: files through ffmpeg, live sound through the microphone."""

import queue
import signal
import subprocess
from collections.abc import Iterator

import numpy as np

from .engine import RATE


def read_file(path: str) -> np.ndarray:
    """Any audio or video file ffmpeg can read, as 16 kHz mono float samples."""
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"cannot read {path}: {result.stderr.decode().strip()}")
    return np.frombuffer(result.stdout, np.float32)


def microphone() -> Iterator[np.ndarray]:
    """Chunks from the default microphone until Ctrl+C. Sound heard before Ctrl+C is still given out."""
    import sounddevice  # imported here because a server without PortAudio can still read files

    chunks: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
    signal.signal(signal.SIGINT, lambda *_: chunks.put(None))
    with sounddevice.InputStream(
        samplerate=RATE,
        channels=1,
        dtype="float32",
        blocksize=RATE // 10,
        callback=lambda data, *_: chunks.put(data[:, 0].copy()),
    ):
        while (chunk := chunks.get()) is not None:
            yield chunk
