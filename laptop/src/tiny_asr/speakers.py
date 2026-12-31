"""Who is speaking: NVIDIA Nemotron 3 Diarization, in its MLX version for Apple Silicon.

It tells voices apart (up to eight) and numbers them in the order they first speak. It does not know names.
"""

from collections.abc import Iterable, Iterator
from itertools import groupby

import numpy as np
from mlx_audio.vad import load

from .conversation import Piece
from .engine import RATE

REPO = "mlx-community/Nemotron-3-Diarization"
REVISION = "59ed2dbfc1346dcea9d423c71306a3a2499c568f"
FRAME = 0.01  # seconds per row of the model's output
ACTIVE = 0.5  # probability above which a voice counts as speaking
BRIEF = 0.3  # seconds; a change of speaker shorter than this is ignored


class SpeakerTracker:
    def __init__(self, live: bool):
        self._model = load(REPO, revision=REVISION, strict=True)
        self._model.set_streaming_config("low" if live else "offline")
        self._state = self._model.init_streaming_state()
        self._probabilities = np.zeros((0, 8), np.float32)

    def _feed(self, chunk: np.ndarray, final: bool = False) -> None:
        result, self._state = self._model.feed(chunk, self._state, final=final)
        self._probabilities = np.concatenate([self._probabilities, np.array(result.speaker_probs)])

    def listen(self, chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """Pass audio through, held back until its speakers are known (about a second when live)."""
        held, passed = [], 0
        for chunk in chunks:
            self._feed(chunk)
            held.append(chunk)
            while held and passed + len(held[0]) <= len(self._probabilities) * FRAME * RATE:
                passed += len(held[0])
                yield held.pop(0)
        self._feed(np.zeros(0, np.float32), final=True)
        yield from held

    def split(self, pieces: Iterable[Piece]) -> Iterator[Piece]:
        """Cut each piece where the speaker changes, so every piece has one speaker."""
        for piece in pieces:
            first = round(piece.start / FRAME)
            turns = speaker_turns(self._probabilities[first : first + round(len(piece.pcm) / RATE / FRAME)])
            cuts = [int((a[2] + b[1]) / 2 * FRAME * RATE) for a, b in zip(turns, turns[1:])]
            for (speaker, _, _), start, end in zip(turns, [0, *cuts], [*cuts, len(piece.pcm)]):
                yield Piece(piece.start + start / RATE, piece.pcm[start:end], speaker=speaker + 1)


def speaker_turns(probabilities: np.ndarray) -> list[tuple[int, int, int]]:
    """(speaker, first frame, last frame) for each turn. When voices overlap, the clearest one wins."""
    loudest = np.where(probabilities.max(1) > ACTIVE, probabilities.argmax(1), -1)
    turns: list[tuple[int, int, int]] = []
    at = 0
    for speaker, frames in groupby(loudest):
        start, at = at, at + len(list(frames))
        if speaker == -1 or (at - start) * FRAME < BRIEF:
            continue
        if turns and turns[-1][0] == speaker:
            turns[-1] = (int(speaker), turns[-1][1], at)
        else:
            turns.append((int(speaker), start, at))
    return turns or [(int(probabilities.mean(0).argmax()), 0, len(probabilities))]
