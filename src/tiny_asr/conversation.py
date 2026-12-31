"""One conversation in several languages.

The engine takes one language per run. So speech is cut at pauses, each piece gets a language, and each
piece goes to that language's model.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import onnxruntime

from .engine import RATE, LanguageDetector, Recognizer
from .models import fetch

FRAME = 512  # the frame size Silero VAD takes at 16 kHz (32 ms)
CONTEXT = 64  # samples of the previous frame it also wants
PAUSE = 0.3  # seconds of silence that end a piece
LEAD = 0.2  # seconds kept before a piece, so its first word is whole; at most PAUSE, or it repeats old speech
# Below this score the previous language is kept. The score is low even for many right answers, so keep this small:
# on FLEURS a cutoff of 0.25 already gave more errors than 0.1.
UNSURE = 0.1


@dataclass
class Piece:
    start: float
    pcm: np.ndarray
    lang: str = ""
    speaker: int | None = None


def split_speech(chunks: Iterable[np.ndarray]) -> Iterator[Piece]:
    """Pieces of speech, each given out as soon as the pause after it is long enough."""
    vad = onnxruntime.InferenceSession(fetch("silero_vad.onnx"), providers=["CPUExecutionProvider"])
    state, context = np.zeros((2, 1, 128), np.float32), np.zeros(CONTEXT, np.float32)
    waiting = np.zeros(0, np.float32)
    kept: list[np.ndarray] = []
    speaking, quiet, position = False, 0, 0
    pause_frames, lead_frames = int(PAUSE * RATE / FRAME), int(LEAD * RATE / FRAME)

    for chunk in chunks:
        waiting = np.concatenate([waiting, chunk])
        while len(waiting) >= FRAME:
            frame, waiting = waiting[:FRAME], waiting[FRAME:]
            position += 1
            probability, state = vad.run(
                None,
                {"input": np.concatenate([context, frame])[None], "state": state, "sr": np.array(RATE, np.int64)},
            )
            context = frame[-CONTEXT:]
            kept.append(frame)
            if probability[0, 0] > (0.35 if speaking else 0.5):
                speaking, quiet = True, 0
            elif speaking:
                quiet += 1
                if quiet >= pause_frames:
                    yield Piece((position - len(kept)) * FRAME / RATE, np.concatenate(kept))
                    kept, speaking = kept[-lead_frames:], False
            else:
                kept = kept[-lead_frames:]
    if speaking:
        yield Piece((position - len(kept)) * FRAME / RATE, np.concatenate([*kept, waiting]))


class Conversation:
    def __init__(self, langs: list[str], threads: int = 4):
        self._detector = LanguageDetector(langs)
        self._recognizers = {lang: Recognizer(lang, threads, paragraphs=False) for lang in langs}

    def label(self, pieces: Iterable[Piece]) -> Iterator[Piece]:
        """Give each piece its language. An unclear piece keeps the language its speaker used before."""
        last: dict[int | None, str] = {}
        for piece in pieces:
            found = self._detector.detect(piece.pcm)
            if found is None:
                continue
            lang, probability = found
            if piece.speaker not in last or probability >= UNSURE:
                last[piece.speaker] = lang
            piece.lang = last[piece.speaker]
            yield piece

    def transcribe(self, piece: Piece, beam: int = 4) -> list[dict]:
        words = self._recognizers[piece.lang].transcribe(piece.pcm, beam)
        return [
            w | {"start": round(w["start"] + piece.start, 2), "end": round(w["end"] + piece.start, 2)} for w in words
        ]


def merge_neighbours(pieces: Iterable[Piece], recording: np.ndarray) -> list[Piece]:
    """Join neighbours with the same language and speaker, so the model hears whole stretches of a recording."""
    merged: list[Piece] = []
    for piece in pieces:
        if merged and (merged[-1].lang, merged[-1].speaker) == (piece.lang, piece.speaker):
            start = merged[-1].start
            end = piece.start + len(piece.pcm) / RATE
            merged[-1].pcm = recording[int(start * RATE) : int(end * RATE)]
        else:
            merged.append(piece)
    return merged
