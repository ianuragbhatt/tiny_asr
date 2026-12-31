"""Measure speaker identification: uv run python bench/speakers.py [live]

Eight conversations from FLEURS clips. Each has four people (two Hindi, one Arabic, one English) with three turns each.
"""

import itertools
import random
import sys

import numpy as np
from fleurs import DATA, FOLDERS, RATE, clips, trimmed

from tiny_asr.conversation import split_speech
from tiny_asr.speakers import SpeakerTracker

GAP = 0.4


def people() -> list[list[np.ndarray]]:
    """Clips for each of the four seats. The two Hindi seats differ by sex, so they are never the same person."""
    rows = [line.split("\t") for line in (DATA / f"{FOLDERS['hi']}.tsv").read_text().splitlines()]
    seats = [[], []]
    for pcm, _, name in clips("hi", names=True):
        seats[next(r[-1] for r in rows if r[1] == name) == "MALE"].append(pcm)
    return [*seats, [c[0] for c in clips("ar")], [c[0] for c in clips("en")]]


def main(live: bool) -> None:
    dice, seats = random.Random(1), [[p for p in seat if len(p) > 9 * RATE] for seat in people()]
    right = total = 0.0
    counts = []
    for n in range(8):
        thirds = [np.array_split(trimmed(seat[n]) / np.abs(seat[n]).max() / 2, 3) for seat in seats]
        parts, truth, at = [], [], 0.0
        for turn in range(3):
            for who in dice.sample(range(4), 4):
                pcm = thirds[who][turn]
                parts += [pcm, np.zeros(int(GAP * RATE), np.float32)]
                truth.append((at, at + len(pcm) / RATE, who))
                at += (len(pcm) + len(parts[-1])) / RATE
        recording = np.concatenate(parts)
        chunks = np.array_split(recording, len(recording) // 1600) if live else [recording]
        tracker = SpeakerTracker(live)
        shared = np.zeros((4, 8))
        for piece in tracker.split(split_speech(tracker.listen(chunks))):
            end = piece.start + len(piece.pcm) / RATE
            for a, b, who in truth:
                shared[who, piece.speaker - 1] += max(0.0, min(b, end) - max(a, piece.start))
        right += max(sum(shared[i, p[i]] for i in range(4)) for p in itertools.permutations(range(8), 4))
        total += shared.sum()
        counts.append(int((shared.sum(0) > 0).sum()))
    print(
        f"{'live' if live else 'file'}: {right / total:.1%} of speech given to the right speaker; found {counts}, true 4"
    )


if __name__ == "__main__":
    main("live" in sys.argv)
