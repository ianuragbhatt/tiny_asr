"""Error rate of a model on the clips of the smoke test. Run it from the main folder, not in the container.

uv run python training/checks/smoke_wer.py                                                  the published model
TINYASR_MODELS=training/work/exp/smoke-100 uv run python training/checks/smoke_wer.py       your model
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile

from tiny_asr.engine import Recognizer, join_words

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from score import align, count, like_reference, words  # noqa: E402

CLIPS = ROOT / "training/work/smoke"
JOBS = 4


def transcribe(rows: list[dict]) -> list[tuple[str, str]]:
    model = Recognizer("hi", 3, paragraphs=False)
    audio = (soundfile.read(CLIPS / row["audio"], dtype="float32")[0] for row in rows)
    return [(row["text"], join_words(model.transcribe(pcm))) for row, pcm in zip(rows, audio)]


if __name__ == "__main__":
    for name, files in (("trained on", ("a", "b")), ("held out", ("dev",))):
        rows = [json.loads(line) for file in files for line in (CLIPS / f"{file}.jsonl").open()]
        with ProcessPoolExecutor(JOBS) as pool:
            parts = pool.map(transcribe, [rows[i::JOBS] for i in range(JOBS)])
        texts = [(words(said), words(heard)) for part in parts for said, heard in part]
        exact = count([pair for said, heard in texts for pair in align(said, heard, str.__eq__)], str.__eq__)
        forgiving = count([pair for said, heard in texts for pair in align(said, like_reference(said, heard))])
        empty = sum(not heard for _, heard in texts)
        print(f"{name}: {len(texts)} clips, exact {exact.rate:.1%}, forgiving {forgiving.rate:.1%}, {empty} empty")
