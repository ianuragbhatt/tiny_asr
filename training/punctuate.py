"""Copy the punctuation of the published model into the training labels. Run it from the main folder.

    uv run --no-sync python training/punctuate.py training/work/prepared/mucs/train.jsonl hi OUT.jsonl

The published model transcribes each clip. Its words are aligned with the label, and only its marks are copied, so the
words of the label never change. The marks are the full stop, the comma and the question mark, and each label ends with
a full stop or a question mark. Use the language en for English sets such as AMI.
"""

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from score import align, same  # noqa: E402

WORKERS, THREADS = 5, 4
SIGNS = '.।!?,…:;«»"“”'
HESITATIONS = set("ah eh er erm hm hmm mm oh uh um".split())
ENOUGH = 0.5  # share of the label words that the model must have heard


def _marked_words(output: str) -> list[tuple[str, str]]:
    """The words of the model in lower case, each with the mark after it, which can be empty."""
    # The model writes a file name as "weather. pm". A real sentence starts with a capital or in Devanagari.
    text = re.sub(r"\.(?=\s+[a-z])", "", output.replace("’", "'").replace("-", " "))
    found = []
    for raw in text.split():
        after = set(raw[len(raw.rstrip(SIGNS)) :])
        mark = "?" if "?" in after else "." if after & set(".।!") else "," if after & set(",…") else ""
        found.append((raw.strip(SIGNS).lower(), mark))
    return [(word, mark) for word, mark in found if word]


def punctuate(label: str, output: str) -> str | None:
    """The label with the marks of the model's output, or None if the model heard too few of its words."""
    words, heard = label.split(), _marked_words(output)
    pairs = align(words, [word for word, _ in heard])
    equal = [None not in pair and same(*pair) for pair in pairs]
    if sum(equal) < max(1, ENOUGH * sum(word not in HESITATIONS for word in words)):
        return None
    marks, end, i, j = [""] * len(words), ".", 0, 0
    for k, (word, other) in enumerate(pairs):
        i += word is not None
        j += other is not None
        mark = heard[j - 1][1] if other is not None else ""
        if not mark:
            continue
        if i == len(words) or j == len(heard):  # the label or the output has no more words: this mark ends the label
            end = "?" if mark == "?" else "."
            break
        if equal[k] or (word is not None and equal[k + 1]):
            marks[i - 1] = mark
    marks[-1] = end
    return " ".join(word + mark for word, mark in zip(words, marks))


def _load(folder: Path, lang: str) -> None:
    from tiny_asr.engine import Recognizer  # the tests do not need the engine

    global _folder, _recognizer
    _folder, _recognizer = folder, Recognizer(lang, THREADS, paragraphs=False)


def _transcribe(row: dict) -> str:
    import soundfile

    from tiny_asr.engine import join_words

    pcm, _ = soundfile.read(_folder / row["audio"], dtype="float32")
    return join_words(_recognizer.transcribe(pcm))


def main(clips: str, lang: str, out: str) -> None:
    rows = [json.loads(line) for line in Path(clips).read_text(encoding="utf-8").splitlines()]
    copied = 0
    with ProcessPoolExecutor(WORKERS, initializer=_load, initargs=(Path(clips).parent, lang)) as pool:
        with open(out, "w", encoding="utf-8") as file:
            for row, output in zip(rows, pool.map(_transcribe, rows, chunksize=16)):
                label = punctuate(row["text"], output)
                copied += label is not None
                row |= {
                    "text": label or row["text"] + ".",
                    "marks": "copied" if label else "end only",
                    "output": output,
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} clips: marks copied in {copied}, only a full stop at the end in {len(rows) - copied}")


if __name__ == "__main__":
    main(*sys.argv[1:])
