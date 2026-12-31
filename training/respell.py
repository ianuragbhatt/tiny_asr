"""Take the spelling of the published model where a label differs from it only in easily confused signs.

    uv run --no-sync python training/respell.py training/work/prepared/spring/train.filtered.jsonl ...

Run it from the main folder, after punctuate.py. It writes train.spelled.jsonl beside each input, with the same clips and
the same fields. A word changes only if the published model heard the same word at the same place, for example की in
"सोचा की" becomes कि. Words are never added, removed or changed to another word, and English words stay as they are.
"""

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from prepare_data import write_part  # noqa: E402
from punctuate import SIGNS, _marked_words  # noqa: E402
from score import align, same, spelling  # noqa: E402

WORKERS = 6
_HINDI = re.compile("[\u0900-\u0963\u0971-\u097f]+")
_LONG_TO_SHORT = str.maketrans("ीूईऊ", "िुइउ", "ं")
# The model often writes है for हैं and the reverse, so the word before must show which one is right.
_NEEDS_BEFORE = {
    ("है", "हैं"): re.compile(".*ते|रहे|चुके|गए|गये|हुए|हुये"),
    ("हैं", "है"): re.compile(".*ता|रहा|चुका|गया|हुआ"),
}
_ONE_OR_MANY = re.compile(".*[^ह]ी|.*ई|रही")  # थी or थीं, होगी or होंगी: the model often picks the wrong one
_MODEL_IS_WRONG = re.compile("सिल.*|पूड़ी|पूड़ियाँ|पूड़ियां")  # "to sew" becomes "to seal", and the bread a small packet


@lru_cache(None)
def _signs_removed(word: str) -> str:
    return spelling(word).translate(_LONG_TO_SHORT)


@lru_cache(None)
def _alike(a: str, b: str) -> bool:
    return same(a, b) or _signs_removed(a) == _signs_removed(b)


@lru_cache(None)
def _is_spelling(word: str, heard: str) -> bool:
    """Whether the model's word can replace the label's word."""
    if not (_HINDI.fullmatch(word) and _HINDI.fullmatch(heard) and _signs_removed(word) == _signs_removed(heard)):
        return False
    added = spelling(heard).count("ं") - spelling(word).count("ं")
    # The model often loses a nasal sign, so none may go.
    fits = added == 0 or (added > 0 and not _ONE_OR_MANY.fullmatch(word)) or (word, heard) in _NEEDS_BEFORE
    return fits and not _MODEL_IS_WRONG.fullmatch(word)


def respell(label: str, output: str) -> str:
    """The label with the model's spelling of the words that both have. The marks after the words stay."""
    words = label.split()
    bare = [word.rstrip(SIGNS) for word in words]
    pairs = align(bare, [word for word, _ in _marked_words(output)], _alike)
    agreed = [True] + [None not in pair and _alike(*pair) for pair in pairs] + [True]
    i = -1
    for k, (word, heard) in enumerate(pairs, 1):
        i += word is not None
        if word is None or heard is None or not _is_spelling(word, heard):
            continue
        before = _NEEDS_BEFORE.get((word, heard))
        if before and not (i and before.fullmatch(bare[i - 1])):
            continue
        # The two can line up by chance where the model skipped a word, so here the words on both sides must agree too.
        if (word, heard) == ("कि", "की") and not (agreed[k - 1] and agreed[k + 1]):
            continue
        words[i] = heard + words[i][len(word) :]
    return " ".join(words)


def _respell_line(line: str) -> dict:
    row = json.loads(line)
    return row | {"text": respell(row["text"], row["output"])}


def main(*files: str) -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        for file in map(Path, files):
            with open(file, encoding="utf-8") as lines:
                rows = list(pool.map(_respell_line, lines, chunksize=400))
            write_part(file.with_name(file.name.split(".")[0] + ".spelled.jsonl"), rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
