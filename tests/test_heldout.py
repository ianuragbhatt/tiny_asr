import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[1] / "training" / part) for part in ("checks", ".")]
from heldout import differences, kept, marks, measure, rate, verdict  # noqa: E402
from make_mix import PIECE, first, pieces, usable  # noqa: E402


def clip(k: int, text: str, **more) -> dict:
    return {"id": str(k), "text": text, "speaker": str(k % 10), "marks": "copied", "duration": 3.0} | more


def test_marks_are_compared_at_the_same_word_and_at_the_end():
    counts = marks("हाँ, यह meeting कल है?", "हाँ, यह मीटिंग, कल थी?")
    assert counts == Counter({(",", "right"): 1, (",", "extra"): 1, ("?", "right"): 1})
    assert marks("ठीक है.", "ठीक है") == Counter({(".", "lost"): 1})
    assert marks("ठीक है.", "") == Counter({(".", "lost"): 1})


def test_wrong_labels_and_other_ways_to_write_numbers_are_left_out():
    rows = [
        clip(1, "एक सौ बासठ में."),
        clip(2, "ठीक है भाई."),
        clip(3, "ठीक है.", marks="end only"),
        clip(4, "version 32."),
        clip(5, "अब आगे चलते हैं.", marks="end only"),
    ]
    published = {"1": "162 में.", "2": "ठीक है भाई.", "3": "और.", "4": "version 32.", "5": ""}
    new = published | {"5": "अब आगे चलो."}
    assert [row["id"] for row in kept("mucs", rows, published, new)] == ["2", "5"]
    assert [row["id"] for row in kept("mucs", rows, published, published)] == ["2"]
    assert [row["id"] for row in kept("ami", rows, published, new)] == ["2", "3", "5"]


def test_speech_that_the_label_leaves_out_is_no_error_in_sets_with_such_labels():
    rows, found = [clip(1, "ठीक है भाई.")], {"1": "अब हम आगे चलो. ठीक है."}
    assert rate(measure(rows, found, gaps=True)["forgiving"]) == 1 / 3
    assert rate(measure(rows, found)["forgiving"]) == 5 / 3
    assert rate(measure(rows, {"1": "अब तो ठीक है भाई."}, gaps=True)["forgiving"]) == 2 / 3


def judged(new: str, old: str, fleurs: str = "यह ठीक बात है.") -> dict[str, bool]:
    """The checks for a model that writes `new` where the published model writes `old`."""
    said = "यह ठीक बात है."
    chosen = {name: [clip(k, said) for k in range(40)] for name in ("mucs", "indicvoices", "fleurs")}
    ours = {name: new for name in chosen} | {"fleurs": fleurs}
    found = {name: measure(rows, dict.fromkeys(map(str, range(40)), ours[name])) for name, rows in chosen.items()}
    base = {name: measure(rows, dict.fromkeys(map(str, range(40)), old)) for name, rows in chosen.items()}
    moves = {n: differences(rows, found[n]["forgiving"], base[n]["forgiving"]) for n, rows in chosen.items()}
    marked = Counter({(sign, "right"): 9 for sign in ".,?"})
    return {text.split(":")[0]: passed for text, passed in verdict(chosen, found, base, moves, marked)}


def test_only_a_clear_gain_without_a_loss_elsewhere_passes():
    assert all(judged("यह ठीक बात है.", "यह ठीक रात है.").values())
    same = judged("यह ठीक रात है.", "यह ठीक रात है.")
    assert not same["average"] and not same["indicvoices"] and same["worst set"]
    assert not judged("यह ठीक बात है.", "यह ठीक रात है.", fleurs="यह सात रात है.")["worst set"]
    assert not judged("यह ठीक बात है", "यह ठीक रात है.")["ends with a mark"]


def test_an_english_word_in_hindi_letters_is_no_error():
    scores = measure([clip(1, "यह meeting है.")], {"1": "यह मीटिंग है."})
    assert rate(scores["forgiving"]) == 0 and np.isclose(rate(scores["exact"]), 1 / 3)


def test_the_mix_takes_the_hours_that_were_asked_and_no_wrong_label():
    rows = [clip(k, "हाँ.", duration=1800.0) for k in range(5)] + [clip(9, "हाँ.", duration=0.9)]
    assert len(first(usable("ami", rows), 1.0)) == 2
    assert len(usable("ami", rows)) == 5
    assert usable("mucs", [clip(1, "हाँ.", marks="end only")]) == []


def test_joined_pieces_hold_one_voice_and_are_not_too_long():
    rows = [clip(k, "हाँ.", voice=f"{k % 3}", duration=1.0 + k % 9) for k in range(300)]
    groups = pieces(rows, random.Random(1))
    assert sorted(int(row["id"]) for group in groups for row in group) == list(range(300))
    assert all(len({row["voice"] for row in group}) == 1 for group in groups)
    assert max(sum(row["duration"] for row in group) for group in groups) <= PIECE[1]
    assert np.mean([len(group) for group in groups]) > 2
