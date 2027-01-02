import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from drop_early import stops_early  # noqa: E402


@pytest.mark.parametrize(
    "label, output, early",
    [
        ("यहाँ board पे कुछ लिखा हुआ.", "यहाँ board पे कुछ लिखा हुआ है.", True),
        ("यहाँ board पे कुछ लिखा हुआ है.", "यहाँ board पे कुछ लिखा हुआ है.", False),
        ("एक मंदिर दिखाई दे रहा है.", "और एक मंदिर दिखाई दे रहा है.", False),  # a word before the label is no early stop
        ("एक मंदिर दिखाई दे रहा है.", "एक मंदिर दिखाई दे.", False),  # the model lost the end, and the label has it
        ("एक मंदिर है.", "", False),
    ],
)
def test_label_that_stops_before_the_speech(label, output, early):
    assert stops_early(label, output) is early
