"""Real labels with what the published model wrote for the same clip."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
from punctuate import punctuate  # noqa: E402


@pytest.mark.parametrize(
    ("label", "output", "marked"),
    [
        # The words, the spelling and the small letters of the label stay, also when the model uses the other script
        (
            "हाँ sir तो sir आपके यहाँ से मुझे तीन ticket book करनी थी",
            "हाँ सर, तो सर आपके यहाँ से मुझे तीन टिकट बुक करनी थी.",
            "हाँ sir, तो sir आपके यहाँ से मुझे तीन ticket book करनी थी.",
        ),
        ("we can't won't", "We can’t. Won’t!", "we can't. won't."),
        ("मेरे idbi bank खाते की शेष राशि क्या है", "मेरी IDPI बैंक खाते की शेष राशि क्या है?", "मेरे idbi bank खाते की शेष राशि क्या है?"),
        ("ठीक है भैया मैं आता हूँ", "ठीक है भैया। मैं आता हूँ।", "ठीक है भैया. मैं आता हूँ."),
        # A pause that the model writes as dots is a comma inside the label and a full stop at its end
        (
            "mm that should be oh wait it's an observatory",
            "That should be… Oh, wait, it's an observatory…",
            "mm that should be, oh, wait, it's an observatory.",
        ),
        # The model misheard the word before the mark, but it agrees on the next one
        ("my family guy dvd but we don't need to", "My family guy TV, but we don't need to.", "my family guy dvd, but we don't need to."),
        # The model wrote a number in digits, and the next word is a number too: the place of the mark is not certain
        (
            "only ten percent fifty percent of people only use ten percent of the buttons",
            "Only 10%, 50% of people only use 10% of the buttons.",
            "only ten percent fifty percent of people only use ten percent of the buttons.",
        ),
        ("बार बार", "बार-बार?", "बार बार?"),
        # A mark on words that the label does not have
        ("महिला doctor कहती है कि", "क्या तरीका पूछती है, महिला डॉक्टर कहती है कि.", "महिला doctor कहती है कि."),
        # The model goes on after the label, stops before its end, or writes no mark at the end
        ("और end रंग को लाल से बदलेंगे", "और end रंग को लाल से बदलेंगे. Ok पर.", "और end रंग को लाल से बदलेंगे."),
        ("that's enough right", "That's enough, right? Okay.", "that's enough, right?"),
        ("can you get it printed with a design um", "Can you get it printed with a design?", "can you get it printed with a design um?"),
        ("yeah but the line goes over the end", "Yeah, but the line goes over there and", "yeah, but the line goes over the end."),
        # A full stop inside a file name
        ("इस module file weather dot pm को प्रयोग करेंगे", "इस module file weather. pm को प्रयोग करेंगे.", "इस module file weather dot pm को प्रयोग करेंगे."),
    ],
)  # fmt: skip
def test_only_the_marks_of_the_model_are_copied(label, output, marked):
    assert punctuate(label, output) == marked


@pytest.mark.parametrize("output", ["", "और फिर आपको यह", "निम्न link पर उपलब्ध video."])
def test_no_marks_from_an_output_that_does_not_match_the_label(output):
    assert punctuate("bezier tool चुनें और एक arrow बनाएं", output) is None


def test_hesitations_do_not_count_as_words_that_the_model_missed():
    label = "uh the uh uh speech recognition um uh seems uh um good"
    assert punctuate(label, "The speech recognition seems good.") == label + "."
