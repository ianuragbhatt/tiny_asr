"""Real transcripts of Vaani, or parts of them, and the label that each must give."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
from labels_vaani import label_of, plain, speaker  # noqa: E402


@pytest.mark.parametrize(
    ("text", "label"),
    [
        # Noise, also around speech, and the sign for a cut sentence
        ("<static_noise> और एक गाड़ी है [lip_smack]| </static_noise>", "और एक गाड़ी है"),
        ("उसके बगल में -- </noise>", "उसके बगल में"),
        ("छत मे व्हाइट {white} क-- </noise>", "छत में white"),
        ("और अ वहां उम्म हम बैठे", "और वहां हम बैठे"),
        # English, also for more words than one
        ("एक गेट{gate}भी कलर {colour} का", "एक gate भी color का"),
        ("और येलो कलर{yellow colour} की", "और yellow color की"),
        ("एक टी-शर्ट {t-shirt} और टीशर्ट {T-Shirt}", "एक t shirt और t shirt"),
        ("एक मोटर साइकिल {motorcycle} है", "एक motorcycle है"),
        ("शायद का एग्जाम {exam}", "शायद का exam"),
        # Letters
        ("यह सी_बी_आई {C_B_I} और ए.टी.एम. {A.T.M.} है", "यह cbi और atm है"),
        ("और एस बी आई {SBI} की", "और sbi की"),
        ("एक ए_सी {A_C} और एसी भी", "एक ac और ac भी"),
        ("यहाँ पर ऐ सी {A C} है", "यहाँ पर ac है"),
        ("एक एसी {A_C} और एल इ डी {L E D}", "एक ac और led"),
        # The usual spelling, from the annotator or from the list of SPRING-INX; पे is usual
        ("मिरल {मिरर} {mirror} के पास मंदिल {मंदिर}", "mirror के पास मंदिर"),
        ("यहाँ पे {पर} बहोत {بہت} लोग", "यहाँ पे बहुत लोग"),
        ("सीडी पर चढ़ो", "सीढ़ी पर चढ़ो"),
    ],
)
def test_marks_of_vaani(text, label):
    assert label_of(text) == label


@pytest.mark.parametrize(
    "text",
    [
        "और कुछ [unintelligible] गा रहा है",
        "और कुछ {unintelligible} [inaudible] है",
        "की {पोस्टर} लगी है",  # the mark is another word, not a spelling
        "नदी {river} के ऊपर",  # a translation
        "<noise> </noise>",
    ],
)
def test_clips_to_drop(text):
    assert label_of(text) is None


def test_the_plain_text_has_no_marks():
    assert plain("<noise> टाइम {time} है [breathing]").split() == ["टाइम", "है"]


def test_the_same_speaker_in_this_set_and_in_the_benchmark():
    here = "IISc_VaaniProject_M_Chandigarh_Chandigarh_anav55092cc82840_55092113301000083600_GENERIC_0547_7809_14027.wav"
    assert speaker(here) == speaker(here.removeprefix("IISc_VaaniProject_M_")) == "anav55092cc82840"
