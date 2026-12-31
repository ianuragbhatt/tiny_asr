"""Real transcripts, or parts of them, and the label that each must give."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
from labels import to_label  # noqa: E402


@pytest.mark.parametrize(
    ("text", "label"),
    [
        # English words in Devanagari, also with another spelling of the same sound
        ("फिलहाल normal टैब चुनित हैं", "फिलहाल normal tab चुनित हैं"),
        ("फ़ाइल और फाइल", "file और file"),
        ("क्योंकि मार्केट [market] में यही दाम चल रहा है", "क्योंकि market में यही दाम चल रहा है"),
        # The annotator knows which word it is
        ("बस [bus] का टिकट [ticket] बस इतना", "bus का ticket बस इतना"),
        ("चेक [cheque] जमा करना है", "cheque जमा करना है"),
        # A typing error of the annotator, and a mark that belongs to another word
        ("रोड [raod] पर", "road पर"),
        ("पासबुक [balance]", "passbook"),
        # Letters and abbreviations
        ("मेरे ई [E] पी [P] एफ़ [F] ओ [O] का", "मेरे epfo का"),
        ("भारत सरकार के एमएचआरडी के आईसीटी", "भारत सरकार के mhrd के ict"),
        ("आई आई टी बॉम्बे", "iit बॉम्बे"),
        ("USE THE T. V. IT'S", "use the tv it's"),
        # The words beside it decide
        ("file को सेव करें और सेव पर click करें", "file को save करें और save पर click करें"),
        ("y इज़ इक्वल टू सिंगल कोट", "y is equal to single quote"),
        ("डेट ऑफ़ बर्थ और 2 बाइ 9", "date of बर्थ और 2 by 9"),
        ("अप ऐरो की दबाएं और लॉग इन करें", "up arrow की दबाएं और log in करें"),
        # Noise and punctuation
        ("ठीक [noise] है <inhaling> कितना-कितना?", "ठीक है कितना कितना"),
        ("एक्स-रे [X-ray]", "x ray"),
        ("इसे सीखाः और छ: बजे टाइप करें: ls", "इसे सीखा और छः बजे type करें ls"),
        ("क्या यह कार्य कर रहा है\u200d।", "क्या यह कार्य कर रहा है"),
        # Hindi words that annotators wrote in Latin letters, and numbers, stay
        ("पनीर [paneer] और आधार [Aadhar] कंपनियों [companies]", "पनीर और आधार कंपनियों"),
        ("2 और 300 और 2011 और १०", "2 और 300 और 2011 और 10"),
    ],
)
def test_one_writing_rule(text, label):
    assert to_label(text) == label
    assert to_label(label) == label


@pytest.mark.parametrize(
    "text",
    [
        "मेरे सर में दर्द है",  # सर is "head" here, not "sir"
        "खेत में कोड़ जोताई",  # not "code"
        "चैन से बैठो और लेट जाओ",  # not "chain" and "late"
        "वन विभाग में पुल है",  # not "one" and "pull"
        "इन फ़ाइलों को देखें",  # English word with a Hindi ending
        "बस पर पास की पे",
        "दो दर्जन सेव और अनार सेव हो",  # "apple", not "save"
        "यह ऑफ़ करें",  # "off", not "of"
        "इन दो लोगों से अप अपने बारे में",  # not "in" and "up"
    ],
)
def test_hindi_words_stay(text):
    assert to_label(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "<noise>",
        "वह <unintelligible> गया",
        "एलक्स [Alux} को",
        "संशोधन the जाने के बाद भी",  # "the" was typed for a Hindi word
        "सरकार के it it आर डी के",  # stands for एमएचआरडी
        "अब कुकीcookie को देखें",
        "ह्यू hue और क्लास class",  # one spoken word, written twice
        "ubuntu लिनक्स version 1204",  # 12.04
        "qgis वर्जन 18",
        "ctrl + s दबाएं",
        "opacity को 70% करें",
        "contact @spokentutorial org पर लिखें",
    ],
)
def test_clips_to_drop(text):
    assert to_label(text) is None
