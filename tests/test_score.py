import pytest
from score import align, count, like_reference, same, words

SAME = """meeting मीटिंग|file फ़ाइल|file फाइल|click क्लिक|project प्रोजेक्ट|manager मैनेजर|budget बजट|phone फोन|school स्कूल
change चेंज|window विंडो|download डाउनलोड|software सॉफ्टवेयर|computer कंप्यूटर|option ऑप्शन|light लाइट|team टीम|server सर्वर
video वीडियो|button बटन|page पेज|data डेटा|google गूगल|get गेट|box बॉक्स|the द|check चेक|डाउनलोड download"""
DIFFERENT = "meeting बैठक|file फ़ोन|click कॉपी|budget बजाना|phone पेन|time team|हम हमें|है हैं|की का|server सेवा|open बंद"


@pytest.mark.parametrize("pair", SAME.replace("\n", "|").split("|"))
def test_same_word_in_two_scripts(pair):
    assert same(*(words(w)[0] for w in pair.split()))


@pytest.mark.parametrize("pair", DIFFERENT.split("|"))
def test_different_words(pair):
    assert not same(*(words(w)[0] for w in pair.split()))


def test_hindi_spelling_variants():
    for pair in ("गयी गई", "लम्बा लंबा", "हिन्दी हिंदी", "ज़्यादा ज्यादा", "हूँ हूं", "गये गए"):
        assert same(*pair.split())


def test_errors_are_counted_by_kind():
    score = count(align(words("कल की meeting postpone हो गई"), words("कल मीटिंग पोस्टपोन हो गयी थी।")))
    assert (score.total, score.wrong, score.missed, score.added) == (6, 0, 1, 1)
    assert count(align(words("कल meeting है"), words(""))).rate == 1, "a clip with no output"


@pytest.mark.parametrize(
    ("reference", "output"),
    [
        ("dropdown पर click", "drop down पर क्लिक"),
        ("drop down पर", "dropdown पर"),
        ("अलग अलग", "अलग अलग"),
        ("हो कर", "होकर"),
    ],
)
def test_joined_and_split_words(reference, output):
    reference = words(reference)
    assert count(align(reference, like_reference(reference, words(output)))).rate == 0


def test_joining_does_not_hide_errors():
    reference = words("वह घर गया")
    assert count(align(reference, like_reference(reference, words("वह घर पर गया था")))).rate == pytest.approx(2 / 3)


def test_words_of_different_scripts_are_not_joined():
    reference = words("उस समय Greenland में")
    assert like_reference(reference, reference) == reference
    assert like_reference(words("उस समय ग्रीनलैंड में"), reference) == reference
