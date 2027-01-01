"""Bring the transcripts of all training sets to one writing rule.

Hindi words are in Devanagari and English words are in lowercase Latin letters. There is no punctuation.
to_label() returns None when the text cannot be trusted, so the clip must be dropped.

For IndicVoices, pass the column `unsanitized_normalized`. There the annotators wrote the English word after its
Devanagari spelling ("टाइम [time]"), and that is safer than the word lists. Other sets only have the lists.
Vaani has such words too, with other marks. labels_vaani.py reads them.
"""

import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "bench"))
from score import sounds  # noqa: E402

NOISES = set(
    "animal baby baby_crying baby_talking barking beep bell bird_squawk breathing buzz child child_crying "
    "child_talking child_yelling children_talking children_yelling chiming clanging clanking click clicking clink "
    "clinking cough dishes door gasp hiss hmm horn hum inhaling laughter motorcycle music noise nose_blowing "
    "persistent-noise-end persistent-noise-start phone_ringing phone_vibrating popping pounding rattling ringing "
    "rustling scratching screeching sigh singing siren smack sniffing squawking squeak stammers static swallowing "
    "talking tapping throat_clearing thumping tsk ugh uh-huh uhh umm wheezing whispering whistling yelling "
    "buzzer child_laughing child_whining children footsteps groan meow sneezing sniffle snorting tone tones trill "
    "typewriter yawning".split()
)
# Tags that are also English words, so in square brackets they are the spelling of the word before them.
WORD_TAGS = {"animal", "baby", "bell", "child", "click", "door", "music", "motorcycle", "tone"}
LETTERS = dict(
    zip(
        "ए बी सी डी ई एफ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई जेड".split(),
        "abcdefghijklmnopqrstuvwxyz",
    )
)
_letter = "|".join(sorted(LETTERS, key=len, reverse=True))
_ACRONYM = re.compile(rf"(?:{_letter}){{3,}}")
_HINDI = "[\u0900-\u0963\u0971-\u097f]"
_TOKEN = re.compile(rf"({_HINDI}+)\s*\[\s*([A-Za-z][A-Za-z.'’ -]*?)\s*\]|(\S+)")
# Hindi words that are also English ones: English only if the word before or the two words after say so ("before|after").
_BESIDE = {
    "सर": ("sir", r"^(?!(?:मेर[ाे]|(?:आप|उन|उस|इन|इस)क[ाे]|हमार[ाे]|अपन[ाे]|क[ाे])\|)"  # else "head"
           r"(?!.*\|(?:(?:दर्द|में|पर|का|की|के|भारी)(?: |$)|दुख|चकरा|घूम|ऊंचा|झुक|पकड़|फट|फूट))"),
    "सेव": ("save", r"[a-z]\||\|[a-z]|फाइल\||\|(?:कर(?!ी|ेला)|किय|बटन|कैसे कर|पर (?:क्लिक|click)|की (?:गई|गयी|है|थी|हुई))"  # else "apple"
            r"|[^|]\|हो (?:ग|ज|च|न)|(?:साथ|तरह)\|ह[ोु]|\|और (?:बंद|रन|run|क्लोज|निष्पादित|एक्सिक्यूट|एक्जीक्यूट)"),
    "टू": ("to", r"(?:equals?|इक्वल|इक्वल्स|टॉक|रेज्ड)\|"),  # else "two"
    "अप": ("up", r"(?:सेट|set|setup|पॉप|pop)\||\|(?:arrow|ऐरो|एरो|down|डाउन|(?:या|और) (?:down|डाउन)|to date)"),
    "इन": ("in", r"(?:लॉग|log|जूम|zoom|साइन|sign)\|"),  # else "these"
    "ऑफ": ("of", r"[a-z]\|(?!को|कर|न |हो)|\|(?:[a-z0-9]|जीरो|बर्थ|व्यू)"),  # else "off"
    "बाइ": ("by", r"(?:\d+|[a-z]+|डिवाइडेड|मल्टीप्लाइड|मल्टिप्लाइड|लाइन|स्टेप)\|"),
    "केस": ("case", r"(?:अपर|लोअर|लोउर|कैमल|हमारे|इस|मेरे|tube|shocktube)\||\|(?:सेंसिटिव|लेटर)"),  # else "cash"
    "टेस्ट": ("test", r"(?:ऑनलाइन|online|स्टेप|step)\||\|(?:पास|कोड|केस|code|case)"),  # else "taste"
    "कोट": ("quote", r"(?:single|सिंगल|double|डबल)\|"),  # else "coat"
    "लेस": ("less", r"\|(?:दैन|than)"),
    "लैस": ("less", r"\|(?:दैन|than)"),
    "टिक": ("tick", r"\|कर(?:ें|ना|ते|ुं|ूं|ेंगे)"),
    "रीड": ("read", r"\|(?:कर|या|और (?:राइट|right|write))"),
    "ड्रा": ("draw", r"\|(?:कर|area|page|file|एरिया|पेज|फाइल)"),
}  # fmt: skip
# Clips to drop: "it it आर डी" stands in MUCS for एमएचआरडी.
_FAULT = re.compile(r"[<\[]unintelligible|it it आर डी", re.IGNORECASE)
# MUCS has these English words where a Hindi word was spoken: "the" for थे, "he" for है, "so" for सेव.
_FALSE_FRIENDS = set("the he so who we to do in she see us".split())

# The right spelling, then the wrong ones. Only spellings with one clear reading, in the text and in the output of the
# published model. prepare_spring.py and labels_vaani.py use it before to_label(), which makes "cd" of सीडी.
_SPELLINGS = """
में मे / नहीं नही नेहीं / लोगों लोगो / हमें हमे / उसमें उसमे / उनमें उनमे / हाँ हा / वहाँ वहा / जहाँ जहा / हूँ हु / करूँ करू
मैंने मेने मैने / क्योंकि क्युकी क्यूंकि क्योकि क्युकि / बहुत बहोत बोहोत बहत / वगैरह वगेरा वगैरा वगेरह / चीजें चीजे / बातें बाते
बातों बातो / तो तोह / वो वोह / पूरे पुरे / जैसे जेसे / कैसे केसे / बाकी बाकि / ऐसा एसा / ऐसे एसे / ऐसी एसी / ही हि / बीच बिच
प्रदूषण प्रदुषण प्रदुषन / जरूरी जरुरी / जरूरत जरुरत / जरूर जरुर / दूसरे दुसरे / ऊपर उपर / नीचे निचे / कारण कारन / चुका चूका
देशों देशो / लाखों लाखो / दोनों दोनो / तीनों तीनो / साढ़े साडे / बढ़िया बडिया / अलावा आलावा / उन्होंने उन्होने / इन्होंने इन्होने
तरीके तरिके / जाएंगे जाएगे / घूमने घुमने / ऊर्जा उर्जा / स्वास्थ्य स्वास्थ / सीखने सिखने / बैठ बेठ / प्रतीक प्रतिक / पीने पिने
धूप धुप / ज्यादा जादा / आदि अदि / सीढ़ी सीडी
"""
RIGHT = {
    wrong: right
    for entry in re.split(r"[/\n]", _SPELLINGS)
    if entry
    for right, *all_ in [entry.split()]
    for wrong in all_
}


def _key(word: str) -> str:
    """One form for spelling variants: one sign for nasal sounds, and no nukta except in ड़ and ढ़, which are own sounds."""
    word = re.sub("(?<![डढ])़", "", unicodedata.normalize("NFD", word)).replace("ँ", "ं")
    return re.sub("[ङञणनम]्(?=[क-भ])", "ं", word)


ENGLISH = {}  # Devanagari key: English word
HINDI, _KNOWN = set(), set()  # Hindi words that annotators wrote in Latin letters, and all listed English words
for _file in Path(__file__).parent.glob("labels*.txt"):
    for _line in _file.read_text(encoding="utf-8").splitlines():
        _word, *_spellings = (part.replace("_", " ") for part in _line.split())
        if _word == "=":
            HINDI.update(map(_key, _spellings))
        elif _word != "#":
            _KNOWN.add(_word)
            ENGLISH.update({_key(spelling): _word for spelling in _spellings})
_PHRASE = re.compile(rf"(?<!\S)(?:{'|'.join(k for k in ENGLISH if ' ' in k)})(?!\S)")


def _annotated(word: str, english: str) -> str | None:
    """The spelling for a word that an annotator marked as English. None if the mark belongs to another word."""
    key, english = _key(word), re.sub("[ .-]+", " ", english.lower().replace("’", "'")).strip()
    if key in HINDI or re.search("(?:ों|ओं|ें|ियां)$", key):
        return word
    if len(english) == 1:
        return english
    alike = any(
        SequenceMatcher(None, a, b).ratio() >= 0.6 for a in sounds(word) for b in sounds(english.replace(" ", ""))
    )
    if key in ENGLISH and not (alike and english in _KNOWN):
        return ENGLISH[key]
    if english in WORD_TAGS and not alike:
        return word
    return english if alike else None


def _plain(word: str, before: str = "", after: str = "") -> str:
    key = _key(word)
    if key in _BESIDE:
        english, pattern = _BESIDE[key]
        return english if re.search(pattern, f"{_key(before)}|{_key(after)}".lower()) else word
    if _ACRONYM.fullmatch(key):
        return "".join(LETTERS[name] for name in re.findall(_letter, key))
    return ENGLISH.get(key, word)


def _clean(text: str) -> str | None:
    """The text without noise tags and punctuation. None if a sign in it was spoken in a way that we cannot know."""
    tags = [tag.lower() for tag in re.findall(r"<([^<>]*)>", text)]
    if any(tag not in NOISES for tag in tags):
        return None
    text = re.sub("<[^<>]*>", " ", text)
    text = re.sub(r"\[([^\[\]]*)\]", lambda m: " " if m[1].lower() in NOISES - WORD_TAGS else m[0], text)
    text = re.sub(rf"-(?={_HINDI}+\s*\[)", "", text)  # एक्स-रे [X-ray]
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)
    text = re.sub(rf"(?<={_HINDI}):(?={_HINDI})|(?<=[तशछ]):(?!\S)|(?<=पुन):(?!\S)|(?<=प्राय):(?!\S)", "ः", text)
    text = re.sub(r"(?<=[\u0901\u0902\u093e-\u094c])ः(?!\S)", " ", text)
    text = re.sub(r"(?<!\S)([A-Za-z])\.(?:\s+(?=[A-Za-z]\.)|(?!\S))", r"\1", text)
    text = re.sub(r"^\s*\*\s", " ", text)
    return re.sub(r"[।॥,?!;:\"“”‘()…–—-]|\.(?!\w)|(?<!\w)['’]|['’](?!\w)", " ", text)


def _number_lost_its_point(text: str) -> bool:
    """MUCS writes version 3.3.4 as 334 and 12.04 as 1204."""
    if re.search(r"(?:version|वर्जन|संस्करण) \d\d", text):
        return True
    numbers = re.findall(r"\d+", text)
    return any(
        (n[0] == "0" and len(n) > 1) or (len(n) > 2 and int(n) % 100 and not 1900 <= int(n) < 2030) for n in numbers
    )


def to_label(text: str) -> str | None:
    """The training label for a transcript, or None if the clip must be dropped."""
    text = unicodedata.normalize("NFC", re.sub("[\u200b-\u200d\ufeff]", "", text))
    if _FAULT.search(text):
        return None
    text = _clean(text)
    if text is None or _number_lost_its_point(text):
        return None
    words, hindi = [], []
    tokens = [match.groups() for match in _TOKEN.finditer(_PHRASE.sub(lambda m: ENGLISH[m[0]], text))]
    raw = ["", *(spelled or plain for spelled, _, plain in tokens), ""]
    for i, (spelled, english, plain) in enumerate(tokens):
        if plain and not re.fullmatch(rf"{_HINDI}+|[A-Za-z0-9'’]+", plain):
            return None
        word = _annotated(spelled, english) if spelled else _plain(plain, raw[i], " ".join(raw[i + 2 : i + 4]))
        if word is None:
            return None
        letter = bool(spelled) and len(word) == 1
        if letter and words and words[-1][1]:
            words[-1] = (words[-1][0] + word, True)
        else:
            words.append((word.lower().replace("’", "'"), letter))
            hindi.append(bool(re.match(_HINDI, spelled or plain)))
    label = [word for word, _ in words]
    if any(hindi) and _wrong_word(label, hindi):
        return None
    return " ".join(label) or None


def _wrong_word(label: list[str], hindi: list[bool]) -> bool:
    """MUCS has two faults: an English word in place of a Hindi one, and one spoken word written in both scripts."""
    for i, word in enumerate(label):
        if word in _FALSE_FRIENDS and not hindi[i] and all(hindi[max(0, i - 1) : i] + hindi[i + 1 : i + 2]):
            return True
        if i and word == label[i - 1] and hindi[i] != hindi[i - 1]:
            return True
    return False
