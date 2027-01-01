"""Read the transcripts and the file names of Vaani (ARTPARK-IISc/Vaani-transcription-part). prepare_data.py uses it.

The annotators wrote noise in <> and [], and what a word means after it in {}: the English word ("बाइक {bike}"), or
the usual spelling ("मंदिल {मंदिर}"). A cut sentence ends with "--". The same people made Vaani-Benchmark-V1.0,
with clips and speakers of this set. The set names no speakers, but the audio file names hold the speaker's code.
"""

import re
import unicodedata
from difflib import SequenceMatcher

import pyarrow.parquet as parquet
from labels import _HINDI, LETTERS, RIGHT, _annotated, _key, _letter, to_label
from score import sounds

_MARKS = re.compile(r"\{[^{}]*\}|<[^<>]*>|\[[^\[\]]*\]")  # as NOT_SPEECH in bench/public.py
_UNHEARD = re.compile(r"[<\[{][^<>\[\]{}]*(?:intell|audib)", re.IGNORECASE)
_NOISE = re.compile(r"<[^<>]*>|\[[^\[\]]*\]|\{[^{}]*(?:inhal|exhal|breath|noise)[^{}]*\}", re.IGNORECASE)
_URDU = re.compile(r"\{[^{}]*[\u0600-\u06ff][^{}]*\}")
_CUT_WORD = re.compile(r"(?<!\S)(?![आएवन])[अ-ह]\s*--")  # one letter of a word: "व्हाइट क--"
_HESITATION = re.compile(r"(?<!\S)(?:अ+[ःंह]?|उह|[अउ]?(?:म्)+म*|[अउ]म|ह(?:म्)+म*)(?![^\s-])(?!\s*\{)")
_USUAL = re.compile(rf"({_HINDI}+)\s*\{{\s*({_HINDI}[^{{}}]*?)\s*\}}")
_WORD = rf"(?:{_HINDI}|_)+"
_ENGLISH = re.compile(rf"({_WORD}(?:[\s-]+{_WORD})*)\s*\{{([^{{}}]*[A-Za-z][^{{}}]*)\}}")
_UNMARKED = re.compile(rf"{_HINDI}+(?!{_HINDI})(?!\s*\[)")
_SPELLING = {wrong: right for wrong, right in RIGHT.items() if wrong != "एसी"}  # here it is an air conditioner

_SMALL_WORDS = set(
    "का के की को कि से सी सा में है हैं पे पर एक और ये यह वो जो जोकि भी तो कुछ दो".split()
)  # no part of an English word


def _usual(match: re.Match) -> str:
    """The usual spelling, as in the other sets. They write पे too, so "पे {पर}" stays पे."""
    spoken, usual = match.groups()
    if spoken.endswith("पे") and usual.endswith("पर"):
        return spoken
    alike = SequenceMatcher(None, _key(spoken), _key(usual)).ratio() >= 0.5
    return usual if alike else match[0]  # maybe another word. The sign { that stays makes to_label() drop the clip.


def _letters(word: str) -> str:
    """The English letters that a word names, also in the spellings ऐ, सि, यु and एम्. Empty if it is no such word."""
    key = _key(word.replace("_", "")).translate(str.maketrans("ऐइिु", "एईीू")).removesuffix("्")
    return (
        "".join(LETTERS[name] for name in re.findall(f"({_letter})(?=(?:{_letter})*$)", key))
        if re.fullmatch(f"(?:{_letter})+", key)
        else ""
    )


def _alike(word: str, english: str) -> float:
    return max(SequenceMatcher(None, a, b).ratio() for a in sounds(word) for b in sounds(english))


def _may_join(words: list[str], english: str) -> bool:
    starts = any(b.startswith(a) for a in sounds(words[0]) for b in sounds(english))
    return starts and not _SMALL_WORDS.intersection(words)


def _belongs(word: str, english: str) -> bool:
    return _letters(word) == english if len(english) == 1 else _annotated(word, english) is not None


def _english(match: re.Match) -> str:
    """ "रेड कलर {red colour}" becomes "रेड [red] कलर [color]" as in IndicVoices, and "सी_बी_आई {C_B_I}" becomes "cbi"."""
    spoken = re.split(r"[\s-]+", match[1])
    english = re.findall(r"[a-z0-9']+", match[2].lower().replace("colour", "color"))  # the other sets have "color"
    joined, count = "".join(english), len(english)
    apart = len(joined) == count  # the annotator wrote letter by letter, which counts more than the Hindi spelling
    for n in range(1, min(len(spoken), len(joined)) + 1):
        named = [_letters(word) for word in spoken[-n:]]
        if all(named) and ("".join(named) == joined or (apart and count > 1 and len("".join(named)) == count)):
            return " ".join([*spoken[:-n], joined, ""])
    if apart and (count > 1 or "_" in spoken[-1]):
        whole = spoken[-1].strip("_").count("_") == count - 1
        return " ".join([*spoken[:-1], joined, ""]) if whole else match[0]  # the sign { makes to_label() drop the clip
    pairs = list(zip(spoken[-count:], english))
    if 1 < count == len(pairs) and all(_belongs(*pair) for pair in pairs):
        return " ".join([*spoken[:-count], *(f"{word} [{piece}]" for word, piece in pairs)])
    n, best = 1, _alike(spoken[-1], joined) + 0.1  # more words than one only when they fit clearly better
    for more in range(2, min(len(spoken), count + 1) + 1):
        if _may_join(spoken[-more:], joined) and (fit := _alike("".join(spoken[-more:]), joined)) > best:
            n, best = more, fit
    return " ".join([*spoken[:-n], f"{''.join(spoken[-n:])} [{' '.join(english)}]"])


def label_of(text: str) -> str | None:
    """The training label for a transcript, or None if the clip must be dropped."""
    text = unicodedata.normalize("NFC", re.sub("[\u200b-\u200d\ufeff]", "", text))
    if _UNHEARD.search(text):
        return None
    text = re.sub("([ँं])[ँं]+", r"\1", _URDU.sub(" ", _NOISE.sub(" ", text)))
    text = re.sub(r"--+|[|.।]", " ", _CUT_WORD.sub(" ", text))
    text = _ENGLISH.sub(_english, _USUAL.sub(_usual, _HESITATION.sub(" ", text))).replace("_", "")
    return to_label(_UNMARKED.sub(lambda word: _SPELLING.get(word[0], word[0]), text))


def plain(text: str) -> str:
    """The transcript without its marks, as bench/public.py reads the texts of the benchmark."""
    return _MARKS.sub(" ", text)


def speaker(file_name: str) -> str:
    """The code in PLACE_DISTRICT_CODE_SESSION_IMAGE_NUMBER_START_END.wav. This set has IISc_VaaniProject_X_ before it."""
    return file_name.split("_")[-6]


def benchmark_speakers() -> frozenset[str]:
    import public  # imports the laptop package, which the tests do not need

    files = sorted((public.DATA / "public/vaani-hi").rglob("*.parquet"))
    names = [
        row["audio"]["path"] for file in files for row in parquet.ParquetFile(file).read(["audio.path"]).to_pylist()
    ]
    return frozenset(map(speaker, names))
