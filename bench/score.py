"""Compare words of mixed Hindi and English text.

Two ways to compare:

- exact: only case, punctuation and Unicode form are ignored.
- forgiving: Hindi spelling variants are the same word, so is an English word written in Hindi letters
  ("meeting" and "मीटिंग"), and so is a word written in two parts ("drop down" and "dropdown"). MUCS 2021 calls this
  idea transliterated WER (arXiv 2104.00235).

Words in different scripts are compared by their consonants, so a few wrong words can pass, such as "time" for "टीम".
Words in the same script are never compared that way.
"""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from whisper_normalizer.english import EnglishTextNormalizer

LATIN = re.compile(r"[a-z]")
_LATIN_RUN = re.compile(r"[A-Za-z0-9'’$%£€@&.,:/-]+(?:\s+[A-Za-z0-9'’$%£€@&.,:/-]+)*")
_english = EnglishTextNormalizer()

# Consonants that sound alike across the two scripts share one letter: t (त ट द ड), s (स श ज च), n (न म and nasals).
_HINDI = {}
for _letters, _sound in (
    ("कख", "k"), ("गघ", "g"), ("चछजझसशष", "s"), ("टठडढतथदध", "t"), ("नणमञङंँ", "n"),
    ("प", "p"), ("फ", "f"), ("बभ", "b"), ("रऋृ", "r"), ("लळ", "l"), ("व", "v"), ("ह", "h"),
):  # fmt: skip
    for _letter in _letters:
        _HINDI[_letter] = _sound
_ENGLISH_SPELLING = (
    (r"^kn", "n"), (r"^wr", "r"), (r"wh", "w"), (r"sch", "sk"), (r"tch|ch|sh|dge", "s"), (r"[ts]ion", "sn"), (r"ph", "f"),
    (r"igh", "i"), (r"ck", "k"), (r"mb$", "m"), (r"qu", "kv"), (r"x", "ks"), (r"c(?=[eiy])", "s"), (r"[cq]", "k"),
    (r"w(?![aeiou])", ""), (r"w", "v"), (r"[zj]", "s"), (r"d", "t"), (r"th", "t"), (r"m", "n"),
)  # fmt: skip


def words(text: str) -> list[str]:
    """Words with case, punctuation and English contractions made regular. Hindi spelling is kept."""
    text = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)
    text = _LATIN_RUN.sub(lambda m: f" {_english(m.group())} ", text)
    return "".join(" " if unicodedata.category(c)[0] in "PSC" else c.lower() for c in text).split()


@lru_cache(None)
def spelling(word: str) -> str:
    """One form for the common spelling variants of a Hindi word."""
    word = word.replace("़", "").replace("ँ", "ं")
    word = re.sub("[ङञणनम]्(?=[क-भ])", "ं", word)
    return re.sub("य([ीेी])", lambda m: {"ी": "ई", "े": "ए"}[m.group(1)], word)


@lru_cache(None)
def sounds(word: str) -> frozenset[str]:
    """Consonant skeletons. English "g" before e, i or y has two readings."""
    if not LATIN.search(word):
        return frozenset({_squeeze("".join(_HINDI.get(c, "") for c in word.replace("ज्ञ", "ग")))})
    found = set()
    for soft in ("g", "s"):
        skeleton = re.sub(r"g(?=[eiy])", soft, word)
        for pattern, sound in _ENGLISH_SPELLING:
            skeleton = re.sub(pattern, sound, skeleton)
        found.add(_squeeze(re.sub(r"[^kgstnpfbrlvh]", "", skeleton)))
    return frozenset(found)


def _squeeze(text: str) -> str:
    return re.sub(r"(.)\1+", r"\1", text)


@lru_cache(None)
def same(a: str, b: str) -> bool:
    if a == b:
        return True
    if a.isdigit() or b.isdigit():
        return False
    if bool(LATIN.search(a)) == bool(LATIN.search(b)):
        return spelling(a) == spelling(b)
    return bool(sounds(a) & sounds(b))


@dataclass
class Score:
    total: int = 0
    wrong: int = 0
    missed: int = 0
    added: int = 0

    @property
    def rate(self) -> float:
        return (self.wrong + self.missed + self.added) / max(1, self.total)


def _one_script(a: str, b: str) -> bool:
    return bool(LATIN.search(a)) == bool(LATIN.search(b))


def like_reference(reference: list[str], output: list[str]) -> list[str]:
    """The output with words joined or split the way the reference writes them ("drop down" and "dropdown")."""
    pairs = [pair for pair in zip(reference, reference[1:]) if _one_script(*pair)]
    fixed, i = [], 0
    while i < len(output):
        word, both = output[i], tuple(output[i : i + 2])
        joined = "".join(both)
        if len(both) == 2 and _one_script(*both) and both not in pairs and any(same(joined, r) for r in reference):
            fixed.append(joined)
            i += 2
            continue
        split = next((pair for pair in pairs if same("".join(pair), word)), None)
        fixed += split if split and not any(same(word, r) for r in reference) else [word]
        i += 1
    return fixed


def align(reference: list[str], output: list[str], equal=same) -> list[tuple[str | None, str | None]]:
    """Pairs of (reference word, output word) with the fewest errors. None marks a missed or an added word."""
    rows = [list(range(len(output) + 1))]
    for i, word in enumerate(reference, 1):
        row = [i]
        for j, other in enumerate(output, 1):
            row.append(min(rows[-1][j - 1] + (not equal(word, other)), rows[-1][j] + 1, row[-1] + 1))
        rows.append(row)
    i, j, pairs = len(reference), len(output), []
    while i or j:
        if i and j and rows[i][j] == rows[i - 1][j - 1] + (not equal(reference[i - 1], output[j - 1])):
            i, j = i - 1, j - 1
            pairs.append((reference[i], output[j]))
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            i -= 1
            pairs.append((reference[i], None))
        else:
            j -= 1
            pairs.append((None, output[j]))
    return pairs[::-1]


def count(pairs, equal=same) -> Score:
    score = Score()
    for reference, output in pairs:
        score.total += reference is not None
        if reference is None:
            score.added += 1
        elif output is None:
            score.missed += 1
        elif not equal(reference, output):
            score.wrong += 1
    return score
