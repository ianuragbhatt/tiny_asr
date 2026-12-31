"""Measure accuracy on FLEURS, human recordings with known text.

    uv run python bench/fleurs.py single hi       word error rate, language given
    uv run python bench/fleurs.py conversation 0.5  clips of all three languages joined with 0.5 s gaps, language detected
    uv run python bench/fleurs.py conversation 0.2 speakers    the same with --speakers
    uv run python bench/fleurs.py turns           language detection on short turns

Uses the first 60 MB of each test archive (about 100 to 150 clips per language), kept in bench/data.
"""

import io
import random
import subprocess
import sys
import tarfile
import time
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import soundfile
from whisper_normalizer.english import EnglishTextNormalizer

from tiny_asr.cli import speech_pieces
from tiny_asr.conversation import LEAD, PAUSE, Conversation, Piece, merge_neighbours, split_speech
from tiny_asr.engine import RATE, LanguageDetector, Recognizer, join_words

DATA = Path(__file__).parent / "data"
SOURCE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
FOLDERS = {"hi": "hi_in", "en": "en_us", "ar": "ar_eg"}
english = EnglishTextNormalizer()


def clips(lang: str, names: bool = False) -> list[tuple]:
    folder = FOLDERS[lang]
    archive, table = DATA / f"{folder}.part.tgz", DATA / f"{folder}.tsv"
    if not archive.exists():
        DATA.mkdir(exist_ok=True)
        subprocess.run(["curl", "-sfL", "-o", table, f"{SOURCE}/{folder}/test.tsv"], check=True)
        subprocess.run(
            ["curl", "-sfL", "-r", "0-62914559", "-o", archive, f"{SOURCE}/{folder}/audio/test.tar.gz"], check=True
        )
    text = {row[1]: row[2] for row in (line.split("\t") for line in table.read_text().splitlines())}
    found = []
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                if member.isfile():
                    name = Path(member.name).name
                    clip = decode(tar.extractfile(member).read()), text[name]
                    found.append((*clip, name) if names else clip)
    except (tarfile.ReadError, EOFError):
        pass  # the archive is cut off at 60 MB on purpose
    return found


def decode(data: bytes) -> np.ndarray:
    pcm, rate = soundfile.read(io.BytesIO(data), dtype="float32")
    assert rate == RATE and pcm.ndim == 1
    return pcm


def normal(text: str, lang: str) -> str:
    if lang == "en":
        return english(text)
    kept = []
    for char in unicodedata.normalize("NFC", text.lower()):
        if "\u064b" <= char <= "\u0652" or char == "\u0640":
            continue  # Arabic short vowels and stretching are optional in writing
        kept.append(" " if unicodedata.category(char)[0] in "PS" else char)
    return " ".join("".join(kept).split())


def report(name: str, references: list[str], outputs: list[str], seconds: float, took: float) -> None:
    result = jiwer.process_words(references, outputs)
    words = result.hits + result.substitutions + result.deletions
    print(
        f"{name}: {len(references)} clips, {seconds / 60:.0f} min, {words} words | WER {result.wer:.1%} "
        f"CER {jiwer.cer(references, outputs):.1%} | wrong {result.substitutions / words:.1%} "
        f"missed {result.deletions / words:.1%} added {result.insertions / words:.1%} | "
        f"empty {sum(not o for o in outputs)} | {seconds / took:.0f}x realtime"
    )


def single(lang: str) -> None:
    recognizer, data = Recognizer(lang, paragraphs=False), clips(lang)
    started = time.perf_counter()
    outputs = [join_words(recognizer.transcribe(pcm)) for pcm, _ in data]
    took = time.perf_counter() - started
    seconds = sum(len(pcm) for pcm, _ in data) / RATE
    report(lang, [normal(text, lang) for _, text in data], [normal(o, lang) for o in outputs], seconds, took)


def trimmed(pcm: np.ndarray) -> np.ndarray:
    pieces = list(split_speech([pcm]))
    end = pieces[-1].start + len(pieces[-1].pcm) / RATE - PAUSE
    return pcm[int((pieces[0].start + LEAD) * RATE) : int(end * RATE)]


def conversation(gap: str = "0.5", speakers: str = "") -> None:
    """Conversations of 6 clips by different people, `gap` seconds apart, against the same clips one by one with the language given."""
    silence = np.zeros(int(float(gap) * RATE), np.float32)
    turns = [(lang, trimmed(pcm), normal(text, lang)) for lang in FOLDERS for pcm, text in clips(lang)[50:100]]
    random.Random(0).shuffle(turns)
    talk = Conversation(list(FOLDERS))
    references, alone, together = [], [], []
    for i in range(0, len(turns), 6):
        group = turns[i : i + 6]
        references.append(" ".join(text for _, _, text in group))
        alone.append(
            " ".join(normal(join_words(talk.transcribe(Piece(0, pcm, lang))), lang) for lang, pcm, _ in group)
        )
        recording = np.concatenate([part for _, pcm, _ in group for part in (pcm, silence)])
        pieces = merge_neighbours(speech_pieces([recording], talk, bool(speakers), live=False), recording)
        together.append(" ".join(normal(join_words(talk.transcribe(p)), p.lang) for p in pieces))
    print(
        f"{len(turns)} turns, {gap} s apart{", speakers told apart" if speakers else ""}: WER {jiwer.wer(references, together):.1%} as a conversation, "
        f"{jiwer.wer(references, alone):.1%} one by one with the language given"
    )


def turns() -> None:
    detector = LanguageDetector(list(FOLDERS))
    data = {lang: clips(lang)[:80] for lang in FOLDERS}
    for length in (0.7, 1.0, 1.5, 2.0, 3.0, 5.0):
        row = []
        for lang, items in data.items():
            found = []
            for pcm, _ in items:
                piece = next(split_speech([pcm]))
                found.append(detector.detect(piece.pcm[: int((LEAD + length) * RATE)]))
            row.append(f"{lang} {sum(f is not None and f[0] == lang for f in found) / len(found):.0%}")
        print(f"{length:.1f} s of speech: right language {', '.join(row)}")


if __name__ == "__main__":
    {"single": single, "conversation": conversation, "turns": turns}[sys.argv[1]](*sys.argv[2:])
