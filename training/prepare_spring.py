"""Turn SPRING-INX Hindi into training clips. Run it through prepare_data.py, from the main folder.

    uv run --no-sync python training/prepare_data.py spring

The set has long recordings with Kaldi files (`segments`, `text`), so it needs another reader than the parquet sets.
Release R2 repeats about 500 recordings of R1 under other names, so copies are found by their audio.
The set names no speakers. The parts are split by recording, and a speaker can be in both.

Some transcripts leave out speech. After punctuate.py, drop those clips. Each file X.marked.jsonl gives X.filtered.jsonl:

    uv run --no-sync python training/prepare_spring.py training/work/prepared/spring/{train,dev}.marked.jsonl
"""

import json
import re
import sys
import tarfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile
from labels import to_label
from prepare_data import QUIETEST, RATE, judge, write_part
from scipy.signal import resample_poly, welch
from score import align, like_reference, words

RELEASES = ("R1", "R2")
WORKERS = 4
FASTEST = 30  # characters each second, as in prepare_data.py
DEV_RECORDINGS, DEV_SECONDS = 5, 240  # recordings of each kind in the dev part, and the speech taken from each file
STEP = 21  # dB. Known 8 kHz recordings fall by 22 dB or more at 4 kHz; few others fall by more than 20.

_DEVANAGARI = "[\u0900-\u097f]"
# The transcribers typed the letters l and I for the sign "।", also without a space: "ठीक है l", "हैl", "है I वह".
_FULL_STOP = re.compile(
    rf"(?<!\S)l(?!\S)|(?<={_DEVANAGARI})[lI](?!\S)|(?<!\S)[lI](?={_DEVANAGARI})"
    rf"|(?<={_DEVANAGARI} )I(?=\s*$|\s+{_DEVANAGARI})"
)
_CUT_WORD = re.compile(r"\S*~")  # "ब~ बहुत", "ब~बहुत"
_HESITATION = re.compile(r"(?<!\S)(?:अः|उह|[अउ]म्म+|हम्म+|ह्म्म)(?![^\s,.?!।-])")
_WORD = re.compile("[\u0900-\u0963\u0971-\u097f]+")  # Devanagari without the sign "।"
# The right spelling, then the wrong ones. Only spellings with one clear reading, in the text and in the output of the
# published model. Without this, labels.py would also make "ac" of एसी and "cd" of सीडी.
_SPELLINGS = """
में मे / नहीं नही नेहीं / लोगों लोगो / हमें हमे / उसमें उसमे / उनमें उनमे / हाँ हा / वहाँ वहा / जहाँ जहा / हूँ हु / करूँ करू
मैंने मेने मैने / क्योंकि क्युकी क्यूंकि क्योकि क्युकि / बहुत बहोत बोहोत बहत / वगैरह वगेरा वगैरा वगेरह / चीजें चीजे / बातें बाते
बातों बातो / तो तोह / वो वोह / पूरे पुरे / जैसे जेसे / कैसे केसे / बाकी बाकि / ऐसा एसा / ऐसे एसे / ऐसी एसी / ही हि / बीच बिच
प्रदूषण प्रदुषण प्रदुषन / जरूरी जरुरी / जरूरत जरुरत / जरूर जरुर / दूसरे दुसरे / ऊपर उपर / नीचे निचे / कारण कारन / चुका चूका
देशों देशो / लाखों लाखो / दोनों दोनो / तीनों तीनो / साढ़े साडे / बढ़िया बडिया / अलावा आलावा / उन्होंने उन्होने / इन्होंने इन्होने
तरीके तरिके / जाएंगे जाएगे / घूमने घुमने / ऊर्जा उर्जा / स्वास्थ्य स्वास्थ / सीखने सिखने / बैठ बेठ / प्रतीक प्रतिक / पीने पिने
धूप धुप / ज्यादा जादा / आदि अदि / सीढ़ी सीडी
"""
_RIGHT = {
    wrong: right
    for entry in re.split(r"[/\n]", _SPELLINGS)
    if entry
    for right, *all_ in [entry.split()]
    for wrong in all_
}
# मई is often a misspelled मैं or में. It is the month after a day, before a year, near another month or "महीना".
_MONTH = "(?:january|february|march|april|june|july|august|september|october|november|december)"
_DAY = (
    "(?:दो|ती[नस]|चार|पा[ंँ]च|छ[:ःह]?|छे|सात|आ[ठट]|नौ|दस|ग्यारह|बारह|तेरह|चौदह|पंद्रह|पंदरा|सोलह|सत्?रह|सत्?त?्?रा|अठ्?ठ?ारह|अठरा"
    "|बीस|[^ ]*(?:न्नीस|नीस|कीस|क्कीस|ाईस|ाइस|वीस|ेईस|ैश|बीस|ब्बीस|च्चीस|तीस|त्तीस|ोइस|धैस))"
)
_IS_MAY = re.compile(
    rf"(?<!\S)(?:{_DAY} may|{_MONTH}(?: (?!may)\S+)? may|month of may"
    rf"|may (?:be|not)(?!\S)|may(?: \S+)? (?:{_MONTH}|month|मही|महि|तारीख)|may \S+ (?:सौ|सो|हज़ार|हजार)(?!\S))"
)
_MAY = re.compile(r"(?<!\S)may(?!\S)")
MISSING = 4  # words in a row that the published model hears and the label lacks. At 3, many labels are still right.


class Segment(NamedTuple):
    id: str
    start: float
    end: float
    text: str


class Sound(NamedTuple):
    """What is needed to find copies of a recording and to know its band."""

    seconds: float
    loudness: np.ndarray
    band: str


def label_of(text: str) -> str | None:
    """The label rule after the habits of this set. As in the other Hindi sets, hesitations are not written."""
    if re.search("unint", text):  # "unintelligible" and "unintengible", without brackets
        return None
    text = _HESITATION.sub(" ", _FULL_STOP.sub("।", _CUT_WORD.sub(" ", text)))
    label = to_label(_WORD.sub(lambda word: _RIGHT.get(word[0], word[0]), text))
    return None if label and _doubtful_may(label) else label


def _doubtful_may(label: str) -> bool:
    sure = [match.span() for match in _IS_MAY.finditer(label)]
    return any(not any(a <= may.start() < b for a, b in sure) for may in _MAY.finditer(label))


def unpack(data: Path) -> None:
    for release in RELEASES:
        if (data / release).exists():
            continue
        name = f"SPRING_INX_Hindi_{release}"
        with tarfile.open(data / f"{name}.tar.gz") as archive:
            archive.extractall(data / f"{release}.part", filter="data")
        (data / f"{release}.part" / name).rename(data / release)
        (data / f"{release}.part").rmdir()


def read_segments(release: Path) -> dict[str, list[Segment]]:
    """The segments of each recording. The publisher's three parts share their recordings, so they are joined."""
    segments = defaultdict(list)
    for part in ("train", "dev", "eval"):
        lines = (release / part / "text").read_text(encoding="utf-8").split("\n")
        texts = dict(line.split(maxsplit=1) for line in lines if line)
        for line in (release / part / "segments").read_text().splitlines():
            key, recording, start, end = line.split()
            segments[recording].append(Segment(key, float(start), float(end), texts[key]))
    return {recording: sorted(found, key=lambda s: s.start) for recording, found in segments.items()}


def listen(path: Path) -> Sound:
    pcm, rate = soundfile.read(path, dtype="float32")
    block = rate // 10
    level = np.abs(pcm[: len(pcm) // block * block]).reshape(-1, block).mean(axis=1)
    band = "8k"
    if rate > 8000:
        hertz, power = welch(pcm, rate, nperseg=rate // 25)
        below, above = (power[(hertz >= a) & (hertz < b)].mean() for a, b in ((3000, 3700), (4300, 5000)))
        band = "8k" if 10 * np.log10((below + 1e-20) / (above + 1e-20)) >= STEP else "16k"
    return Sound(len(pcm) / rate, np.log(level + 1e-5), band)


def copies(sounds: dict[Path, Sound]) -> list[list[Path]]:
    """The recordings in groups of equal audio, whatever their names and sample rates are."""
    groups = []
    for path in sorted(sounds, key=lambda p: (sounds[p].seconds, p)):
        sound = sounds[path]
        for group in reversed(groups):
            other = sounds[group[0]]
            if sound.seconds - other.seconds > 0.02:
                groups.append([path])
                break
            size = min(len(sound.loudness), len(other.loudness))
            if np.corrcoef(sound.loudness[:size], other.loudness[:size])[0, 1] > 0.9:
                group.append(path)
                break
        else:
            groups.append([path])
    return groups


def call(recording: str) -> str:
    """Both sides of a phone call are one recording."""
    return re.sub("_(Left|Right)$", "", recording)


def dev_recordings(files: list[Path]) -> set[str]:
    """Some recordings of each release and kind: monologue, conversation and phone call."""
    kinds = defaultdict(set)
    for file in files:
        side = call(file.stem)
        kinds[file.parts[-3], "phone" if side != file.stem else file.stem.split("_")[2][0]].add(side)
    return {name for names in kinds.values() for name in sorted(names, key=_shuffled)[:DEV_RECORDINGS]}


def _shuffled(name: str) -> int:
    return zlib.crc32(name.encode())


def cut(
    file: Path,
    segments: list[Segment],
    band: str,
    most: float,
    out: Path,
    benchmark: frozenset[str],
    label_of: Callable,
) -> tuple[list[dict], Counter]:
    """The kept rows of one recording, up to `most` seconds, and the counts of clips and seconds in and out."""
    rows, counts = [], Counter()
    folder = out / "wav" / file.stem
    folder.mkdir(parents=True, exist_ok=True)
    with soundfile.SoundFile(file) as audio:
        for key, start, end, text in segments:
            counts["clips in"] += 1
            counts["seconds in"] += end - start
            reason, label = judge(text, text, end - start, False, FASTEST, benchmark, label_of)
            if not reason and counts["seconds out"] >= most:
                reason = "rest of a dev recording"
            if not reason:
                first, last = (round(t * audio.samplerate) for t in (start, end))
                audio.seek(first)
                pcm = audio.read(last - first, dtype="float32")
                if audio.samplerate != RATE:
                    pcm = resample_poly(pcm, RATE, audio.samplerate)
                reason = "silent audio" if np.sqrt(np.mean(pcm**2)) < QUIETEST else None
            if reason:
                counts[f"drop: {reason}"] += 1
                continue
            path = folder / f"{key}.wav"
            soundfile.write(path, pcm, RATE, subtype="PCM_16")
            seconds = len(pcm) / RATE
            row = {"id": f"spring-{key}", "audio": str(path.relative_to(out)), "text": label, "duration": seconds}
            rows.append(row | {"recording": call(file.stem), "band": band})
            counts["clips out"] += 1
            counts["seconds out"] += seconds
            counts[f"seconds {band}"] += seconds
    return rows, counts


def prepare(data: Path, out: Path, benchmark: frozenset[str], label_of: Callable = label_of) -> dict[str, Counter]:
    """Write OUT/train.jsonl and OUT/dev.jsonl from the archives in DATA."""
    unpack(data)
    segments = {
        data / release / "Audio" / f"{recording}.wav": found
        for release in RELEASES
        for recording, found in read_segments(data / release).items()
    }
    for part in ("train", "dev"):
        (out / f"{part}.jsonl").unlink(missing_ok=True)  # a run that stops leaves no part that looks whole
    totals = {"dev": Counter(), "train": Counter()}
    with ProcessPoolExecutor(WORKERS, get_context("forkserver")) as pool:
        sounds = dict(zip(segments, pool.map(listen, segments, chunksize=8)))
        kept = []
        for group in copies(sounds):
            # The text of R1 covers more of the speech and marks the cut words, so its copy stays.
            best, *others = sorted(group, key=lambda p: (p.parts[-3], -sum(s.end - s.start for s in segments[p]), p))
            kept.append(best)
            for path in others:
                totals["train"]["clips in"] += len(segments[path])
                totals["train"]["seconds in"] += sum(s.end - s.start for s in segments[path])
                totals["train"]["drop: copy of another recording"] += len(segments[path])
        held_out = dev_recordings(kept)
        for part in totals:
            files = sorted(p for p in kept if (call(p.stem) in held_out) == (part == "dev"))
            most = DEV_SECONDS if part == "dev" else float("inf")
            fixed = (repeat(value) for value in (most, out, benchmark, label_of))
            done = list(pool.map(cut, files, map(segments.get, files), (sounds[p].band for p in files), *fixed))
            write_part(out / f"{part}.jsonl", [row for rows, _ in done for row in rows])
            totals[part] = sum((counts for _, counts in done), totals[part])
    return totals


def lacks_speech(label: str, output: str) -> bool:
    """The model hears words that the label does not have. Words that only the label has are hard speech, and stay."""
    reference = words(label)
    run = 0
    for word, _ in align(reference, like_reference(reference, words(output))):
        run = run + 1 if word is None else 0
        if run == MISSING:
            return True
    return False


def drop_unfit(marked: Path) -> None:
    """Write X.filtered.jsonl from X.marked.jsonl, which punctuate.py made with the field `output`."""
    if not marked.name.endswith(".marked.jsonl"):
        sys.exit(f"{marked} is not a .marked.jsonl file")
    with marked.open(encoding="utf-8") as lines:
        rows = list(map(json.loads, lines))
    kept = [row for row in rows if not lacks_speech(row["text"], row["output"])]
    write_part(marked.with_name(marked.name.replace(".marked.", ".filtered.")), kept)
    before, after = (sum(row["duration"] for row in part) / 3600 for part in (rows, kept))
    print(f"{marked.name}: in {len(rows)} clips {before:.2f} h, out {len(kept)} clips {after:.2f} h")
    print(f"    drop: speech that is not in the text: {len(rows) - len(kept)} clips {before - after:.2f} h")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        drop_unfit(Path(name))
