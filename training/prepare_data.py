"""Turn the downloaded sets into training clips, with no benchmark clip. Run it from the main folder.

    uv run --no-sync python training/prepare_data.py          every set that is downloaded whole
    uv run --no-sync python training/prepare_data.py mucs     one set

Each set goes to training/work/prepared/SET/: train.jsonl, dev.jsonl and their 16 kHz mono WAV files.
The dev part comes from the set's own held-out split. No speaker or recording is in both parts.
SPRING-INX is not in parquet files and has its own reader and rules, see prepare_spring.py.
"""

import io
import json
import os
import sys
import zlib
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import reduce
from itertools import repeat
from multiprocessing import get_context
from operator import getitem
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
import soundfile
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))
import labels_vaani  # noqa: E402
from labels import to_label  # noqa: E402
from score import words  # noqa: E402

WORK = Path(os.environ.get("WORK", HERE / "work"))
RATE = 16_000
SHORTEST, LONGEST = 0.5, 30.0
QUIETEST = 0.0001  # RMS of full scale. MUCS has sentences on digital silence; real AMI speech goes down to 0.0005.
WORKERS = 8


@dataclass(frozen=True)
class Layout:
    """Where the parquet files of a set are, and what its columns are called."""

    train: str
    dev: str
    text: str
    speaker: str  # "audio.path": the speaker is in the name of the audio file, and speaker_in reads it
    recording: str | None = None
    audio: str = "audio"  # a column with the bytes of the file and its name, which is the clip id
    marked: str = ""  # a column with annotator marks that labels.py reads, when it is not the text column
    fastest: int = 30  # characters each second; a longer text cannot belong to its audio
    dev_one_in: int = 1  # the dev part takes one in this many speakers of the dev files
    speaker_in: Callable[[str], str] = str
    benchmark_speakers: Callable[[], frozenset[str]] = frozenset  # in neither part
    label_of: Callable[[str], str | None] = to_label
    plain: Callable[[str], str] = str  # the text without annotator marks, when the text column has them

    def speaker_of(self, row: dict) -> str:
        return self.speaker_in(reduce(getitem, self.speaker.split("."), row))

    def people(self, row: dict) -> set[tuple[str, str]]:
        """The speaker and the recording of a row. Neither may be in both parts."""
        recording = {("recording", row[self.recording])} if self.recording else set()
        return {("speaker", self.speaker_of(row))} | recording


SETS = {
    "mucs": Layout("data/train-*.parquet", "data/test-*.parquet", "transcript", "speaker_id"),
    "ami": Layout(
        "ihm/train-*.parquet",
        "ihm/validation-*.parquet",
        "text",
        "speaker_id",
        "meeting_id",
        fastest=50,  # conversation: quick short phrases reach 45
    ),
    "indicvoices": Layout(
        "hindi/train-*.parquet",
        "hindi/valid-*.parquet",
        "text",
        "speaker_id",
        audio="audio_filepath",
        marked="unsanitized_normalized",
        dev_one_in=5,  # 512 of its 514 valid speakers also train; all of them would cost 193 h of 819 h
    ),
    "vaani": Layout(
        "audio/Hindi/*.parquet",  # all three parts; the benchmark is another data set
        "audio/Hindi/validation-*.parquet",
        "transcript",
        "audio.path",
        dev_one_in=100,  # about 1.5 h from 110 speakers of 60 districts, when counted on the test files
        speaker_in=labels_vaani.speaker,
        benchmark_speakers=labels_vaani.benchmark_speakers,
        label_of=labels_vaani.label_of,
        plain=labels_vaani.plain,
    ),
}


def regular(text: str) -> str:
    return " ".join(words(text))


def benchmark_texts() -> frozenset[str]:
    """Every reference text of the benchmarks, from the saved runs and from the downloaded sets."""
    import public  # imports the laptop package, which the tests do not need

    references = [
        json.loads(line)["reference"]
        for path in sorted((public.DATA / "runs").rglob("*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    for name in public.SOURCES:
        before = len(references)
        references += [reference for _, _, reference in public.clips(name)]
        if len(references) == before:
            sys.exit(f"Benchmark {name} is not downloaded. Run: uv run python bench/public.py fetch")
    texts = (text for entry in references for text in (entry if isinstance(entry, list) else [entry]))
    return frozenset(filter(None, map(regular, texts)))


def judge(
    text: str, marked: str, seconds: float, taken: bool, fastest: int, benchmark: frozenset[str], label_of: Callable
) -> tuple[str | None, str | None]:
    """The reason to drop a clip, or None and its label. The first reason counts."""
    if regular(text) in benchmark:
        return "benchmark text", None
    if taken:
        return "speaker or recording of the other part", None
    label = label_of(marked)
    if label is None:
        return "label rule", None
    if regular(label) in benchmark:
        return "benchmark text", None
    if not SHORTEST <= seconds <= LONGEST:
        return "shorter than 0.5 s" if seconds < SHORTEST else "longer than 30 s", None
    if len(text) > fastest * seconds:
        return "text too long for the audio", None
    return None, label


def samples(data: bytes) -> np.ndarray:
    """16 kHz mono."""
    pcm, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    pcm = pcm.mean(axis=1)
    return pcm if rate == RATE else resample_poly(pcm, RATE, rate)


def write_part(file: Path, rows: list[dict]) -> None:
    if len({row["id"] for row in rows}) != len(rows):
        sys.exit(f"{file}: two clips have the same id")
    file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def prepare_file(
    file: Path,
    name: str,
    layout: Layout,
    out: Path,
    other_part: set,
    benchmark: frozenset[str],
    benchmark_speakers: frozenset[str],
) -> tuple[list[dict], Counter]:
    """The kept rows of one parquet file, and the counts of clips and seconds in and out."""
    rows, counts = [], Counter()
    folder = out / "wav" / file.stem
    folder.mkdir(parents=True, exist_ok=True)
    for batch in parquet.ParquetFile(file).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            data = row[layout.audio]["bytes"]
            clip = Path(row[layout.audio]["path"]).stem
            info = soundfile.info(io.BytesIO(data))
            seconds = info.frames / info.samplerate
            counts["clips in"] += 1
            counts["seconds in"] += seconds
            taken = bool(layout.people(row) & other_part)
            text, marked = layout.plain(row[layout.text]), row[layout.marked or layout.text]
            reason, label = judge(text, marked, seconds, taken, layout.fastest, benchmark, layout.label_of)
            if layout.speaker_of(row) in benchmark_speakers:
                reason = "speaker of a benchmark"
            if not reason:
                pcm = samples(data)
                reason = "silent audio" if np.sqrt(np.mean(pcm**2)) < QUIETEST else None
            if reason:
                counts[f"drop: {reason}"] += 1
                continue
            path = folder / f"{clip}.wav"
            kept = {"id": f"{name}-{clip}", "audio": str(path.relative_to(out)), "text": label}
            soundfile.write(path, pcm, RATE, subtype="PCM_16")
            kept["duration"] = len(pcm) / RATE
            kept["speaker"] = layout.speaker_of(row)
            if layout.recording:
                kept["recording"] = row[layout.recording]
            rows.append(kept)
            counts["clips out"] += 1
            counts["seconds out"] += kept["duration"]
    return rows, counts


def prepare(name: str, layout: Layout, data: Path, out: Path, benchmark: frozenset[str]) -> dict[str, Counter]:
    """Write OUT/train.jsonl and OUT/dev.jsonl from the files in DATA."""
    parts = {"dev": sorted(data.glob(layout.dev)), "train": sorted(data.glob(layout.train))}
    for part, files in parts.items():
        if not files:
            sys.exit(f"{name}: no {part} files in {data}")
        (out / f"{part}.jsonl").unlink(missing_ok=True)  # a run that stops leaves no part that looks whole
    columns = [column for column in (layout.speaker, layout.recording) if column]
    held_out, left = set(), set()  # the people of the dev files: those of the dev part, and those left to train
    for file in parts["dev"]:
        for row in parquet.ParquetFile(file).read(columns).to_pylist():
            picked = zlib.crc32(layout.speaker_of(row).encode()) % layout.dev_one_in == 0
            (held_out if picked else left).update(layout.people(row))
    totals, benchmark_speakers = {}, layout.benchmark_speakers()
    with ProcessPoolExecutor(WORKERS, get_context("forkserver")) as pool:  # a fork after pyarrow can hang
        for part, files in parts.items():
            excluded = held_out if part == "train" else left
            fixed = (repeat(value) for value in (name, layout, out, excluded, benchmark, benchmark_speakers))
            done = list(pool.map(prepare_file, files, *fixed))
            write_part(out / f"{part}.jsonl", [row for file_rows, _ in done for row in file_rows])
            totals[part] = sum((counts for _, counts in done), Counter())
    return totals


def whole(name: str) -> bool:
    """fetch_data.py makes this file when a set is downloaded."""
    return (WORK / "data" / f"{name}.whole").exists()


def show(name: str, part: str, counts: Counter) -> None:
    print(
        f"{name} {part}: in {counts['clips in']} clips {counts['seconds in'] / 3600:.2f} h, "
        f"out {counts['clips out']} clips {counts['seconds out'] / 3600:.2f} h"
    )
    for reason in sorted(key for key in counts if key.startswith("drop: ")):
        print(f"    {reason}: {counts[reason]}")


def main(names: list[str]) -> None:
    import prepare_spring  # it uses this file

    known = [*SETS, "spring"]
    for name in names:
        if name not in known:
            sys.exit(f"No layout for {name}. Known sets: {', '.join(known)}")
        if not whole(name):
            sys.exit(f"{name} is not downloaded whole")
    names = names or [name for name in known if whole(name)]
    if not names:
        sys.exit("No set is downloaded whole")
    benchmark = benchmark_texts()
    print(f"{len(benchmark)} benchmark texts", flush=True)
    for name in names:
        data, out = WORK / "data" / name, WORK / "prepared" / name
        if name == "spring":
            totals = prepare_spring.prepare(data, out, benchmark)
        else:
            totals = prepare(name, SETS[name], data, out, benchmark)
        for part, counts in totals.items():
            show(name, part, counts)


if __name__ == "__main__":
    main(sys.argv[1:])
