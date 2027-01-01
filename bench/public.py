"""Score TinyASR on public benchmarks of Hindi, English, and Hindi mixed with English.

    uv run python bench/public.py fetch              download all sets at fixed versions (about 3.1 GB)
    uv run python bench/public.py run mucs hi        transcribe one set with one setting
    uv run python bench/public.py score              word error rates of every finished run

Sets: mucs (Hindi with English), fleurs-hi, commonvoice-hi, kathbath-hi, fleurs-en, vaani-hi.
Settings: a language code (that model hears everything), or codes with commas (the tool picks per piece of speech).
The audio is in bench/data and each run is saved in bench/data/runs, one JSON line per clip.
With TINYASR_MODELS=FOLDER, "run" uses the models in that folder. Its runs and scores are kept apart, in runs/FOLDER.
"""

import io
import json
import os
import re
import sys
import tarfile
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
import soundfile
from huggingface_hub import snapshot_download
from scipy.signal import resample_poly
from score import LATIN, align, count, like_reference, words

from tiny_asr.cli import speech_pieces
from tiny_asr.conversation import Conversation, merge_neighbours
from tiny_asr.engine import RATE, Recognizer, join_words

DATA = Path(__file__).parent / "data"
RUNS = DATA / "runs" / Path(os.environ.get("TINYASR_MODELS", "")).name
SOURCES = {  # set: (Hugging Face dataset, version, files)
    "mucs": ("dianavdavidson/mucs-hinglish-blindtest", "07274bd850f89cfcdb2bdec078f5ae7cdf1574ec", "data/blindtest-*"),
    "fleurs-hi": ("Trelis/vistaar-hi-fleurs-test", "8909da3625cd12d04d9468764704b68b319c67a2", "data/*"),
    "commonvoice-hi": ("Trelis/vistaar-hi-commonvoice-test", "f26e97dcfa1977b766b57aaf1c1cdbbc6821e1e3", "data/*"),
    "kathbath-hi": ("Trelis/vistaar-hi-kathbath-test", "8176e7f6746a7293fec6c09a26bd70c662ac1945", "data/*"),
    "fleurs-en": ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd", "data/en_us/*test.t*"),
    "vaani-hi": ("ARTPARK-IISc/Vaani-Benchmark-V1.0", "716314fa00dd92574290e050b6f0d1c5d5434f3c", "data/hindi/*"),
}
WORKERS, THREADS = 5, 4
NOT_SPEECH = re.compile(r"\{[^{}]*\}|<[^<>]*>|\[[^\[\]]*\]")  # vaani-hi: English spelling of a word, noise, breathing


def fetch() -> None:
    for name, (repository, version, files) in SOURCES.items():
        patterns = [files, files.replace("/en_us/", "/en_us/audio/")]
        snapshot_download(
            repository, repo_type="dataset", revision=version, allow_patterns=patterns, local_dir=DATA / "public" / name
        )


def clips(name: str) -> Iterator[tuple[str, bytes, str | list[str]]]:
    """Clip id, audio file and reference text. In vaani-hi, three people wrote a text for each clip."""
    folder = DATA / "public" / name / "data"
    if name == "fleurs-en":
        table = (line.split("\t") for line in (folder / "en_us/test.tsv").read_text().splitlines())
        text = {row[1]: row[2] for row in table}
        with tarfile.open(folder / "en_us/audio/test.tar.gz") as tar:
            for member in tar:
                if member.isfile():
                    clip = Path(member.name).name
                    yield clip, tar.extractfile(member).read(), text[clip]
        return
    text_column = "transcript" if name == "mucs" else "text"
    for file in sorted(folder.rglob("*.parquet")):
        for batch in parquet.ParquetFile(file).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if name == "vaani-hi":
                    texts = [NOT_SPEECH.sub(" ", row[f"transcription_v{k}"] or "") for k in (1, 2, 3)]
                    if texts := [text for text in texts if words(text)]:
                        yield row["audio"]["path"], row["audio"]["bytes"], texts
                    continue
                yield row.get("segment_id") or row["audio"]["path"], row["audio"]["bytes"], row[text_column]


def transcribe(name: str, setting: str, part: int) -> list[dict]:
    langs = setting.split(",")
    talk = Conversation(langs, THREADS) if len(langs) > 1 else None
    recognizer = None if talk else Recognizer(setting, THREADS, paragraphs=False)
    done = []
    for clip, data, reference in islice(clips(name), part, None, WORKERS):
        pcm, rate = soundfile.read(io.BytesIO(data), dtype="float32")
        assert pcm.ndim == 1, (clip, pcm.shape)
        if rate != RATE:  # Common Voice has 32 and 48 kHz
            pcm = resample_poly(pcm, RATE, rate).astype(np.float32)
        if talk:
            pieces = merge_neighbours(speech_pieces([pcm], talk, speakers=False, live=False), pcm)
            output = " ".join(join_words(talk.transcribe(piece)) for piece in pieces)
            heard = [piece.lang for piece in pieces]
        else:
            output, heard = join_words(recognizer.transcribe(pcm)), [setting]
        seconds = len(pcm) / RATE
        done.append({"id": clip, "seconds": seconds, "langs": heard, "reference": reference, "output": output})
    return done


def run(name: str, setting: str) -> None:
    started = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(transcribe, name, setting, part) for part in range(WORKERS)]
        rows = sorted((row for job in jobs for row in job.result()), key=lambda row: row["id"])
    path = RUNS / f"{name}.{setting}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    hours = sum(row["seconds"] for row in rows) / 3600
    print(f"{name} {setting}: {len(rows)} clips, {hours:.2f} h in {time.perf_counter() - started:.0f} s")


def score() -> None:
    for path in sorted(RUNS.glob("*.jsonl")):
        score_run(*path.stem.split("."))


def score_run(name: str, setting: str) -> None:
    rows = [json.loads(line) for line in (RUNS / f"{name}.{setting}.jsonl").read_text().splitlines()]
    exact, forgiving = [], []
    for row in rows:
        texts = row["reference"] if isinstance(row["reference"], list) else [row["reference"]]
        references, output = [words(text) for text in texts], words(row["output"])
        # With more than one reference, the closest one counts.
        exact += min(
            (align(r, output, str.__eq__) for r in references), key=lambda pairs: count(pairs, str.__eq__).rate
        )
        forgiving += min((align(r, like_reference(r, output)) for r in references), key=lambda pairs: count(pairs).rate)
    total = count(forgiving)
    line = (
        f"{name:15}{setting:9} {len(rows):5} clips {total.total:6} words | forgiving {total.rate:.1%} "
        f"(wrong {total.wrong / total.total:.1%} missed {total.missed / total.total:.1%} added {total.added / total.total:.1%}) "
        f"| empty {sum(not row['output'].strip() for row in rows)} | exact {count(exact, str.__eq__).rate:.1%}"
    )
    if name == "mucs":
        for label, latin in (("English words", True), ("Hindi words", False)):
            part = count([pair for pair in forgiving if pair[0] and bool(LATIN.search(pair[0])) == latin])
            line += f" | {label} {part.rate:.1%} of {part.total}"
    print(line)


if __name__ == "__main__":
    {"fetch": fetch, "run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
