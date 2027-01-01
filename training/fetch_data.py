"""Download the training speech at fixed versions, about 230 GB. Safe to stop and run again. Run it from the main folder.

    uv run python training/fetch_data.py              all sets
    uv run python training/fetch_data.py spring       one set: spring, indicvoices, mucs, ami or vaani

Accept the terms of IndicVoices and Vaani-transcription-part on their Hugging Face pages first, and log in with `uv run hf auth login`.
The sets, their licences and what they are for: docs/fine-tuning/data.md
"""

import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download

DATA = Path(os.environ.get("WORK", Path(__file__).parent / "work")) / "data"
HUB = {  # set: (Hugging Face dataset, version, files)
    "indicvoices": ("ai4bharat/IndicVoices", "c96f9088f138cf89d419da7e8e643e1f05c00a87", ["hindi/*"]),
    "mucs": ("dianavdavidson/MUCS-Hinglish", "3c66ee127a7b0e0a746d4df1002858567135edc1", ["data/*"]),
    "ami": ("edinburghcstr/ami", "46f28f2503e2ec48f8867a84eef356c70476beab", ["ihm/train-*", "ihm/validation-*"]),
    "vaani": ("ARTPARK-IISc/Vaani-transcription-part", "418f8f160c6effbb9fd15d3bf54c9d39508e81bc", ["audio/Hindi/*"]),
}
SPRING = "https://asr.iitm.ac.in/SPRING_INX/data"
SPRING_FILES = {"SPRING_INX_Hindi_R1.tar.gz": 26_848_526_534, "SPRING_INX_Hindi_R2.tar.gz": 13_820_540_235}
PART, CONNECTIONS, TRIES = 250_000_000, 6, 50


def fetch_part(part: Path, url: str, start: int, size: int) -> None:
    for _ in range(TRIES):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            return
        with part.open("ab") as out:
            span = f"{start + have}-{start + size - 1}"
            subprocess.run(["curl", "-sfL", "--speed-time", "60", "--speed-limit", "1000", "-r", span, url], stdout=out)
        time.sleep(2)
    raise RuntimeError(f"{part} is not whole after {TRIES} tries")


def fetch_spring() -> None:
    """In parts, because the site is slow for each connection. It gives no version and no checksum, only the size."""
    folder = DATA / "spring"
    folder.mkdir(parents=True, exist_ok=True)
    for name, size in SPRING_FILES.items():
        file = folder / name
        if file.exists():
            continue
        jobs = [
            (folder / f"{name}.{start // PART:03}", start, min(PART, size - start)) for start in range(0, size, PART)
        ]
        with ThreadPoolExecutor(CONNECTIONS) as pool:
            list(pool.map(lambda job: fetch_part(job[0], f"{SPRING}/{name}", *job[1:]), jobs))
        with (folder / f"{name}.whole").open("wb") as out:
            for part, _, _ in jobs:
                with part.open("rb") as piece:
                    shutil.copyfileobj(piece, out, 1 << 24)
        (folder / f"{name}.whole").rename(file)
        for part, _, _ in jobs:
            part.unlink()
        subprocess.run(["gzip", "-t", file], check=True)


for name in sys.argv[1:] or ["spring", *HUB]:
    if name == "spring":
        fetch_spring()
    else:
        repository, version, files = HUB[name]
        snapshot_download(
            repository, repo_type="dataset", revision=version, allow_patterns=files, local_dir=DATA / name
        )
    (DATA / f"{name}.whole").touch()  # prepare_data.py looks for it
    print(f"{name}: whole", flush=True)
