"""Pick the clips of a training run and turn them into what the trainer reads.

    ./container.sh .venv/bin/python make_mix.py work/trials/mix mucs/train.filtered.jsonl=70 ami/train.marked.jsonl=38

Each file is in work/prepared, and the number is the hours to take from it, so the hours are the shares of the mix.
FILE=640:93 takes 640 hours and gives them the share of 93: the trainer then repeats small sets more often. The
clips are put in a fixed random order: the trainer reads its files from the top, and the prepared files are sorted by
speaker. Every run that uses the same folder trains on the same clips. ids.txt lists them, and its checksum is printed.
audio.txt lists their files, from the main folder, to copy them to another computer.

Nearly every clip is one sentence with a full stop at its end. A model that trains on that alone learns that nothing comes
after a full stop, and leaves out the rest of a longer recording. So half of the clips are joined to pieces of 10 to 28
seconds, each from one speaker or one recording.
"""

import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile

WORK = Path(os.environ.get("WORK", Path(__file__).parent / "work"))
PREPARED = Path(os.environ.get("PREPARED", WORK / "prepared"))
WORKERS = int(os.environ.get("WORKERS", 12))
SHORTEST = 1.0  # seconds: the trainer drops shorter clips, and dropping them here keeps the shares true
WRONG_LABELS = ("mucs",)  # sets where many labels belong to another clip, see usable()
JOINED = 0.5  # share of the clips that are joined to longer pieces
PIECE = (10.0, 28.0)  # seconds
PAUSE = (0.0, 0.6)  # seconds of silence between two joined clips
RATE = 16_000
DEV_CLIPS = 150  # of each set, for the loss on held-out clips during training


def usable(name: str, rows: list[dict]) -> list[dict]:
    """Clips that are long enough and have their own label.

    In whole MUCS tutorials the text belongs to the clip before or after. punctuate.py marks a clip "end only" when the
    published model heard fewer than half of the words of the label.
    """
    wrong = "end only" if name in WRONG_LABELS else None
    return [row for row in rows if row["duration"] >= SHORTEST and row["marks"] != wrong]


def has_digit(text: str) -> bool:
    return any(c.isdigit() for c in text)


def trainable(file: Path) -> list[dict]:
    """The clips of a file that a mix can take, as they are in the file.

    The published model writes "35 रुपये", and the labels spell it out. A clip where the two differ would teach the model to
    write no digits, so it is left out.
    """
    rows = usable(file.parent.name, [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()])
    return [row for row in rows if has_digit(row["text"]) or not has_digit(row["output"])]


def read(file: Path) -> list[dict]:
    """The trainable clips of a file in a fixed random order, with absolute audio paths."""
    rows = trainable(file)
    random.Random(file.parent.name).shuffle(rows)
    return [
        {
            "id": row["id"],
            "text": row["text"],
            "duration": row["duration"],
            "audio": str(file.parent / row["audio"]),
            "voice": row.get("speaker", row.get("recording")),
        }
        for row in rows
    ]


def first(rows: list[dict], hours: float) -> list[dict]:
    total = 0.0
    for count, row in enumerate(rows, 1):
        total += row["duration"] / 3600
        if total >= hours:
            return rows[:count]
    print(f"There are only {total:.1f} of {hours} hours, all are used")
    return rows


def pieces(rows: list[dict], random: random.Random) -> list[list[dict]]:
    """Groups of clips of one voice, in the order of their ids. Each group is as long as a drawn length allows."""
    groups, seconds, limit = [], 0.0, 0.0
    for row in sorted(rows, key=lambda row: (row["voice"], row["id"])):
        seconds += row["duration"] + PAUSE[1]
        if not groups or groups[-1][-1]["voice"] != row["voice"] or seconds > limit:
            groups.append([])
            seconds, limit = row["duration"], random.uniform(*PIECE)
        groups[-1].append(row)
    return groups


def join(group: list[dict], file: Path) -> dict:
    """One clip out of a group of clips, written to a file."""
    if len(group) == 1:
        return group[0]
    pause = random.Random(group[0]["id"])
    sound = []
    for row in group:
        sound += [soundfile.read(row["audio"], dtype="int16")[0], np.zeros(int(pause.uniform(*PAUSE) * RATE), np.int16)]
    sound = np.concatenate(sound[:-1])
    file.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(file, sound, RATE)
    text = " ".join(row["text"] for row in group)
    return {"id": f"joined-{group[0]['id']}", "text": text, "duration": len(sound) / RATE, "audio": str(file)}


def join_half(rows: list[dict], folder: Path) -> list[dict]:
    count = int(len(rows) * JOINED)
    order = random.Random(folder.name)
    groups = pieces(rows[:count], order)
    files = [folder / f"{k // 1000:03}/{k:06}.wav" for k in range(len(groups))]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = rows[count:] + list(pool.map(join, groups, files, chunksize=50))
    order.shuffle(rows)
    return rows


def cuts(rows: list[dict], out: Path) -> None:
    """Runs the official prepare_cuts.py on parts of the clips at once, and joins the parts in order."""

    def convert(part: int) -> bytes:
        source, target = out.with_name(f"{out.name}.{part}.jsonl"), out.with_name(f"{out.name}.{part}.gz")
        size = -(-len(rows) // WORKERS)
        chosen = rows[part * size : (part + 1) * size]
        source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen), encoding="utf-8")
        tool = WORK / "tinyasr/train/prepare_cuts.py"
        command = [sys.executable, tool, "--input", source, "--lang", "hi", "--out-cuts", f"{target}.jsonl.gz"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        data = Path(f"{target}.jsonl.gz").read_bytes()
        source.unlink(), Path(f"{target}.jsonl.gz").unlink()
        return data

    with ThreadPoolExecutor(WORKERS) as pool:
        out.write_bytes(b"".join(pool.map(convert, range(min(WORKERS, len(rows))))))


def main(folder: str, *shares: str) -> None:
    folder = Path(folder).resolve()
    folder.mkdir(parents=True)
    mix, ids, train, dev = {}, [], [], []
    for file, hours in (share.split("=") for share in shares):
        hours, _, share = hours.partition(":")
        file = PREPARED / file
        name = file.parent.name
        clips = first(read(file), float(hours))
        ids += [row["id"] for row in clips]
        rows = join_half(clips, folder / "joined" / name)
        cuts(rows, folder / f"{name}.jsonl.gz")
        found = sum(row["duration"] for row in rows) / 3600
        # The trainer draws pieces, not hours, in these proportions.
        mix[str(folder / f"{name}.jsonl.gz")] = round(len(rows) * float(share) / found) if share else len(rows)
        print(f"{name}: {len(clips)} clips in {len(rows)} pieces, {found:.1f} h", flush=True)
        held_out = [file.with_name(f"dev.{kind}.jsonl") for kind in ("filtered", "marked")]
        dev += read(next(filter(Path.exists, held_out)))[:DEV_CLIPS]
        train += rows
    cuts(dev, folder / "dev.jsonl.gz")
    (folder / "mix.json").write_text(json.dumps(mix, indent=1))
    main_folder = Path(__file__).resolve().parents[1]
    audio = [os.path.relpath(row["audio"], main_folder) for row in train + dev]
    (folder / "audio.txt").write_text("".join(f"{file}\n" for file in audio))
    (folder / "ids.txt").write_text("".join(f"{name}\n" for name in ids))
    print(f"{len(ids)} clips, sha256 of ids.txt {hashlib.sha256((folder / 'ids.txt').read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
