"""Take a set number of hours of conversation and of other speech from a prepared set. Run it from the main folder.

    uv run --no-sync python training/pick_kinds.py indicvoices 42 45 conv40

writes work/prepared/indicvoices/train.conv40.spelled.jsonl: 42 hours of conversation and 45 hours of other speech from
train.spelled.jsonl, rows unchanged. The sets are indicvoices and spring. Kinds are those of checks/kinds.py, and
"conversation" here includes phone calls. Hours count only clips that make_mix.py can take. The choice is random with a
fixed seed and does not depend on the order of the input, so a list with more hours holds the list with fewer.
"""

import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent / part) for part in ("checks", ".")]
from kinds import scenarios, spring_kind  # noqa: E402
from make_mix import PREPARED, WORK, trainable  # noqa: E402

TALK = ("conversation", "phone call")


def kind_of(name: str) -> Callable[[dict], str]:
    if name == "spring":
        return spring_kind
    found = scenarios(sorted((WORK / "data/indicvoices/hindi").glob("train-*.parquet")))
    return lambda row: found[row["id"]]


def hours_of(rows: list[dict]) -> float:
    return sum(row["duration"] for row in rows) / 3600


def pick(rows: list[dict], hours: float, seed: str) -> list[dict]:
    rows = sorted(rows, key=lambda row: row["id"])
    random.Random(seed).shuffle(rows)
    seconds, count = 0.0, 0
    while seconds < hours * 3600:
        if count == len(rows):
            sys.exit(f"{seed}: asked for {hours:g} hours, there are only {seconds / 3600:.2f}")
        seconds += rows[count]["duration"]
        count += 1
    return rows[:count]


def main(name: str, talk: str, other: str, tag: str) -> None:
    if name not in ("indicvoices", "spring"):
        sys.exit(f"{name}: the sets with kinds are indicvoices and spring")
    kind, voice = kind_of(name), "speaker" if name == "indicvoices" else "recording"
    groups = {"conversation": [], "other": []}
    for row in trainable(PREPARED / name / "train.spelled.jsonl"):
        groups["conversation" if kind(row) in TALK else "other"].append(row)
    chosen = [
        row
        for (group, rows), hours in zip(groups.items(), (talk, other))
        for row in pick(rows, float(hours), f"{name} {group}")
    ]
    out = PREPARED / name / f"train.{tag}.spelled.jsonl"
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen), encoding="utf-8")
    for title in sorted({kind(row) for rows in groups.values() for row in rows}):
        part = [row for row in chosen if kind(row) == title]
        print(f"{name} {title}: {hours_of(part):.2f} h, {len(part)} clips, {len({r[voice] for r in part})} {voice}s")
    print(f"{out}: {hours_of(chosen):.2f} h, {len(chosen)} clips")


if __name__ == "__main__":
    main(*sys.argv[1:])
