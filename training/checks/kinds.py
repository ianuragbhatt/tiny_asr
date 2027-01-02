"""Scores of the held-out clips by kind of speech: conversation, free speech, read speech, phone call.

    uv run --no-sync python training/checks/kinds.py 010-full-training-half-8bit     after heldout.py run

Clips and scores are those of heldout.py. The kind comes from the publisher: the column "scenario" of IndicVoices, and the
file names of SPRING-INX (a side of a call, C for conversation, M for monologue; the letters are our reading).
"""

import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as parquet
from heldout import GAPS, WORK, clips, differences, interval, kept, measure, outputs, rate

VALID = WORK / "data/indicvoices/hindi/valid-00000-of-00001.parquet"
LETTERS = {"C": "conversation", "M": "monologue"}


def scenarios(files: Sequence[Path] = (VALID,)) -> dict[str, str]:
    columns = ["audio_filepath.path", "scenario"]  # not the audio itself
    rows = [row for file in files for row in parquet.ParquetFile(file).read(columns).to_pylist()]
    return {f"indicvoices-{Path(row['audio_filepath']['path']).stem}": row["scenario"].lower() for row in rows}


def spring_kind(row: dict) -> str:
    recording = Path(row["audio"]).parent.name
    return "phone call" if recording.endswith(("_Left", "_Right")) else LETTERS[recording.split("_")[2][0]]


def main(*names: str) -> None:
    published, scenario = outputs("published"), scenarios()
    for model in names:
        said = outputs(model)
        for name, kind in (("indicvoices", lambda row: scenario[row["id"]]), ("spring", spring_kind)):
            groups = defaultdict(list)
            for row in kept(name, clips()[name], published, said):
                groups[kind(row)].append(row)
            for title, rows in sorted(groups.items()):
                old, new = (measure(rows, found, name in GAPS) for found in (published, said))
                moves = interval(differences(rows, new["forgiving"], old["forgiving"]))
                print(
                    f"{model} {name} {title}: {len(rows)} clips, {len({row['speaker'] for row in rows})} speakers | "
                    f"forgiving {rate(old['forgiving']):.1%} -> {rate(new['forgiving']):.1%} ({moves}) | "
                    f"exact {rate(old['exact']):.1%} -> {rate(new['exact']):.1%}"
                )


if __name__ == "__main__":
    main(*sys.argv[1:])
