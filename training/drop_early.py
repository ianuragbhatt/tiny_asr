"""Leave out clips whose label stops before the speech does. Run it from the main folder, after respell.py.

    uv run --no-sync python training/drop_early.py training/work/prepared/vaani/train.spelled.jsonl

It writes train.complete.jsonl beside the input. Many Vaani labels lack the last spoken word, such as the है of
"लिखा हुआ है", and a model that trains on them could learn to drop it. A clip goes when the published model, in the field
`output`, heard words after the last word of the label, or several words in a row that the label lacks.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from prepare_data import write_part  # noqa: E402
from prepare_spring import lacks_speech  # noqa: E402
from score import align, like_reference, words  # noqa: E402

WORKERS = 16


def stops_early(label: str, output: str) -> bool:
    reference = words(label)
    pairs = align(reference, like_reference(reference, words(output)))
    return bool(pairs) and pairs[-1][0] is None


def _reason(line: str) -> str:
    row = json.loads(line)
    if stops_early(row["text"], row["output"]):
        return "the label stops early"
    return "speech that is not in the text" if lacks_speech(row["text"], row["output"]) else ""


def main(file: str) -> None:
    file = Path(file)
    lines = file.read_text(encoding="utf-8").splitlines()
    with ProcessPoolExecutor(WORKERS) as pool:
        reasons = list(pool.map(_reason, lines, chunksize=400))
    rows = list(map(json.loads, lines))
    write_part(
        file.with_name(file.name.split(".")[0] + ".complete.jsonl"), [r for r, why in zip(rows, reasons) if not why]
    )
    for title in ("", *sorted(set(reasons) - {""})):
        hours = [row["duration"] / 3600 for row, why in zip(rows, reasons) if why == title]
        print(f"{'drop: ' + title if title else 'kept'}: {len(hours)} clips {sum(hours):.2f} h")


if __name__ == "__main__":
    main(*sys.argv[1:])
