import json
import random
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / "training" / part) for part in ("checks", ".")]
import pick_kinds  # noqa: E402


def clip(recording: str, k: int, **more) -> dict:
    row = {"id": f"spring-{recording}-{k}", "audio": f"wav/{recording}/{k}.wav", "text": "हाँ.", "output": "हाँ."}
    return row | {"duration": 360.0, "recording": recording, "marks": "copied"} | more


TALK = [clip(name, k) for name in ("hi_x_C_1", "hi_x_1_Left") for k in range(10)]
OTHER = [clip("hi_x_M_1", k) for k in range(20)]
UNFIT = [clip("hi_x_C_1", 90, duration=0.5), clip("hi_x_C_1", 91, output="35.")]


def run(folder: Path, rows: list[dict], monkeypatch, talk: str, other: str) -> list[dict]:
    monkeypatch.setattr(pick_kinds, "PREPARED", folder)
    (folder / "spring").mkdir(exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (folder / "spring/train.spelled.jsonl").write_text(text, encoding="utf-8")
    pick_kinds.main("spring", talk, other, "x")
    lines = (folder / "spring/train.x.spelled.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_takes_the_hours_of_each_kind_from_clips_that_a_mix_can_take(tmp_path, monkeypatch):
    chosen = run(tmp_path, TALK + OTHER + UNFIT, monkeypatch, "1", "0.5")
    assert all(row in TALK + OTHER for row in chosen)
    assert sum(row in TALK for row in chosen) == 10
    assert sum(row in OTHER for row in chosen) == 5
    assert len({row["id"] for row in chosen}) == 15


def test_choice_does_not_depend_on_the_order_and_grows_with_the_hours(tmp_path, monkeypatch):
    rows = TALK + OTHER
    first = run(tmp_path, rows, monkeypatch, "1", "0")
    again = run(tmp_path, random.Random(3).sample(rows, len(rows)), monkeypatch, "1", "0")
    assert first == again
    assert len(first) == 10 and all(row in TALK for row in first)
    more = run(tmp_path, rows, monkeypatch, "1.5", "0")
    assert more[:10] == first


def test_too_few_hours_stop_with_a_message_and_write_nothing(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="asked for 3 hours, there are only 2.00"):
        run(tmp_path, TALK + UNFIT, monkeypatch, "3", "0")
    assert not (tmp_path / "spring/train.x.spelled.jsonl").exists()
