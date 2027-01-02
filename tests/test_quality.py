import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / "training" / part) for part in ("checks", ".")]
import heldout  # noqa: E402
import quality  # noqa: E402

LABEL = "यह ठीक बात है."


def clip(name: str, kind: str, text: str = LABEL) -> dict:
    return {"id": f"{name}-{kind}-{len(text)}", "text": text, "kind": kind, "speaker": "1", "marks": "none"}


# One word of four is wrong in one set and two in the other. The other clips are wrong everywhere and must not count.
CLIPS = {
    "indicvoices": [
        clip("indicvoices", "conversation"),
        clip("indicvoices", "conversation", "यह 32 है."),
        clip("indicvoices", "extempore"),
    ],
    "spring": [clip("spring", "conversation"), clip("spring", "phone call")],
}
HEARD = {
    "indicvoices-conversation-14": "यह ठीक रात है.",
    "spring-conversation-14": "वह ठीक रात है.",
}


@pytest.fixture
def run(tmp_path, monkeypatch) -> Path:
    """A run folder with a checkpoint, the held-out clips, and a work folder for the temporary one."""
    held, work, folder = (tmp_path / part for part in ("heldout", "work", "run"))
    for part in (held / "out", work, folder):
        part.mkdir(parents=True)
    rows = [row for part in CLIPS.values() for row in part]
    for name, part in CLIPS.items():
        (held / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in part), encoding="utf-8")
    published = "".join(json.dumps({"id": row["id"], "output": LABEL}) + "\n" for row in rows)
    (held / "out/published.jsonl").write_text(published, encoding="utf-8")
    (folder / "checkpoint-1500.pt").write_bytes(b"weights")
    monkeypatch.setattr(heldout, "FOLDER", held)
    monkeypatch.setattr(quality, "WORK", work)
    monkeypatch.setattr(quality, "talk", lambda: dict.fromkeys(CLIPS, lambda row: row["kind"]))
    monkeypatch.setattr(quality, "transcribe", lambda _, rows: {row["id"]: HEARD.get(row["id"], "") for row in rows})
    monkeypatch.setenv("CHECKPOINT", str(folder / "checkpoint-1500.pt"))
    monkeypatch.delenv("SHARE", raising=False)
    return folder


def container(monkeypatch, effect) -> list[list[str]]:
    """The container is faked: it gets the run folder, the step, the share and the temporary folder, in that order.
    Returns the other commands, those to docker."""
    docker = []

    def run(command, **_):
        if str(command[0]).endswith("container.sh"):
            effect(*command[-4:])
        else:
            docker.append(command)

    monkeypatch.setattr(quality.subprocess, "run", run)
    return docker


def writes_the_model(source, step, share, folder):
    assert (step, share) == ("1500", "0.5") and (source / "checkpoint-1500.pt").exists()
    (folder / "hi-mr-ur.tzf.gz").write_bytes(b"model")


def test_the_last_line_is_the_mean_of_the_two_conversation_rates(run, monkeypatch, capsys):
    container(monkeypatch, writes_the_model)
    quality.main()
    assert capsys.readouterr().out.splitlines()[-1] == "37.50"
    assert not list(quality.WORK.iterdir())
    assert [file.name for file in run.iterdir()] == ["checkpoint-1500.pt"]


def fails(*_):
    raise subprocess.CalledProcessError(1, "container.sh")


def is_stopped(*_):
    raise SystemExit(1)  # what SIGTERM does to the script


@pytest.mark.parametrize(
    "effect, removed",
    [(fails, True), (is_stopped, True), (lambda *_: None, False)],
    ids=["the container fails", "the script is stopped", "no model file comes out"],
)
def test_a_problem_gives_an_error_and_no_number_and_leaves_nothing(run, monkeypatch, capsys, effect, removed):
    docker = container(monkeypatch, effect)
    with pytest.raises((subprocess.CalledProcessError, FileNotFoundError, SystemExit)):
        quality.main()
    assert capsys.readouterr().out == ""
    assert not list(quality.WORK.iterdir())
    assert docker == ([["docker", "rm", "-f", f"quality-{os.getpid()}"]] if removed else [])


@pytest.mark.skipif(sys.platform != "linux", reason="asks /proc which processes live")
def test_the_folder_of_a_killed_run_is_removed_and_that_of_a_living_one_is_kept(run, monkeypatch):
    dead, alive = quality.WORK / "quality-999999999-a", quality.WORK / f"quality-{os.getpid()}-b"
    dead.mkdir()
    alive.mkdir()
    container(monkeypatch, writes_the_model)
    quality.main()
    assert not dead.exists() and alive.exists()
