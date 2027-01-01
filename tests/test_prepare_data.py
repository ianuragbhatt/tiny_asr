import dataclasses
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow
import pyarrow.parquet as parquet
import soundfile

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
import prepare_data


def label_of(text: str) -> str | None:
    """The label rules have their own tests."""
    return None if text == "no label" else text


def speaker_in_name(name: str) -> str:
    return name.split("_")[0]


def speakers_of_a_benchmark() -> frozenset[str]:
    return frozenset({"tested"})


LAYOUT = prepare_data.Layout("train-*", "dev-*", "text", "speaker", "recording", label_of=label_of)


def clip(
    name: str, text: str, speaker: str, recording: str, seconds: float = 1.0, rate: int = 16_000, level: float = 0.1
) -> dict:
    audio = io.BytesIO()
    soundfile.write(audio, np.full(round(seconds * rate), level, np.float32), rate, format="WAV", subtype="PCM_16")
    audio = {"bytes": audio.getvalue(), "path": f"{name}.wav"}
    return {"text": text, "speaker": speaker, "recording": recording, "audio": audio}


def prepared(tmp_path: Path, train: list[dict], dev: list[dict], benchmark=(), layout=LAYOUT) -> tuple[dict, dict]:
    """The rows of each part by clip name, and the counts of each part."""
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    for part, clips in (("train", train), ("dev", dev)):
        parquet.write_table(pyarrow.Table.from_pylist(clips), data / f"{part}-0.parquet")
    texts = frozenset(map(prepare_data.regular, benchmark))
    totals = prepare_data.prepare("set", layout, data, out, texts)
    rows = {
        part: {row["id"].removeprefix("set-"): row for row in map(json.loads, (out / f"{part}.jsonl").open())}
        for part in ("train", "dev")
    }
    return rows, totals


def test_no_benchmark_text_in_either_part(tmp_path):
    train = [
        clip("same", "मीटिंग कल है", "1", "a"),
        clip("punctuation", "Meeting, कल है।", "1", "a"),
        clip("longer", "मीटिंग कल है ना", "1", "a"),
    ]
    dev = [clip("in-dev", "मीटिंग कल है!", "2", "b"), clip("fine", "ठीक है", "2", "b")]
    rows, totals = prepared(tmp_path, train, dev, benchmark=["मीटिंग कल है", "meeting कल है"])
    assert set(rows["train"]) == {"longer"}
    assert set(rows["dev"]) == {"fine"}
    assert totals["train"]["drop: benchmark text"] == 2
    assert totals["dev"]["drop: benchmark text"] == 1


def test_no_speaker_or_recording_of_dev_in_train(tmp_path):
    train = [
        clip("speaker-of-dev", "एक", "1", "other"),
        clip("recording-of-dev", "दो", "other", "a"),
        clip("apart", "तीन", "2", "b"),
    ]
    rows, totals = prepared(tmp_path, train, [clip("held-out", "चार", "1", "a")])
    assert set(rows["train"]) == {"apart"}
    assert set(rows["dev"]) == {"held-out"}
    assert totals["train"]["drop: speaker or recording of the other part"] == 2


def test_a_small_dev_part_takes_some_speakers_and_leaves_the_others_to_train(tmp_path):
    layout = dataclasses.replace(LAYOUT, recording=None, dev_one_in=3)
    speakers = {str(n) for n in range(30)}
    train = [clip(f"train-{n}", "एक", n, "a") for n in speakers]
    dev = [clip(f"dev-{n}", "दो", n, "a") for n in speakers]
    rows, _ = prepared(tmp_path, train, dev, layout=layout)
    in_train, in_dev = ({row["speaker"] for row in rows[part].values()} for part in ("train", "dev"))
    assert in_train | in_dev == speakers
    assert not in_train & in_dev
    assert 0 < len(in_dev) < len(in_train)


def test_clips_are_half_a_second_to_thirty_seconds(tmp_path):
    train = [clip(str(seconds), "एक", "1", "a", seconds) for seconds in (0.4, 0.5, 30.0, 30.1)]
    rows, totals = prepared(tmp_path, train, [clip("held-out", "दो", "2", "b")])
    assert set(rows["train"]) == {"0.5", "30.0"}
    assert totals["train"]["drop: shorter than 0.5 s"] == 1
    assert totals["train"]["drop: longer than 30 s"] == 1


def test_output_is_16_khz_mono_with_the_row_of_the_training_format(tmp_path):
    train = [clip("fast", "एक", "1", "a", 2.0, rate=48_000), clip("none", "no label", "1", "a")]
    rows, totals = prepared(tmp_path, train, [clip("held-out", "दो", "2", "b")])
    row = rows["train"]["fast"]
    info = soundfile.info(tmp_path / "out" / row["audio"])
    assert (info.samplerate, info.channels, info.subtype) == (16_000, 1, "PCM_16")
    assert row["duration"] == info.duration == 2.0
    assert (row["text"], row["speaker"], row["recording"]) == ("एक", "1", "a")
    assert totals["train"]["drop: label rule"] == 1


def test_no_silent_audio_and_no_text_that_its_audio_cannot_hold(tmp_path):
    train = [
        clip("kept", "इनपुट फंक्शन", "1", "a"),
        clip("silent", "धन्यवाद", "1", "a", level=0.0),
        clip("fast", "क" * 31, "1", "a"),
    ]
    rows, totals = prepared(tmp_path, train, [clip("held-out", "दो", "2", "b")])
    assert set(rows["train"]) == {"kept"}
    assert totals["train"]["drop: silent audio"] == 1
    assert totals["train"]["drop: text too long for the audio"] == 1


def test_the_label_comes_from_the_marked_column_and_both_texts_are_checked_against_the_benchmarks(tmp_path):
    layout = dataclasses.replace(LAYOUT, marked="marked")
    train = [
        clip("plain", "टाइम कम है", "1", "a") | {"marked": "time कम है"},
        clip("test-after-labels", "टाइम है", "1", "a") | {"marked": "time है"},
        clip("test-before-labels", "फ्री है", "1", "a") | {"marked": "free है"},
    ]
    dev = [clip("held-out", "दो", "2", "b") | {"marked": "दो"}]
    rows, totals = prepared(tmp_path, train, dev, benchmark=["time है", "फ्री है"], layout=layout)
    assert [row["text"] for row in rows["train"].values()] == ["time कम है"]
    assert totals["train"]["drop: benchmark text"] == 2


def test_the_speaker_in_the_file_name_and_no_speaker_of_a_benchmark(tmp_path):
    layout = prepare_data.Layout(
        "*.parquet",  # the files of the dev part are in the train part too
        "dev-*",
        "text",
        "audio.path",
        speaker_in=speaker_in_name,
        benchmark_speakers=speakers_of_a_benchmark,
        label_of=label_of,
    )
    train = [clip("anna_1", "एक", "", ""), clip("tested_1", "दो", "", ""), clip("held_1", "तीन", "", "")]
    dev = [clip("held_2", "चार", "", ""), clip("tested_2", "पाँच", "", "")]
    rows, totals = prepared(tmp_path, train, dev, layout=layout)
    assert [row["speaker"] for row in rows["train"].values()] == ["anna"]
    assert set(rows["dev"]) == {"held_2"}
    assert totals["train"]["drop: speaker of a benchmark"] == 2
    assert totals["dev"]["drop: speaker of a benchmark"] == 1
