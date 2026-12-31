import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
import prepare_spring

LONG = 60  # seconds of each test recording


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("ठीक है l अब चलो हैl", "ठीक है अब चलो है"),  # the letters l and I in place of "।"
        ("वहां lवो है I मेरा था I", "वहां वो है मेरा था"),
        ("मैं I love you बोला", "मैं i love you बोला"),  # the English word stays
        ("स~ सही ब~बहुत hi~ hike", "सही बहुत hike"),  # words that the speaker broke off
        ("तो अः किसी को अम्म, उह हम्म। हम", "तो किसी को हम"),
        ("एसी बात एसा सीडी", "ऐसी बात ऐसा सीढ़ी"),  # not "ac" and "cd"
        ("मे वहा नही हु। हा, करू", "में वहाँ नहीं हूँ हाँ करूँ"),  # one clear reading
        ("यह बहार की बात है भई", "यह बहार की बात है भई"),  # real words stay
        ("अब इस time मार्केट में", "अब इस time market में"),
        ("तेरह मई को, मई और जून", "तेरह may को may और june"),
        ("मई दो हजार बीस मई के महीने में", "may दो हजार बीस may के महीने में"),
        ("it may be शायद", "it may be शायद"),
    ],
)
def test_the_habits_of_the_transcribers(text, label):
    assert prepare_spring.label_of(text) == label


@pytest.mark.parametrize(
    "text",
    [
        "unintelligible",
        "में {unintelligible} सरकार",
        "unintengible",
        "हम्म",
        "।",
        "सुधlर",
        "पास मई ही है",
        "जून में मई तो मई ही हूँ",
    ],
)
def test_clips_to_drop(text):
    assert prepare_spring.label_of(text) is None


def speech(seed: int, rate: int = 16_000, highest: int = 8_000) -> np.ndarray:
    """Noise with a changing level and no sound above `highest`. The same seed is the same recording at any rate."""
    random = np.random.default_rng(seed)
    level = np.repeat(random.uniform(0.1, 1, LONG * 2), rate // 2)
    spectrum = np.exp(2j * np.pi * random.random(LONG * 4_000 + 1))
    if rate > 8_000:
        upper = np.exp(2j * np.pi * random.random(LONG * 4_000)) * (highest > 4_000)
        spectrum = np.concatenate([spectrum, upper])
    pcm = np.fft.irfft(spectrum, LONG * rate)
    return (pcm * level / np.abs(pcm).max()).astype(np.float32)


def prepared(tmp_path: Path, releases: dict, benchmark=()) -> tuple[dict, dict]:
    """The rows of each part, and the counts. A recording is (samples, rate, texts); each text gets one second."""
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    for release, recordings in releases.items():
        folder = tmp_path / f"SPRING_INX_Hindi_{release}"
        (folder / "Audio").mkdir(parents=True)
        lines = []
        for name, (pcm, rate, texts) in recordings.items():
            soundfile.write(folder / "Audio" / f"{name}.wav", pcm, rate, subtype="PCM_16")
            lines += [(f"{release}{name}{i}", name, i, text) for i, text in enumerate(texts)]
        for n, part in enumerate(("train", "dev", "eval")):  # the publisher's parts share recordings
            (folder / part).mkdir()
            mine = lines[n::3]
            (folder / part / "text").write_text("".join(f"{key}\t{text}\n" for key, _, _, text in mine))
            (folder / part / "segments").write_text("".join(f"{key} {name} {i} {i + 1}\n" for key, name, i, _ in mine))
        with tarfile.open(data / f"SPRING_INX_Hindi_{release}.tar.gz", "w:gz") as archive:
            archive.add(folder, folder.name)
    totals = prepare_spring.prepare(data, out, frozenset(benchmark))
    return {part: [json.loads(line) for line in (out / f"{part}.jsonl").open()] for part in totals}, totals


def test_a_recording_is_used_once_and_in_one_part(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_spring, "DEV_RECORDINGS", 1)
    monkeypatch.setattr(prepare_spring, "DEV_SECONDS", 2)
    texts = ["एक", "दो", "तीन", "test text", "चार"]
    talks = {f"hi_SHA1P_C_r001_s{n:03}": (speech(n), 16_000, texts) for n in range(3)}
    calls = {
        f"hi_IN_{n}_1_{side}": (speech(10 * n + (side == "Left")), 16_000, texts)
        for n in (1, 2)
        for side in ("Left", "Right")
    }
    phone = {"hi_SHA1P_M_r001_s001": (speech(50, 8_000), 8_000, texts)}
    second = {
        "hi_SHA1P_C2_r022_s009": (speech(1), 16_000, texts),  # a copy
        "hi_SHA1P_M_r022_s007": (speech(50, 16_000, highest=4_000), 16_000, texts),  # a copy at another rate
        "hi_SHA1P_M_r022_s008": (speech(60, 16_000, highest=4_000), 16_000, texts),
        "hi_SHA1P_M_r022_s010": (speech(61), 16_000, texts),
    }
    rows, totals = prepared(tmp_path, {"R1": talks | calls | phone, "R2": second}, benchmark=["test text"])
    recordings = {part: {row["recording"] for row in rows[part]} for part in rows}
    assert not recordings["train"] & recordings["dev"]
    everything = recordings["train"] | recordings["dev"]
    assert everything == set(talks) | {"hi_IN_1_1", "hi_IN_2_1"} | set(phone) | {
        "hi_SHA1P_M_r022_s008",
        "hi_SHA1P_M_r022_s010",
    }
    assert totals["train"]["drop: copy of another recording"] == 2 * len(texts)
    assert "test text" not in {row["text"] for part in rows.values() for row in part}

    # one recording of each release and kind in dev, both sides of a call together, two seconds of each file
    assert len(recordings["dev"]) == 4
    assert totals["dev"]["clips out"] == 2 * 5
    assert totals["dev"]["drop: rest of a dev recording"] == 2 * 5
    assert sum(name.startswith("hi_IN") for name in recordings["dev"]) == 1

    bands = {row["recording"]: row["band"] for part in rows.values() for row in part}
    assert {name for name, band in bands.items() if band == "8k"} == {"hi_SHA1P_M_r001_s001", "hi_SHA1P_M_r022_s008"}
    row = next(row for part in rows.values() for row in part if row["recording"] == "hi_SHA1P_M_r001_s001")
    info = soundfile.info(tmp_path / "out" / row["audio"])
    assert (info.samplerate, info.channels, info.duration, row["duration"]) == (16_000, 1, 1.0, 1.0)


def test_a_clip_holds_the_sound_of_its_segment(tmp_path):
    pcm = speech(3)
    rows, _ = prepared(
        tmp_path,
        {
            "R1": {"hi_SHA1P_M_r001_s001": (pcm, 16_000, ["एक", "दो", "तीन"])},
            "R2": {"hi_SHA1P_M_r020_s001": (speech(4), 16_000, ["चार"])},
        },
    )
    row = next(row for part in rows.values() for row in part if row["text"] == "तीन")
    clip, _ = soundfile.read(tmp_path / "out" / row["audio"], dtype="float32")
    assert np.allclose(clip, pcm[2 * 16_000 : 3 * 16_000], atol=1e-4)


def test_the_filter_drops_labels_that_lack_speech_and_keeps_hard_speech(tmp_path):
    clips = {
        "right": ("अरे भाई हो गया, meeting कल है.", "अरे भाई हो गया मीटिंग कल है."),
        "lacks-speech": ("अरे भाई हो गया.", "अरे भाई हो गया, अब कपड़े लेने चलते हैं."),
        "three-more": ("अरे भाई हो गया.", "अरे भाई हो गया, अब घर चलो."),
        "model-missed-it": ("अरे भाई हो गया अब कपड़े लेने चलते हैं.", "अरे."),
        "model-misheard": ("अरे भाई हो गया अब.", "मेरे आई खो नया सब."),
        "nothing-heard": ("अरे भाई.", ""),
    }
    rows = [{"id": name, "text": text, "output": output, "duration": 1.0} for name, (text, output) in clips.items()]
    marked = tmp_path / "train.part1.marked.jsonl"
    marked.write_text("".join(json.dumps(row) + "\n" for row in rows))
    prepare_spring.drop_unfit(marked)
    kept = [json.loads(line) for line in (tmp_path / "train.part1.filtered.jsonl").open()]
    assert kept == [row for row in rows if row["id"] != "lacks-speech"]
