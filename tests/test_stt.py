"""Run the real engine. The tests with speech use the macOS voices, so they skip on other systems."""

import json
import os
import shutil
import signal
import subprocess
import sys
import types

import numpy as np
import pytest

from tiny_asr import audio, cli
from tiny_asr.engine import RATE

LINES = {
    "en": ("Tara", "Good morning everyone. The meeting is on Friday at three pm."),
    "hi": ("Lekha", "नमस्ते, आज मौसम बहुत अच्छा है। हम बाज़ार जा रहे हैं।"),
    "ar": ("Majed", "صباح الخير، كيف حالك اليوم؟ أريد أن أشرب القهوة."),
}
EXPECTED = {"en": "meeting is on Friday", "hi": "आज मौसम बहुत अच्छा है", "ar": "كيف حالك اليوم"}


@pytest.fixture(scope="session")
def spoken(tmp_path_factory):
    if not shutil.which("say"):
        pytest.skip("needs the macOS voices")
    folder = tmp_path_factory.mktemp("speech")
    for lang, (voice, text) in LINES.items():
        subprocess.run(["say", "-v", voice, "-o", folder / f"{lang}.aiff", text], check=True)
    return {lang: audio.read_file(str(folder / f"{lang}.aiff")) for lang in LINES}


@pytest.fixture(scope="session")
def conversation(spoken):
    gap = np.zeros(int(0.6 * RATE), np.float32)
    return np.concatenate([part for lang in ("en", "hi", "ar", "en") for part in (spoken[lang], gap)])


def run(monkeypatch, capsys, *args) -> str:
    monkeypatch.setattr(sys, "argv", ["stt", *args])
    cli.main()
    return capsys.readouterr().out


@pytest.mark.parametrize(("flags", "speakers"), [([], [None] * 4), (["--speakers"], [1, 2, 3, 1])])
def test_file_in_three_languages(monkeypatch, capsys, conversation, tmp_path, flags, speakers):
    path = tmp_path / "talk.wav"
    raw = ["-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "-"]
    subprocess.run(["ffmpeg", "-v", "error", *raw, path], input=conversation.tobytes(), check=True)
    parts = json.loads(run(monkeypatch, capsys, "file", str(path), "--json", *flags))["parts"]
    assert [part["lang"] for part in parts] == ["en", "hi", "ar", "en"]
    assert [part["speaker"] for part in parts] == speakers
    for part in parts:
        assert EXPECTED[part["lang"]] in part["text"]
    starts = [word["start"] for part in parts for word in part["words"]]
    assert starts == sorted(starts)
    assert starts[-1] < len(conversation) / RATE


def in_chunks(pcm):
    return lambda: iter(np.array_split(pcm, len(pcm) // (RATE // 10)))


def test_live_in_three_languages_with_speakers(monkeypatch, capsys, conversation):
    monkeypatch.setattr(cli, "microphone", in_chunks(conversation))
    turns = [line.split("]")[0] for line in run(monkeypatch, capsys, "mic", "--speakers").splitlines()]
    changes = [turn for i, turn in enumerate(turns) if i == 0 or turns[i - 1] != turn]
    assert changes == ["Speaker 1 [en", "Speaker 2 [hi", "Speaker 3 [ar", "Speaker 1 [en"]


def test_live_in_one_language(monkeypatch, capsys, spoken):
    monkeypatch.setattr(cli, "microphone", in_chunks(spoken["hi"]))
    assert EXPECTED["hi"] in run(monkeypatch, capsys, "mic", "-l", "hi")


def test_speech_right_at_the_start_is_kept(monkeypatch, capsys, spoken):
    first_sound = int(np.argmax(np.abs(spoken["en"]) > 0.02))
    monkeypatch.setattr(cli, "read_file", lambda _: spoken["en"][first_sound:])
    assert run(monkeypatch, capsys, "file", "x", "-l", "en").startswith("Good morning")


def test_ctrl_c_ends_the_microphone_and_keeps_the_last_sound(monkeypatch):
    class FakeMicrophone:
        def __init__(self, callback, **_):
            self.callback = callback

        def __enter__(self):
            self.callback(np.ones((1600, 1), np.float32), 1600, None, None)
            os.kill(os.getpid(), signal.SIGINT)

        def __exit__(self, *_):
            pass

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(InputStream=FakeMicrophone))
    before = signal.getsignal(signal.SIGINT)
    try:
        assert sum(len(chunk) for chunk in audio.microphone()) == 1600
    finally:
        signal.signal(signal.SIGINT, before)


@pytest.mark.skipif(sys.platform != "darwin", reason="speaker labels need Apple Silicon")
def test_silence_gives_no_text(monkeypatch, capsys):
    monkeypatch.setattr(cli, "read_file", lambda _: np.zeros(3 * RATE, np.float32))
    assert run(monkeypatch, capsys, "file", "x", "--speakers") == ""


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("args", [["x.wav", "-l", "hi,xx"], ["missing.wav", "-l", "en"]])
def test_bad_input_ends_with_an_error_message(monkeypatch, capsys, args):
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, capsys, "file", *args)
    assert stopped.value.code not in (0, None)
