"""Real labels with what the published model wrote for the same clip."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
from respell import main, respell  # noqa: E402


@pytest.mark.parametrize(
    ("label", "output", "respelled"),
    [
        # Signs that people confuse, with the marks of the label kept
        (
            "मुझे लगता है की, मै ज्यादा थोडा बिमारी.",
            "मुझे लगता है कि मैं ज़्यादा, थोड़ा बीमारी।",
            "मुझे लगता है कि, मैं ज़्यादा थोड़ा बीमारी.",
        ),
        ("वैज्ञानिको ने हिन्दी में गये", "वैज्ञानिकों ने हिंदी में गए.", "वैज्ञानिकों ने हिंदी में गए"),
        # Another word, an English word, a number and a missed word all stay
        ("दिन में three meeting थी ओर घर", "रात में 3 मीटिंग और घर", "दिन में three meeting थी ओर घर"),
        # The word before must show whether है or हैं is right
        ("वो जाते है ये होता हैं", "वो जाते हैं ये होता है", "वो जाते हैं ये होता है"),
        ("बेटी कहती है लोग रहे हैं", "बेटी कहती हैं लोग रहे है", "बेटी कहती है लोग रहे हैं"),
        # The model loses nasal signs, and mixes up one and many
        ("वो कर सकें लोगों को", "वो कर सके लोगो को", "वो कर सकें लोगों को"),
        ("चिट्ठी आती थी हद नहीं होगी पर नही", "चिट्ठी आती थीं हद नहीं होंगी पर नहीं", "चिट्ठी आती थी हद नहीं होगी पर नहीं"),
        ("वो कपड़ा सिल देते", "वो कपड़ा सील देते", "वो कपड़ा सिल देते"),
        # कि becomes की only between words that agree
        ("पानी कि सुविधा", "पानी की सुविधा", "पानी की सुविधा"),
        ("ऐसा है कि एक", "ऐसा है की क", "ऐसा है कि एक"),
    ],
)
def test_only_the_spelling_of_the_same_word_changes(label, output, respelled):
    assert respell(label, output) == respelled


def test_the_corrected_file_keeps_the_clips_and_the_fields(tmp_path):
    rows = [
        {
            "id": "a",
            "audio": "a.wav",
            "text": "सोचा की हाँ.",
            "duration": 1.0,
            "marks": "copied",
            "output": "सोचा कि हाँ.",
        },
        {"id": "b", "audio": "b.wav", "text": "yes.", "duration": 2.0, "marks": "end only", "output": ""},
    ]
    source = tmp_path / "train.filtered.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    main(str(source))
    written = [json.loads(line) for line in (tmp_path / "train.spelled.jsonl").read_text().splitlines()]
    assert written == [rows[0] | {"text": "सोचा कि हाँ."}, rows[1]]
