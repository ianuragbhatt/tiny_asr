"""Thin binding over the TinyASR C API (vendor/tinyasr/include/tinyasr.h and tinylid.h)."""

import ctypes as C
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .models import fetch, pack_for

RATE = 16_000
# Silence put before every recording. Without it the engine drops words when the audio starts right on speech
# (github.com/dkaraush/tinyasr/issues/107).
LEAD_IN = 0.5
_SUFFIX = "dylib" if sys.platform == "darwin" else "so"
LIBRARY = Path(__file__).parents[2] / f"vendor/tinyasr/target/release/libtinyasr.{_SUFFIX}"

_FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_SIGNATURES = {
    "tinyasr_load": (C.c_void_p, [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]),
    "tinyasr_set_para": (C.c_int, [C.c_void_p, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]),
    "tinyasr_set_threads": (None, [C.c_void_p, C.c_uint32]),
    "tinyasr_file_new": (C.c_void_p, [C.c_void_p, C.c_char_p, C.c_uint32, C.c_char_p, C.c_size_t]),
    "tinyasr_file_push": (None, [C.c_void_p, _FLOATS, C.c_size_t]),
    "tinyasr_file_finish": (None, [C.c_void_p]),
    "tinyasr_file_next": (C.c_char_p, [C.c_void_p]),
    "tinyasr_file_free": (None, [C.c_void_p]),
    "tinyasr_session_new": (
        C.c_void_p,
        [C.c_void_p, C.c_char_p, C.c_void_p, C.c_uint32, C.c_int, C.c_char_p, C.c_size_t],
    ),
    "tinyasr_session_push": (C.c_char_p, [C.c_void_p, _FLOATS, C.c_size_t]),
    "tinyasr_session_finish": (C.c_char_p, [C.c_void_p]),
    "tinyasr_session_free": (None, [C.c_void_p]),
    "tinylid_load": (C.c_void_p, [C.c_char_p, C.c_size_t]),
    "tinylid_set_vad": (C.c_int32, [C.c_void_p, C.c_char_p, C.c_size_t]),
    "tinylid_detect": (
        C.c_int32,
        [C.c_void_p, _FLOATS, C.c_size_t, C.c_char_p, C.c_char_p, C.c_size_t, C.POINTER(C.c_float)],
    ),
}


def _open_library() -> C.CDLL:
    if not LIBRARY.exists():
        raise RuntimeError(f"engine not built ({LIBRARY} is missing); run ./setup.sh")
    lib = C.CDLL(str(LIBRARY))
    for name, (restype, argtypes) in _SIGNATURES.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    return lib


def join_words(words: list[dict]) -> str:
    """The engine marks words written without a space before them, such as line breaks and Chinese characters."""
    text = "".join(w["text"] if w.get("join") else " " + w["text"] for w in words)
    return text.replace("\n ", "\n").strip()


class Recognizer:
    """One model pack, used for one language."""

    def __init__(self, lang: str, threads: int = 4, paragraphs: bool = True):
        self.lang = lang
        self._lib = _open_library()
        self._error = C.create_string_buffer(512)
        asr, vad = fetch(f"{pack_for(lang)}.tzf"), fetch("silero_vad.onnx")
        self._models = self._check(self._lib.tinyasr_load(asr, len(asr), vad, len(vad), self._error, len(self._error)))
        self._lib.tinyasr_set_threads(self._models, threads)
        if paragraphs:
            para = fetch("tinypar.tpar")
            self._check(self._lib.tinyasr_set_para(self._models, para, len(para), self._error, len(self._error)))

    def _check(self, result):
        if not result:
            raise RuntimeError(self._error.value.decode())
        return result

    def transcribe(self, pcm: np.ndarray, beam: int = 4) -> list[dict]:
        """A whole recording: words with start and end in seconds."""
        words = self._decode(pcm, beam)
        if not words and beam > 1:
            # On some hard clips the wide search finds nothing where the simple one reads the speech.
            words = self._decode(pcm, 1)
        return words

    def _decode(self, pcm: np.ndarray, beam: int) -> list[dict]:
        lib, words = self._lib, []
        pcm = np.concatenate([np.zeros(int(LEAD_IN * RATE), np.float32), pcm])
        job = self._check(lib.tinyasr_file_new(self._models, self.lang.encode(), beam, self._error, len(self._error)))
        try:
            lib.tinyasr_file_push(job, pcm, len(pcm))
            lib.tinyasr_file_finish(job)
            while piece := lib.tinyasr_file_next(job):
                words += json.loads(piece)
        finally:
            lib.tinyasr_file_free(job)
        for word in words:
            for key in ("start", "end"):
                word[key] = round(max(0.0, word[key] - LEAD_IN), 2)
        return words

    def stream(self, chunks: Iterator[np.ndarray]) -> Iterator[dict]:
        """Live audio: engine events as they happen (commit, partial, eou)."""
        lib = self._lib
        session = self._check(
            lib.tinyasr_session_new(self._models, self.lang.encode(), None, 0, 0, self._error, len(self._error))
        )
        try:
            for chunk in chunks:
                yield from json.loads(lib.tinyasr_session_push(session, chunk, len(chunk)) or b"[]")
            yield from json.loads(lib.tinyasr_session_finish(session) or b"[]")
        finally:
            lib.tinyasr_session_free(session)


class LanguageDetector:
    """Picks which of a few languages is spoken."""

    def __init__(self, langs: list[str]):
        self._langs = ",".join(langs).encode()
        self._lib = _open_library()
        model, vad = fetch("tinylid.bin"), fetch("silero_vad.onnx")
        self._lid = self._lib.tinylid_load(model, len(model))
        if not self._lid or self._lib.tinylid_set_vad(self._lid, vad, len(vad)):
            raise RuntimeError("could not load the language detector")

    def detect(self, pcm: np.ndarray) -> tuple[str, float] | None:
        """The language and its probability among the candidates, or None when there is no speech."""
        code, probability = C.create_string_buffer(32), C.c_float()
        found = self._lib.tinylid_detect(self._lid, pcm, len(pcm), self._langs, code, len(code), C.byref(probability))
        return (code.value.decode(), probability.value) if found == 1 else None
