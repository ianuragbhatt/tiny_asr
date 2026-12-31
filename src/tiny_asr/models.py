"""Which model pack speaks which language, and how to fetch it."""

import gzip
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "TelegramMessenger/TinyASR"
REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"

# English is in four packs. en-ru-uk is first because the model card's English score is for that pack.
PACKS = """
en-ru-uk en-es-it-pt hi-mr-ur fr-de zh yue ja ko ar fa he vi id-ms tr-az pl-cs-sk ro-sq el nl-sv-no-da-is-af
hu-fi-et lt-lv bg-sr-hr-bs-sl-mk be uz kk-ky tg tk tt-ba mn ku ka-hy am bn gu-bn-pa-si-or-as ta-te-kn-ml my th-lo
""".split()

PACK_FOR: dict[str, str] = {}
for _pack in PACKS:
    for _lang in _pack.split("-"):
        PACK_FOR.setdefault(_lang, _pack)


def pack_for(lang: str) -> str:
    base = lang.split("-")[0].lower()
    if base not in PACK_FOR:
        raise ValueError(f"no model for language {lang!r}; run `stt langs` to list them")
    return PACK_FOR[base]


def fetch(name: str) -> bytes:
    """A model file, unpacked. Downloaded once, then read from the Hugging Face cache."""
    path = hf_hub_download(REPO, f"models/{name}.gz", revision=REVISION)
    return gzip.decompress(Path(path).read_bytes())
