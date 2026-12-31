import gzip

import pytest

from tiny_asr import models


def test_own_model_replaces_the_published_one_and_a_wrong_folder_fails(tmp_path, monkeypatch):
    published = tmp_path / "published.gz"
    published.write_bytes(gzip.compress(b"published"))
    monkeypatch.setattr(models, "hf_hub_download", lambda *_, **__: published)
    monkeypatch.setenv("TINYASR_MODELS", str(tmp_path / "own"))
    with pytest.raises(FileNotFoundError):
        models.fetch("hi-mr-ur.tzf")
    (tmp_path / "own").mkdir()
    (tmp_path / "own/hi-mr-ur.tzf.gz").write_bytes(gzip.compress(b"own"))
    assert models.fetch("hi-mr-ur.tzf") == b"own"
    assert models.fetch("en-ru-uk.tzf") == b"published"
