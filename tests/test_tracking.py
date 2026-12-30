"""Model download: an interrupted download must not leave a broken model behind."""

import urllib.request

import pytest

from airharp.tracking.hands import download_model


def test_interrupted_download_is_retried(tmp_path, monkeypatch):
    path = tmp_path / "models" / "hand.task"

    def cut_off(url, target):
        target.write_bytes(b"half")
        raise ConnectionError

    monkeypatch.setattr(urllib.request, "urlretrieve", cut_off)
    with pytest.raises(ConnectionError):
        download_model("https://example.com/hand.task", path)
    assert not path.exists()

    monkeypatch.setattr(
        urllib.request, "urlretrieve", lambda url, target: target.write_bytes(b"ok")
    )
    assert download_model("https://example.com/hand.task", path).read_bytes() == b"ok"
