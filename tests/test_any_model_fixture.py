import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest
from genericache import DigestMismatch

from bioimageio.spec import load_description_and_validate_format_only
from bioimageio.spec._internal import io
from bioimageio.spec._internal._settings import Settings
from tests.utils import EXAMPLE_DESCRIPTIONS_URL, MODEL_SHA256, model_sha256


def test_model(any_model: str):
    summary = load_description_and_validate_format_only(
        any_model, sha256=model_sha256(any_model)
    )
    assert summary.status == "valid-format", summary.display()


def test_model_source_hash_uses_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = EXAMPLE_DESCRIPTIONS_URL + "models/test.yaml"
    content = b"type: model\nformat_version: 0.5.0\n"
    monkeypatch.setitem(
        MODEL_SHA256, "models/test.yaml", hashlib.sha256(content).hexdigest()
    )
    monkeypatch.setattr(io, "settings", Settings(cache_path=tmp_path))
    fetch = Mock(return_value=iter([content]))
    monkeypatch.setattr(io, "_fetch_url", fetch)

    for _ in range(2):
        summary = load_description_and_validate_format_only(
            source, sha256=model_sha256(source)
        )
        assert summary.status != "valid-format"

    fetch.assert_called_once()
    assert model_sha256(tmp_path / "test.yaml") is None
    with pytest.raises(KeyError):
        _ = model_sha256(EXAMPLE_DESCRIPTIONS_URL + "models/unknown.yaml")


def test_model_source_hash_rejects_changed_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_path = "models/test.yaml"
    source = EXAMPLE_DESCRIPTIONS_URL + model_path
    monkeypatch.setitem(
        MODEL_SHA256, model_path, hashlib.sha256(b"old YAML").hexdigest()
    )
    monkeypatch.setattr(io, "settings", Settings(cache_path=tmp_path))
    monkeypatch.setattr(io, "_fetch_url", Mock(return_value=iter([b"updated YAML"])))

    with pytest.raises(DigestMismatch):
        _ = load_description_and_validate_format_only(
            source, sha256=model_sha256(source)
        )
