from dataclasses import replace
from http.client import HTTPMessage
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import patch
from urllib.request import Request

import pytest

from backend import models
from backend.contracts import ModelVersion
from backend.ipc import model_commands
from backend.models import ModelError, _directory, _Redirect, download
from backend.models.catalog import CANDIDATES


# @verifies REQ-MDL-010
# @verifies REQ-MDL-011
def test_exclusive_absolute_paths(tmp_path: Path) -> None:
    model = CANDIDATES[0].model
    params = {"bundleId": model.bundle_id, "revision": model.revision}
    path = str(tmp_path)
    for key in ("destination", "existing"):
        assert model_commands.selection({**params, key: path}) == model
        for invalid in ("", "relative", path + "\0", True, None, 1):
            assert model_commands.selection({**params, key: invalid}) is None
    assert (
        model_commands.selection({**params, "destination": path, "existing": path})
        is None
    )


# @verifies REQ-MDL-012
def test_location_key_and_failed_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    pair = CANDIDATES[0]
    _directory(pair).parent.mkdir(parents=True)
    original = tmp_path / "first"
    models._remember(pair, original, b"snapshot", Event())
    with (
        patch.object(Path, "replace", side_effect=PermissionError),
        pytest.raises(PermissionError),
    ):
        models._remember(pair, tmp_path / "second", b"changed", Event())
    assert models.location(pair).directory == original
    for version in (
        replace(pair.model, revision="a" * 40),
        replace(pair.model, bundle_id="other"),
    ):
        other = replace(pair, model=version)
        assert models.location(other).directory == _directory(other)


def test_official_pairs() -> None:
    small, large = CANDIDATES
    assert small.model == ModelVersion(
        "Qwen/Qwen3-VL-4B-Instruct-GGUF", "1cd86afb9a95c410a6038ab3b40d8b578c892266"
    )
    assert large.model == ModelVersion(
        "Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96"
    )
    assert (small.size_bytes, large.size_bytes) == (5116586400, 6186814624)
    for pair in CANDIDATES:
        for weights in (pair.language, pair.mmproj):
            assert len(bytes.fromhex(weights.sha256)) == 32


# @verifies REQ-MDL-001
def test_only_pinned_versions() -> None:
    model = CANDIDATES[0].model
    for unknown in (
        ModelVersion(model.bundle_id, "main"),
        ModelVersion("../", model.revision),
    ):
        with (
            patch("backend.models.build_opener") as network,
            pytest.raises(ModelError, match="Неизвестный"),
        ):
            download(unknown, Event())
        network.assert_not_called()


# @verifies REQ-MDL-003
def test_user_store_independent_of_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    for project in ("A", "B"):
        (tmp_path / project).mkdir()
        monkeypatch.chdir(tmp_path / project)
        for pair in CANDIDATES:
            assert (
                _directory(pair)
                == tmp_path / "RecapStudio/models" / pair.model.revision
            )


def test_redirect() -> None:
    req = Request("https://huggingface.co/")
    handler = _Redirect()
    url = "https://cas-bridge.xethub.hf.co/xet-bridge-us/file?signature=secret"
    redirected = handler.redirect_request(req, BytesIO(), 302, "", HTTPMessage(), url)
    assert redirected and redirected.full_url == url
    for unsafe in ("http://cdn.hf.co/file", "https://fakehf.co/file"):
        with pytest.raises(ModelError):
            handler.redirect_request(req, BytesIO(), 302, "", HTTPMessage(), unsafe)
