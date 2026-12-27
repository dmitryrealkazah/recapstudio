import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from backend import models
from backend.contracts import ipc
from backend.ipc import model_commands
from backend.models.comparison import COMPARISON_BUNDLES
from backend.models.face_catalog import FACE
from backend.models.speech_catalog import WHISPER
from tests.integration.test_model_ipc import backend, small


# @verifies REQ-MDL-010
def test_comparison_catalog_only_with_locations(tmp_path: Path) -> None:
    with backend(tmp_path, "offline") as client:
        plain = client.call("models")["result"]
        located = client.call("models", locations=True)["result"]
    assert set(plain) == {"models", "speechModels", "faceModels"}
    for bundle in COMPARISON_BUNDLES.values():
        for key in plain:
            for catalog in (plain, located):
                assert all(
                    e["bundleId"] != bundle.model.bundle_id for e in catalog[key]
                )
    assert located["comparisonModels"] == [
        {
            "bundleId": bundle.model.bundle_id,
            "revision": bundle.model.revision,
            "title": bundle.title,
            "files": [
                {"filename": bundle.files[0].filename, "sizeBytes": bundle.size_bytes}
            ],
            "state": "available",
            "directory": str(tmp_path / "RecapStudio/models" / bundle.model.revision),
            "defaultDirectory": str(
                tmp_path / "RecapStudio/models" / bundle.model.revision
            ),
        }
        for bundle in COMPARISON_BUNDLES.values()
    ]


# @verifies REQ-CAST-001
# @verifies REQ-MDL-010
@pytest.mark.parametrize("key", ["mobilefacenet", "wespeaker", "talknet"])
def test_independent_install_and_offline_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    for other in (WHISPER, FACE):
        models.location(other).default.mkdir(parents=True)
    original = COMPARISON_BUNDLES[key]
    file = small(original.files[0], b"abc")
    bundle = replace(original, files=(file,))
    monkeypatch.setitem(COMPARISON_BUNDLES, key, bundle)
    fetch = Mock(return_value=BytesIO(b"abc"))
    monkeypatch.setattr(models, "build_opener", Mock(return_value=Mock(open=fetch)))
    stop = Event()
    before = model_commands.catalog()
    with pytest.raises(models.ModelError, match="Скачайте"):
        models.verified_comparison_path(key, stop)
    fetch.assert_not_called()
    root = tmp_path / "на выбор"
    params: dict[str, object] = {
        "bundleId": bundle.model.bundle_id,
        "revision": bundle.model.revision,
        "destination": str(root),
    }
    selected = model_commands.selection(params)
    assert selected == bundle.model
    progress: list[ipc.Progress] = []
    result = model_commands.download(
        selected, "comparison", stop, progress.append, params
    )
    assert result["event"] == "downloaded"
    assert {p["stage"] for p in progress} == {"download", "verify"}
    fetch.assert_called_once_with(bundle.url(file), timeout=30)
    fetch.reset_mock()
    path = models.verified_comparison_path(key, stop)
    assert path == root / selected.revision / file.filename
    assert model_commands.catalog() == before

    # @verifies REQ-MDL-011
    # @verifies REQ-MDL-012
    external = tmp_path / "готовые веса"
    external.mkdir()
    copy = external / file.filename
    copy.write_bytes(b"bad")
    with pytest.raises(models.Damaged, match="SHA-256"):
        models.download(selected, stop, existing=external)
    assert models.verified_comparison_path(key, stop) == path
    copy.write_bytes(b"abc")
    models.download(selected, stop, existing=external)
    assert models.verified_comparison_path(key, stop) == copy
    info = copy.stat()
    copy.write_bytes(b"bad")
    os.utime(copy, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(models.Damaged, match="SHA-256"):
        models.verified_comparison_path(key, stop)
    entries = model_commands.catalog(locations=True)["comparisonModels"]
    for entry in entries:
        if entry["bundleId"] == selected.bundle_id:
            assert entry["directory"] == str(external)
            assert entry["state"] == "damaged"
        else:
            assert entry["state"] == "available"
    assert copy.read_bytes() == b"bad" and path.read_bytes() == b"abc"
    fetch.assert_not_called()
