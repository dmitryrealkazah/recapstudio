import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock, call

import pytest

from backend import models
from backend.contracts import ipc
from backend.ipc import model_commands
from backend.models import _staging
from backend.models.catalog import QWEN_4B
from backend.models.face_catalog import FACE
from backend.models.speech_catalog import WHISPER
from tests.integration.test_model_ipc import small

PAIR = replace(FACE, files=(small(FACE.files[0], b"abc"), small(FACE.files[1], b"de")))


@pytest.fixture
def network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(models, "FACE", PAIR)
    fetch = Mock(side_effect=[BytesIO(b"abc"), BytesIO(b"de")])
    monkeypatch.setattr(models, "build_opener", Mock(return_value=Mock(open=fetch)))
    return fetch


# @verifies REQ-CAST-001
# @verifies REQ-GEN-002
@pytest.mark.parametrize("index", [0, 1])
def test_catalog_install_and_offline_verification(network: Mock, index: int) -> None:
    before = model_commands.catalog()
    params = {"bundleId": PAIR.model.bundle_id, "revision": PAIR.model.revision}
    assert before["faceModels"] == [
        {
            **params,
            "title": PAIR.title,
            "files": [
                {"filename": file.filename, "sizeBytes": file.size_bytes}
                for file in PAIR.files
            ],
            "state": "available",
        }
    ]
    for entry in [*before["models"], *before["speechModels"]]:
        assert entry["bundleId"] != PAIR.model.bundle_id
        assert (
            model_commands.selection({**params, "revision": entry["revision"]}) is None
        )
    stop = Event()
    with pytest.raises(models.ModelError, match="Распознавание лиц.*YuNet-SFace"):
        models.verified_face_paths(stop)
    network.assert_not_called()
    model = model_commands.selection(dict(params))
    assert model == PAIR.model
    updates: list[ipc.Progress] = []
    result = model_commands.download(model, "f1", stop, updates.append)
    assert result["event"] == "downloaded"
    assert network.call_args_list == [call(PAIR.url(f), timeout=30) for f in PAIR.files]
    assert [(u["stage"], u["filename"], u["current"], u["total"]) for u in updates] == [
        (stage, PAIR.files[i].filename, count, 5)
        for stage in ("download", "verify")
        for i, count in ((0, 0), (0, 3), (1, 3), (1, 5))
    ]
    assert model_commands.catalog()["faceModels"][0]["state"] == "downloaded"
    network.reset_mock()
    paths = models.verified_face_paths(stop)
    assert [p.read_bytes() for p in paths] == [b"abc", b"de"]
    path = paths[index]
    info = path.stat()
    path.write_bytes(b"x" * info.st_size)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(models.Damaged, match="SHA-256"):
        models.verified_face_paths(stop)
    after = model_commands.catalog()
    assert after["faceModels"][0]["state"] == "damaged"
    assert after["models"] == before["models"]
    assert after["speechModels"] == before["speechModels"]
    network.assert_not_called()


# @verifies REQ-CAST-001
@pytest.mark.parametrize("stage", ["download", "verify"])
def test_stop_on_sface(network: Mock, stage: str, tmp_path: Path) -> None:
    stop = Event()

    def cancel(update: ipc.Progress) -> None:
        if update["stage"] == stage and update["filename"] == PAIR.files[1].filename:
            stop.set()

    result = model_commands.download(PAIR.model, "f2", stop, cancel)
    assert result["event"] == "stopped" and result["stage"] == stage
    assert model_commands.catalog()["faceModels"][0]["state"] == "available"
    assert not list((tmp_path / "RecapStudio/models").iterdir())
    with pytest.raises(models.Cancelled):
        models.verified_face_paths(stop)


# @verifies REQ-CAST-001
@pytest.mark.parametrize("locked_owner", [True, False])
def test_locked_face_recovery_is_local(
    network: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locked_owner: bool
) -> None:
    root = tmp_path / "RecapStudio/models"
    with _staging.exclusive(root), _staging.attempt(root, PAIR) as staging:
        hold = staging.parent / "hold"
        hold.touch()
        partial = staging / PAIR.files[0].filename
        partial.write_bytes(b"a")
    hold.unlink()
    locked = staging.parent / ".owner" if locked_owner else partial
    installed = root / PAIR.model.revision
    original = Path.lstat

    def blocked(path: Path) -> os.stat_result:
        if path in (locked, installed / PAIR.files[0].filename):
            raise PermissionError
        return original(path)

    monkeypatch.setattr(Path, "lstat", blocked)
    with pytest.raises(models.ModelError, match="Нет доступа"):
        models.download(PAIR.model, Event())
    network.assert_not_called()
    installed.mkdir()
    for file, data in zip(PAIR.files, (b"abc", b"de"), strict=True):
        (installed / file.filename).write_bytes(data)
    qwen = replace(
        QWEN_4B,
        language=small(QWEN_4B.language, b"abc"),
        mmproj=small(QWEN_4B.mmproj, b"de"),
    )
    speech = replace(WHISPER, files=(small(WHISPER.files[0], b"abc"),))
    monkeypatch.setattr(models, "CANDIDATES", (qwen,))
    monkeypatch.setattr(models, "SPEECH_BUNDLES", (speech,))
    network.side_effect = [BytesIO(b"abc"), BytesIO(b"de"), BytesIO(b"abc")]
    for bundle in (qwen, speech):
        assert models.download(bundle.model, Event()).status == "downloaded"
    catalog = model_commands.catalog()
    assert catalog["faceModels"][0]["state"] == "damaged"
    assert catalog["models"][0]["state"] == "downloaded"
    assert catalog["speechModels"][0]["state"] == "downloaded"
    assert partial.read_bytes() == b"a"
