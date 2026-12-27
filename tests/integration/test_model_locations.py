import os
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from backend import models
from backend.ipc import model_commands
from backend.models.face_catalog import FACE
from backend.models.speech_catalog import GIGAAM, WHISPER
from tests.integration.test_model_ipc import PAIR, SELECT, backend, small


# @verifies REQ-MDL-010
# @verifies REQ-MDL-012
def test_catalog_and_restart(tmp_path: Path) -> None:
    root = tmp_path / "Диск с моделями"
    directory = root / PAIR.model.revision
    with backend(tmp_path, "ok") as client:
        old = client.call("models")["result"]
        catalog = client.call("models", locations=True)["result"]
        for key in ("models", "speechModels", "faceModels"):
            for entry, plain in zip(catalog[key], old[key], strict=True):
                default = str(tmp_path / "RecapStudio/models" / plain["revision"])
                assert entry == {
                    **plain,
                    "directory": default,
                    "defaultDirectory": default,
                }
                assert "directory" not in plain and "defaultDirectory" not in plain
        assert client.call("models", locations=1)["error"]["code"] == "invalidParams"
        assert (
            client.call(
                "download", **SELECT, destination=str(root), existing=str(root)
            )["error"]["code"]
            == "invalidModel"
        )
        run = client.call("download", **SELECT, destination=str(root))["result"]
        while (event := client.read())["event"] == "progress":
            assert event["runId"] == run["runId"]
        assert event["event"] == "downloaded"
    with backend(tmp_path, "offline") as client:
        entry = client.call("models", locations=True)["result"]["models"][0]
        assert entry["directory"] == str(directory)
        assert entry["defaultDirectory"] == catalog["models"][0]["directory"]
        assert entry["state"] == "downloaded"
        external = tmp_path / "другая версия"
        external.mkdir()
        client.call("download", **SELECT, existing=str(external))
        failure = client.read()
        assert failure["event"] == "failed" and failure["stage"] == "verify"
        assert PAIR.language.filename in failure["error"]["message"]
        assert client.call("models", locations=True)["result"]["models"][0] == entry
        for file in PAIR.files:
            (external / file.filename).write_bytes(
                (directory / file.filename).read_bytes()
            )
        client.call("download", **SELECT, existing=str(external))
        while (event := client.read())["event"] == "progress":
            assert event["stage"] == "verify"
        assert event["event"] == "downloaded"
        assert client.call("models", locations=True)["result"]["models"][0][
            "directory"
        ] == str(external)
        external.rename(tmp_path / "перенесён")
        missing = client.call("models", locations=True)["result"]["models"][0]
        assert missing["state"] == "damaged" and missing["directory"] == str(external)
        assert (directory / PAIR.language.filename).read_bytes() == b"abc"


@pytest.fixture
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "profile"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "profile"))
    opener = Mock(side_effect=AssertionError)
    monkeypatch.setattr(models, "build_opener", opener)
    return opener


# @verifies REQ-ASR-004
# @verifies REQ-MDL-011
@pytest.mark.parametrize("extra", ["README", ".cache"])
def test_gigaam_rejects_extra_files_before_switch(
    tmp_path: Path, offline: Mock, monkeypatch: pytest.MonkeyPatch, extra: str
) -> None:
    bundle = replace(GIGAAM, files=tuple(small(file, b"g") for file in GIGAAM.files))
    monkeypatch.setattr(models, "SPEECH_BUNDLES", (bundle,))
    old, new = tmp_path / "old", tmp_path / "new"
    for root in (old, new):
        root.mkdir()
        for file in bundle.files:
            (root / file.filename).write_bytes(b"g")
        (root / ".verified").write_bytes(b"private")
    models.download(bundle.model, Event(), existing=old)
    if extra == ".cache":
        (new / extra).mkdir()
        note = new / extra / "note"
    else:
        note = new / extra
    note.write_bytes(b"mine")
    with pytest.raises(models.Damaged, match="Посторонние.*GigaAM"):
        models.download(bundle.model, Event(), existing=new)
    assert models.verified_speech_paths(bundle.model)[0].parent == old
    assert note.read_bytes() == b"mine"
    for root in (old, new):
        assert (root / ".verified").read_bytes() == b"private"
        assert all((root / file.filename).read_bytes() == b"g" for file in bundle.files)
    offline.assert_not_called()


@pytest.fixture
def connected_default(offline: Mock, monkeypatch: pytest.MonkeyPatch) -> Path:
    pair = replace(
        PAIR, language=small(PAIR.language, b"abc"), mmproj=small(PAIR.mmproj, b"de")
    )
    monkeypatch.setattr(models, "CANDIDATES", (pair,))
    root = models._directory(pair)
    root.mkdir(parents=True)
    (root / pair.language.filename).write_bytes(b"abc")
    (root / pair.mmproj.filename).write_bytes(b"de")
    (root / ".verified").write_bytes(b"mine")
    models.download(pair.model, Event(), existing=root)
    return root


# @verifies REQ-MDL-011
def test_default_download_never_repairs_attached_files(
    connected_default: Path, offline: Mock
) -> None:
    root = connected_default
    models.download(PAIR.model, Event())
    assert (root / ".verified").read_bytes() == b"mine"
    (root / PAIR.mmproj.filename).write_bytes(b"xx")
    with pytest.raises(models.Damaged, match="SHA-256"):
        models.download(PAIR.model, Event())
    assert models.list_models()[0].status == "damaged"
    assert (root / ".verified").read_bytes() == b"mine"
    assert (root / PAIR.language.filename).read_bytes() == b"abc"
    assert (root / PAIR.mmproj.filename).read_bytes() == b"xx"
    offline.assert_not_called()


# @verifies REQ-MDL-011
# @verifies REQ-MDL-012
@pytest.mark.parametrize("damaged", [False, True])
def test_default_protection_survives_switch_and_restart(
    connected_default: Path, tmp_path: Path, damaged: bool
) -> None:
    root = connected_default
    other = tmp_path / "other"
    other.mkdir()
    for file in PAIR.files:
        (other / file.filename).write_bytes((root / file.filename).read_bytes())
    models.download(PAIR.model, Event(), existing=other)
    if damaged:
        (root / PAIR.mmproj.filename).write_bytes(b"xx")
    with backend(tmp_path / "profile", "offline") as client:
        client.call("download", **SELECT)
        while (event := client.read())["event"] == "progress":
            assert event["stage"] == "verify"
        assert event["event"] == ("failed" if damaged else "downloaded")
        if damaged:
            assert "SHA-256" in event["error"]["message"]
    assert models.verified_paths(PAIR.model)[0].parent == (other if damaged else root)
    assert (root / ".verified").read_bytes() == b"mine"
    assert (root / PAIR.language.filename).read_bytes() == b"abc"
    assert (root / PAIR.mmproj.filename).read_bytes() == (b"xx" if damaged else b"de")


# @verifies REQ-MDL-010
# @verifies REQ-MDL-012
def test_download_after_attached_default_moved(
    connected_default: Path, tmp_path: Path, offline: Mock
) -> None:
    moved = connected_default.rename(tmp_path / "moved")
    assert models.list_models()[0].status == "damaged"
    with pytest.raises(models.Damaged):
        models.verified_paths(PAIR.model)
    offline.assert_not_called()
    offline.side_effect = None
    offline.return_value.open.side_effect = [BytesIO(b"abc"), BytesIO(b"de")]
    models.download(PAIR.model, Event())
    assert offline.return_value.open.call_count == 2
    assert models.verified_paths(PAIR.model)[0].parent == connected_default
    assert models.list_models()[0].status == "downloaded"
    assert (moved / ".verified").read_bytes() == b"mine"
    assert (moved / PAIR.language.filename).read_bytes() == b"abc"
    assert (moved / PAIR.mmproj.filename).read_bytes() == b"de"


# @verifies REQ-MDL-012
def test_broken_record_isolated_and_reconnectable(
    connected_default: Path, offline: Mock, tmp_path: Path
) -> None:
    with backend(tmp_path / "profile", "offline") as client:
        before = client.call("models")["result"]
        assert before["models"][0]["state"] == "downloaded"
        models._record(PAIR).write_bytes(b"{broken")
        for options in ({}, {"locations": True}):
            catalog = client.call("models", **options)["result"]
            entry = catalog["models"][0]
            assert entry["state"] == "damaged"
            if options:
                assert entry["directory"] == ""
                assert entry["defaultDirectory"] == str(connected_default)
            else:
                assert "directory" not in entry
                assert catalog["speechModels"] == before["speechModels"]
                assert catalog["faceModels"] == before["faceModels"]
    with pytest.raises(models.Damaged, match="Укажите папку"):
        models.verified_paths(PAIR.model)
    new = tmp_path / "correct"
    new.mkdir()
    for file in PAIR.files:
        (new / file.filename).write_bytes(
            (connected_default / file.filename).read_bytes()
        )
    models.download(PAIR.model, Event(), existing=new)
    assert models.verified_paths(PAIR.model)[0].parent == new
    assert models.list_models()[0].status == "downloaded"
    offline.assert_not_called()


# @verifies REQ-ASR-004
# @verifies REQ-CAST-001
def test_local_recognition_bundles(
    tmp_path: Path, offline: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    face = replace(FACE, files=(small(FACE.files[0], b"a"), small(FACE.files[1], b"b")))
    speech = replace(WHISPER, files=tuple(small(file, b"c") for file in WHISPER.files))
    monkeypatch.setattr(models, "FACE", face)
    monkeypatch.setattr(models, "SPEECH_BUNDLES", (speech,))
    for bundle in (face, speech):
        root = tmp_path / bundle.model.revision
        root.mkdir()
        for index, file in enumerate(bundle.files):
            (root / file.filename).write_bytes(
                (b"a", b"b")[index] if bundle == face else b"c"
            )
        models.download(bundle.model, Event(), existing=root)
        assert not (root / ".verified").exists()
    paths = models.verified_face_paths(Event())
    assert paths == tuple(
        tmp_path / face.model.revision / f.filename for f in face.files
    )
    speech_paths = models.verified_speech_paths(speech.model)
    assert speech_paths == tuple(
        tmp_path / speech.model.revision / f.filename for f in speech.files
    )
    speech_paths[-1].unlink()
    with pytest.raises(models.Damaged):
        models.verified_speech_paths(speech.model)
    assert models.verified_face_paths(Event()) == paths
    assert models.list_speech_models()[0].status == "damaged"
    offline.assert_not_called()


# @verifies REQ-MDL-011
# @verifies REQ-MDL-012
def test_preserve_foreign_data_and_previous_binding(
    tmp_path: Path, offline: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = replace(
        PAIR, language=small(PAIR.language, b"a"), mmproj=small(PAIR.mmproj, b"b")
    )
    monkeypatch.setattr(models, "CANDIDATES", (pair,))
    old = tmp_path / "old"
    new = tmp_path / pair.model.revision
    for directory in (old, new):
        directory.mkdir()
        (directory / pair.language.filename).write_bytes(b"a")
        (directory / pair.mmproj.filename).write_bytes(b"b")
    models.download(pair.model, Event(), existing=old)
    stop = Event()

    def cancel(stage: str, current: int, total: int, name: str) -> None:
        if current == total:
            stop.set()

    with pytest.raises(models.Cancelled):
        models.download(pair.model, stop, cancel, existing=new)
    assert models.verified_paths(pair.model)[0].parent == old
    models.download(pair.model, Event(), existing=new)
    marker = new / ".verified"
    snapshot = models._snapshot(new, pair)
    marker.write_bytes(snapshot)
    language = new / pair.language.filename
    info = language.stat()
    language.write_bytes(b"x")
    os.utime(language, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(models.Damaged, match="SHA-256"):
        models.verified_paths(pair.model)
    assert models.list_models()[0].status == "damaged"
    models.download(pair.model, Event(), existing=old)
    with pytest.raises(models.Damaged, match="SHA-256"):
        models.download(pair.model, Event(), destination=tmp_path)
    assert marker.read_bytes() == snapshot and language.read_bytes() == b"x"
    assert models.verified_paths(pair.model)[0].parent == old
    old.rename(tmp_path / "missing")
    with pytest.raises(models.Damaged):
        models.verified_paths(pair.model)
    offline.assert_not_called()

    offline.side_effect = None
    offline.return_value.open.side_effect = [BytesIO(b"a"), BytesIO(b"b")]
    models.download(pair.model, Event())
    assert models.verified_paths(pair.model)[0].parent == models._directory(pair)
    assert model_commands.catalog(locations=True)["models"][0]["state"] == "downloaded"


# @verifies REQ-MDL-010
# @verifies REQ-MDL-012
def test_cancel_custom_download_and_missing_binding_never_falls_back(
    tmp_path: Path, offline: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    pair = replace(
        PAIR, language=small(PAIR.language, b"a"), mmproj=small(PAIR.mmproj, b"b")
    )
    monkeypatch.setattr(models, "CANDIDATES", (pair,))
    offline.side_effect = None
    offline.return_value.open.side_effect = [BytesIO(data) for data in (b"a", b"b") * 3]
    models.download(pair.model, Event())
    default = models.verified_paths(pair.model)
    root = tmp_path / "custom"
    stop = Event()

    def cancel(stage: str, current: int, total: int, name: str) -> None:
        if stage == "verify" and current == total:
            stop.set()

    with pytest.raises(models.Cancelled):
        models.download(pair.model, stop, cancel, destination=root)
    assert not list(root.iterdir())
    assert models.verified_paths(pair.model) == default
    models.download(pair.model, Event(), destination=root)
    custom = models.verified_paths(pair.model)
    assert custom[0].parent == root / pair.model.revision
    custom[0].parent.rename(root / "relocated")
    assert models.list_models()[0].status == "damaged"
    with pytest.raises(models.Damaged):
        models.verified_paths(pair.model)
    assert [file.read_bytes() for file in default] == [b"a", b"b"]
    models.download(pair.model, Event())
    assert models.verified_paths(pair.model) == default
