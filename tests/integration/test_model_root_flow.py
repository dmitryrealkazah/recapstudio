import os
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from backend import models
from backend.ipc import model_commands
from backend.models import storage
from backend.models.catalog import InstallBundle
from backend.models.comparison import MOBILEFACENET, TALKNET, WESPEAKER
from backend.models.speech_catalog import GIGAAM
from tests.integration.test_model_ipc import PAIR, SELECT, Client, backend, small


def install(client: Client, **params: str) -> str:
    run = client.call("download", **SELECT, **params)["result"]
    while (event := client.read())["event"] == "progress":
        assert event["runId"] == run["runId"]
    assert event["runId"] == run["runId"]
    return str(event["event"])


@pytest.fixture
def connected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(models, "build_opener", Mock(side_effect=AssertionError))
    pair = replace(
        PAIR, language=small(PAIR.language, b"abc"), mmproj=small(PAIR.mmproj, b"de")
    )
    monkeypatch.setattr(models, "CANDIDATES", (pair,))
    source = tmp_path / "source"
    source.mkdir()
    (source / pair.language.filename).write_bytes(b"abc")
    (source / pair.mmproj.filename).write_bytes(b"de")
    models.download(pair.model, Event(), existing=source)
    return source


# @verifies REQ-MDL-014
def test_unmarked_flat_standard_is_discovered(connected: Path) -> None:
    standard = models.standard_root()
    flat = connected.rename(standard / PAIR.model.revision)
    models._record(PAIR).unlink()
    storage.save(standard, str(standard))
    entry = model_commands.catalog(locations=True)["models"][0]
    assert entry["state"] == "damaged"
    assert entry["discoveredDirectory"] == str(flat)
    models.download(PAIR.model, Event(), existing=flat)
    entry = model_commands.catalog(locations=True)["models"][0]
    assert entry["state"] == "downloaded"
    assert "discoveredDirectory" not in entry


# @verifies REQ-MDL-013
# @verifies REQ-MDL-015
def test_never_install_inside_gigaam(
    connected: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    speech = replace(GIGAAM, files=tuple(small(file, b"x") for file in GIGAAM.files))
    monkeypatch.setattr(models, "SPEECH_BUNDLES", (speech,))
    folder = connected.parent / "speech"
    folder.mkdir()
    for file in speech.files:
        (folder / file.filename).write_bytes(b"x")
    models.download(speech.model, Event(), existing=folder)
    storage.save(models.standard_root(), str(folder))
    with pytest.raises(models.ModelError, match="вне комплектов"):
        models.download(PAIR.model, Event())
    for root in (folder, folder / "nested"):
        with pytest.raises(models.ModelError, match="вне комплектов"):
            models.download(PAIR.model, Event(), destination=root)
        with pytest.raises(models.ModelError, match="вне комплектов"):
            models.download(PAIR.model, Event(), copy_to=root)
    assert models.verified_speech_paths(speech.model)[0].parent == folder
    assert models.verified_paths(PAIR.model)[0].parent == connected


# @verifies REQ-MDL-012
# @verifies REQ-MDL-015
@pytest.mark.parametrize("failure", ["cancel", "io", "foreign"])
def test_copy_rollback_at_binding(
    connected: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    root = connected.parent / "target"
    target = root / PAIR.model.revision
    remember = models._remember

    def interrupt(
        bundle: InstallBundle, directory: Path, snapshot: bytes, cancel: Event
    ) -> None:
        assert directory == target and target.is_dir()
        if failure == "foreign":
            (directory / ".verified").write_bytes(b"mine")
        if failure != "cancel":
            raise OSError
        cancel.set()
        remember(bundle, directory, snapshot, cancel)

    with monkeypatch.context() as patch:
        patch.setattr(models, "_remember", interrupt)
        with pytest.raises(
            models.Cancelled if failure == "cancel" else models.ModelError
        ):
            models.download(PAIR.model, Event(), copy_to=root)
    assert models.verified_paths(PAIR.model)[0].parent == connected
    if failure == "foreign":
        assert (target / ".verified").read_bytes() == b"mine"
    else:
        assert not list(root.iterdir())
        models.download(PAIR.model, Event(), copy_to=root)
        assert models.verified_paths(PAIR.model)[0].parent == target


# @verifies REQ-MDL-010
# @verifies REQ-MDL-013
def test_root_priority_and_reset(tmp_path: Path) -> None:
    root = tmp_path / "общая папка"
    standard = tmp_path / "RecapStudio/models"
    revision = PAIR.model.revision
    with backend(tmp_path, "offline") as client:
        for value in (None, 42, "relative", str(root) + "\0"):
            assert (
                client.call("setModelRoot", root=value)["error"]["code"]
                == "invalidParams"
            )
        assert client.call("setModelRoot", root=str(root))["result"] == {}
        assert not root.exists()
    with backend(tmp_path, "ok") as client:
        catalog = client.call("models", locations=True)["result"]
        assert catalog["modelRoot"] == str(root)
        assert catalog["standardRoot"] == str(standard)
        assert "modelRoot" not in client.call("models")["result"]
        for key, group in (
            ("models", "other"),
            ("speechModels", "speech"),
            ("alignmentModels", "speech"),
            ("faceModels", "faces"),
        ):
            for entry in catalog[key]:
                assert entry["defaultDirectory"] == str(
                    root / group / entry["revision"]
                )
                assert entry["directory"] == str(standard / entry["revision"])
        assert {e["defaultDirectory"] for e in catalog["comparisonModels"]} == {
            str(root / "faces" / MOBILEFACENET.model.revision),
            str(root / "voices" / WESPEAKER.model.revision),
            str(root / "voices" / TALKNET.model.revision),
        }
        assert install(client) == "downloaded"
    with backend(tmp_path, "ok") as client:
        entry = client.call("models", locations=True)["result"]["models"][0]
        assert entry["directory"] == str(root / "other" / revision)
        assert entry["state"] == "downloaded"
        assert install(client, destination=str(tmp_path / "own")) == "downloaded"
        assert client.call("setModelRoot", root="")["result"] == {}
    with backend(tmp_path, "offline") as client:
        catalog = client.call("models", locations=True)["result"]
        assert catalog["modelRoot"] == ""
        entry = catalog["models"][0]
        assert entry["defaultDirectory"] == str(standard / revision)
        assert entry["directory"] == str(tmp_path / "own" / revision)
        assert entry["state"] == "downloaded"
        assert (
            root / "other" / revision / PAIR.language.filename
        ).read_bytes() == b"abc"


# @verifies REQ-MDL-014
# @verifies REQ-MDL-011
@pytest.mark.parametrize("layout", ["other", ""])
def test_discovery_is_not_selection(tmp_path: Path, layout: str) -> None:
    root = tmp_path / "found"
    folder = root / layout / PAIR.model.revision
    folder.mkdir(parents=True)
    with backend(tmp_path, "ok") as client:
        assert install(client) == "downloaded"
    with backend(tmp_path, "offline") as client:
        client.call("setModelRoot", root=str(root))
        entry = client.call("models", locations=True)["result"]["models"][0]
        assert entry["discoveredDirectory"] == str(folder)
        assert entry["directory"] == str(
            tmp_path / "RecapStudio/models" / PAIR.model.revision
        )
        assert entry["state"] == "downloaded"
        assert install(client, existing=str(folder)) == "failed"
        assert client.call("models", locations=True)["result"]["models"][0] == entry
        for file in PAIR.files:
            (folder / file.filename).write_bytes(
                (Path(entry["directory"]) / file.filename).read_bytes()
            )
        assert install(client, existing=str(folder)) == "downloaded"
        assert client.call("models", locations=True)["result"]["models"][0][
            "directory"
        ] == str(folder)


# @verifies REQ-MDL-012
# @verifies REQ-MDL-013
def test_unavailable_root_and_corrupt_settings(tmp_path: Path) -> None:
    root = tmp_path / "disk"
    with backend(tmp_path, "ok") as client:
        assert install(client) == "downloaded"
        client.call("setModelRoot", root=str(root))
    root.write_bytes(b"not a disk")
    with backend(tmp_path, "offline") as client:
        catalog = client.call("models", locations=True)["result"]
        assert catalog["modelRoot"] == str(root)
        assert install(client) == "failed"
        assert client.call("models", locations=True)["result"] == catalog
    (tmp_path / "RecapStudio/model-root.json").write_bytes(b"{broken")
    with backend(tmp_path, "offline") as client:
        catalog = client.call("models", locations=True)["result"]
        assert catalog["modelRoot"] == ""
        assert catalog["models"][0]["state"] == "downloaded"
        assert client.call("setModelRoot", root="")["result"] == {}


# @verifies REQ-MDL-015
def test_copy_ipc(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    with backend(tmp_path, "ok") as client:
        assert install(client) == "downloaded"
    with backend(tmp_path, "offline") as client:
        for extra in ({"destination": str(root)}, {"existing": str(root)}):
            assert (
                client.call("download", **SELECT, copyTo=str(root), **extra)["error"][
                    "code"
                ]
                == "invalidModel"
            )
        assert install(client, copyTo=str(root)) == "downloaded"
    with backend(tmp_path, "offline") as client:
        entry = client.call("models", locations=True)["result"]["models"][0]
        assert entry["state"] == "downloaded"
        assert entry["directory"] == str(root / PAIR.model.revision)
        for file in PAIR.files:
            source = (
                tmp_path / "RecapStudio/models" / PAIR.model.revision / file.filename
            )
            target = Path(entry["directory"]) / file.filename
            assert source.read_bytes() == target.read_bytes()
            assert not source.samefile(target)


# @verifies REQ-MDL-015
def test_copy_failures_keep_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(models, "build_opener", Mock(side_effect=AssertionError))
    pair = replace(
        PAIR, language=small(PAIR.language, b"abc"), mmproj=small(PAIR.mmproj, b"de")
    )
    monkeypatch.setattr(models, "CANDIDATES", (pair,))
    root = tmp_path / "copy"
    target = root / pair.model.revision
    with pytest.raises(models.Damaged):
        models.download(pair.model, Event(), copy_to=root)
    source = tmp_path / "source"
    source.mkdir()
    weights = source / pair.language.filename
    weights.write_bytes(b"abc")
    (source / pair.mmproj.filename).write_bytes(b"de")
    marker = source / ".verified"
    marker.write_bytes(b"mine")
    models.download(pair.model, Event(), existing=source)
    previous = models.location(pair)
    with pytest.raises(models.ModelError):
        models.download(pair.model, Event(), copy_to=source / "nested")
    assert not (source / "nested").exists()

    def check_cancel(stage: models.Stage) -> None:
        stop = Event()

        def cancel(step: models.Stage, current: int, total: int, name: str) -> None:
            if step == stage and current:
                stop.set()

        with pytest.raises(models.Cancelled):
            models.download(pair.model, stop, cancel, copy_to=root)
        assert not list(root.iterdir())
        assert models.location(pair) == previous

    check_cancel("download")
    check_cancel("verify")
    target.mkdir()
    (target / weights.name).write_bytes(b"old")
    with pytest.raises(models.ModelError, match="уже существует"):
        models.download(pair.model, Event(), copy_to=root)
    assert (target / weights.name).read_bytes() == b"old"
    info = weights.stat()
    weights.write_bytes(b"bad")
    os.utime(weights, ns=(info.st_atime_ns, info.st_mtime_ns))
    with pytest.raises(models.Damaged, match="SHA-256"):
        models.download(pair.model, Event(), copy_to=tmp_path / "new")
    assert models.location(pair) == previous
    assert marker.read_bytes() == b"mine"
    assert weights.read_bytes() == b"bad"


# @verifies REQ-MDL-013
def test_busy(tmp_path: Path) -> None:
    with backend(tmp_path, "wait") as client:
        run = client.call("download", **SELECT)["result"]
        assert client.read()["event"] == "progress"
        assert (
            client.call("setModelRoot", root=str(tmp_path))["error"]["code"] == "busy"
        )
        assert (
            client.call("download", **SELECT, copyTo=str(tmp_path))["error"]["code"]
            == "busy"
        )
        client.call("stop", **run)
        assert client.read()["event"] == "stopped"
        assert client.call("models", locations=True)["result"]["modelRoot"] == ""
