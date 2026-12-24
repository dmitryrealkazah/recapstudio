"""JSON Lines в отдельном процессе. Вместо весов и OpenCV — заданные обнаружения."""

import json
import os
import runpy
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

import pytest

from backend import models
from backend.cast import store
from backend.ipc import cast_commands, dialogue_commands
from backend.project import Draft, ProjectFile, create_project, open_project
from tests.integration.test_cast_store_flow import _faces
from tests.integration.test_model_ipc import HELLO, Client
from tests.integration.test_transcription_ipc import wait_for


def peer(root: Path) -> None:
    def verify(stop: Event) -> tuple[Path, Path]:
        if (root / "missing").exists():
            raise models.ModelError("Нет YuNet")
        return root / "yunet", root / "sface"

    def detect(
        project: ProjectFile,
        paths: tuple[Path, Path],
        stop: Event,
        progress: Callable[[int, int], None],
    ) -> list[store.Face]:
        if (root / "wait").exists():
            (root / "ready").touch()
            assert stop.wait(10)
            raise InterruptedError
        progress(1, 1)
        return _faces()

    original_save = store.save

    def save(
        project: ProjectFile,
        key: str,
        faces: list[store.Face],
        stop: Event,
        publish: Callable[[Path, Path], None],
    ) -> None:
        def before_replace(tmp: Path, final: Path) -> None:
            if (root / "cancel").exists():
                (root / "pending").touch()
                assert stop.wait(10)
            if (root / "replace").exists():
                (root / "film.mkv").write_bytes(b"other")
            if (root / "change").exists():
                project.path.write_bytes(project.path.read_bytes() + b"\n")
            publish(tmp, final)

        original_save(project, key, faces, stop, before_replace)

    def delayed(read: Callable[..., object]) -> Callable[..., object]:
        def wrapper(*args: object) -> object:
            value = read(*args)
            if (root / "delay").exists():
                (root / "reading").touch()
                wait_for(root / "release")
            return value

        return wrapper

    with (
        patch.object(models, "verified_face_paths", verify),
        patch("backend.cast.detect.detect", detect),
        patch.object(store, "save", save),
        patch.object(cast_commands, "read", delayed(cast_commands.read)),
        patch.object(dialogue_commands, "read", delayed(dialogue_commands.read)),
    ):
        runpy.run_module("backend", run_name="__main__")


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    csv = tmp_path / "монтаж.csv"
    csv.write_bytes(b"csv")
    voice = tmp_path / "Диктор"
    voice.mkdir()
    wav = voice / "001.wav"
    wav.write_bytes(b"voice")
    create_project(tmp_path / "Проект", Draft("Серия", 5, film, csv, voice))
    with subprocess.Popen(
        [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "tests.integration.test_cast_ipc",
            str(tmp_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=dict(os.environ, XDG_DATA_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path)),
    ) as child:
        ipc = Client(child)
        try:
            assert ipc.call("hello", **HELLO)["result"] == HELLO
            yield ipc
        finally:
            assert child.stdin and child.stdout
            child.stdin.close()
            assert child.wait(timeout=15) == 0
            assert not child.stdout.read()
    assert csv.read_bytes() == b"csv"
    assert wav.read_bytes() == b"voice"


@pytest.fixture
def source(client: Client, tmp_path: Path) -> dict[str, str]:
    project = client.call("open", path=str(tmp_path / "Проект"))["result"]
    return {"inputRevision": project["inputRevision"]}


def recognize(client: Client, source: dict[str, str]) -> dict[str, Any]:
    run = client.call("recognizeCast", **source)["result"]
    base = {"type": "event", "runId": run["runId"], "stage": "cast"}
    assert client.read() == dict(base, event="progress", current=1, total=1)
    assert client.read() == dict(base, event="castReady")
    result: dict[str, Any] = client.call("cast", **source)["result"]["cast"]
    return result


# @verifies REQ-CAST-003
# @verifies REQ-CAST-004
def test_catalog(client: Client, source: dict[str, str], tmp_path: Path) -> None:
    assert client.call("cast", **source)["result"] == {"cast": None}
    old = recognize(client, source)
    (tmp_path / "missing").touch()
    group = dict(source, castId=old["castId"], id="P001")
    assert client.call("castFaces", **group, offset=1)["result"] == {
        "faces": old["groups"][0]["samples"][1:],
        "total": 3,
    }
    assert "error" in client.call("castFaces", **group, offset=False)
    assert "error" in client.call("editCast", **group, action="move", faceIds=[{}])
    assert "error" in client.call("cast", **source, extra=True)
    assert "error" in client.call("recognizeCast", **source, extra=True)
    assert "error" in client.call("recognizeCast", inputRevision=[])
    edited = client.call("editCast", **group, action="rename", name="Ира")["result"][
        "cast"
    ]
    assert edited["groups"][0]["name"] == "Ира"
    assert "error" in client.call("editCast", **group, action="rename", name="Другое")
    assert "error" in client.call("castFaces", **group, offset=0)
    assert client.call("cast", **source)["result"]["cast"] == edited


# @verifies REQ-CAST-005
def test_clear_and_repeat(client: Client, source: dict[str, str]) -> None:
    old = recognize(client, source)
    edited = client.call(
        "editCast",
        **source,
        castId=old["castId"],
        id="P001",
        action="exclude",
        excluded=True,
    )["result"]["cast"]
    assert edited["groups"][0]["excluded"]
    assert client.call("clearCache", **source)["result"]["bytes"] == 0
    assert client.call("cast", **source)["result"]["cast"] is None
    assert recognize(client, source) == edited


# @verifies REQ-CAST-001
# @verifies REQ-CAST-002
def test_failure_and_stop(
    client: Client, source: dict[str, str], tmp_path: Path
) -> None:
    old = recognize(client, source)
    (tmp_path / "missing").touch()
    run = client.call("recognizeCast", **source)["result"]
    failed = client.read()
    assert failed["event"] == "failed" and failed["runId"] == run["runId"]
    assert failed["error"]["message"] == "Нет YuNet"
    (tmp_path / "missing").unlink()
    (tmp_path / "wait").touch()
    run = client.call("recognizeCast", **source)["result"]
    wait_for(tmp_path / "ready")
    for method in ("clearCache", "editCast", "recognizeCast", "build", "cast"):
        assert client.call(method, **source)["error"]["code"] == "busy"
    assert client.call("stop", **run)["result"]["accepted"]
    assert client.read() == dict(run, type="event", event="stopped", stage="cast")
    assert client.call("cast", **source)["result"]["cast"] == old


# @verifies REQ-GEN-015
# @verifies REQ-CAST-002
@pytest.mark.parametrize("flag", ["change", "replace", "cancel"])
def test_publication(
    client: Client, source: dict[str, str], tmp_path: Path, flag: str
) -> None:
    (tmp_path / flag).touch()
    run = client.call("recognizeCast", **source)["result"]
    assert client.read()["event"] == "progress"
    if flag == "cancel":
        wait_for(tmp_path / "pending")
        assert client.call("stop", **run)["result"]["accepted"]
    terminal = client.read()
    assert terminal["runId"] == run["runId"]
    assert terminal["event"] == ("stopped" if flag == "cancel" else "failed")
    assert not list((tmp_path / "Проект/cache").iterdir())
    assert (tmp_path / "монтаж.csv").read_bytes() == b"csv"
    assert (tmp_path / "Диктор/001.wav").read_bytes() == b"voice"


# @verifies REQ-CAST-004
def test_external_edit(client: Client, source: dict[str, str], tmp_path: Path) -> None:
    old = recognize(client, source)
    group = {"castId": old["castId"], "id": "P001"}
    project = open_project(tmp_path / "Проект")
    edited = store.edit(project, dict(group, action="rename", name="Ира"))
    assert edited["castId"] != old["castId"]
    stale = client.call("editCast", **source, **group, action="rename", name="Оля")
    assert "устарел" in stale["error"]["message"]
    assert client.call("cast", **source)["result"]["cast"] == edited


# @verifies REQ-CAST-003
# @verifies REQ-CAST-004
@pytest.mark.parametrize(
    ("method", "change"),
    [
        ("dialogue", "dialogue"),
        ("dialogue", "multimodal"),
        ("dialogue", "characters"),
        ("cast", "clear"),
        ("castFaces", "recognize"),
        ("cast", "project"),
        ("castFaces", "project"),
        ("cast", "film"),
        ("castFaces", "film"),
    ],
)
def test_late_response(
    client: Client, source: dict[str, str], tmp_path: Path, method: str, change: str
) -> None:
    old = recognize(client, source)
    group = dict(source, castId=old["castId"], id="P001")
    (tmp_path / "delay").touch()
    params = {
        "cast": source,
        "dialogue": dict(source, transcriptId="t1", mode=change),
        "castFaces": dict(group, offset=0),
    }[method]
    stream = client.process.stdin
    assert stream
    command = {
        "type": "command",
        "requestId": "late",
        "method": method,
        "params": params,
    }
    stream.write(json.dumps(command).encode() + b"\n")
    stream.flush()
    wait_for(tmp_path / "reading")
    if method == "dialogue":
        assert "result" in client.call("editCast", **group, action="rename", name="Ира")
    elif change == "project":
        path = tmp_path / "Проект/project.json"
        path.write_bytes(path.read_bytes() + b"\n")
    elif change == "film":
        replacement = tmp_path / "other.mkv"
        replacement.write_bytes(b"next")
        replacement.replace(tmp_path / "film.mkv")
    elif change == "clear":
        assert "result" in client.call("clearCache", **source)
    else:
        assert "result" in client.call("recognizeCast", **source)
        assert client.read()["event"] == "progress"
        assert client.read()["event"] == "castReady"
    (tmp_path / "release").touch()
    response = client.read()
    assert response["requestId"] == "late"
    if change in ("dialogue", "multimodal"):
        assert response["result"] == {"dialogue": None}
    else:
        assert response["error"]["code"] == "projectError"


if __name__ == "__main__":
    peer(Path(sys.argv[1]))
