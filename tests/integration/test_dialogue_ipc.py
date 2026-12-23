"""Настоящие T09, T32 (чтение), T35 и кэш; вместо CUDA — ответы на Server.chat."""

import json
import os
import runpy
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from backend.cache.files import Files
from backend.generation.transcription import _key
from backend.inference.server import Server, ServerError
from backend.project import Draft, create_project
from tests.integration.test_dialogue_flow import answer
from tests.integration.test_model_ipc import HELLO, Client
from tests.integration.test_speech_model_ipc import BUNDLES
from tests.integration.test_transcription_ipc import EXAMPLE, wait_for

STORY = EXAMPLE[-1]["result"]["dialogue"]


def chat(server: Server, payload: dict[str, Any]) -> dict[str, object]:
    root = Path(os.environ["XDG_DATA_HOME"])
    if (root / "missing").exists():
        raise ServerError("Проверка весов Qwen: нет модели")
    if (root / "invalid").exists():
        return answer(events=[{"segmentIds": ["unknown"], "text": "Ошибка."}])
    if (root / "wait").exists():
        (root / "ready").touch()
        assert server._cancel.wait(10)
    if (root / "replace").exists():
        (root / "Серия.mkv").write_bytes(b"replacement")
    if payload["response_format"]["json_schema"]["name"] == "events":
        return answer(
            events=[
                {"segmentIds": e["segmentIds"], "text": e["text"]}
                for e in STORY["events"]
            ]
        )
    return answer(lines=STORY["lines"])


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    yield from dialogue_client(film, "tests.integration.test_dialogue_ipc")


def dialogue_client(film: Path, module: str) -> Iterator[Client]:
    tmp_path = film.parent
    csv = tmp_path / "выбор.csv"
    csv.write_bytes(b"csv")
    voice = tmp_path / "Диктор"
    voice.mkdir()
    wav = voice / "001.wav"
    wav.write_bytes(b"voice")
    project = create_project(tmp_path / "Проект", Draft("Серия", 5, film, csv, voice))
    saved = project.path.read_bytes()
    Files(project).put(
        _key(film, 2, BUNDLES[0].model),
        json.dumps(EXAMPLE[5]["result"]["transcript"]).encode(),
    )
    with subprocess.Popen(
        [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            module,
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
    assert project.path.read_bytes() == saved
    assert csv.read_bytes() == b"csv" and wav.read_bytes() == b"voice"


@pytest.fixture
def source(client: Client, tmp_path: Path) -> dict[str, str]:
    project = client.call("open", path=str(tmp_path / "Проект"))["result"]
    return {"inputRevision": project["inputRevision"], "transcriptId": "t1"}


def generate(client: Client, source: dict[str, str]) -> dict[str, Any]:
    run = client.call("generateDialogue", **source)["result"]
    while True:
        event = client.read()
        assert event["runId"] == run["runId"] and event["stage"] == "dialogue"
        if event["event"] != "progress":
            return event
        assert 0 < event["current"] <= event["total"]


# @verifies REQ-GEN-007
# @verifies REQ-GEN-015
def test_generate(client: Client, source: dict[str, str], tmp_path: Path) -> None:
    revision = {"inputRevision": source["inputRevision"]}
    size = client.call("cache", **revision)["result"]["bytes"]
    assert client.call("dialogue", **source)["result"] == {"dialogue": None}
    first = generate(client, source)
    assert first["event"] == "dialogueGenerated"
    assert client.call("cache", **revision)["result"]["bytes"] > size
    result = client.call("dialogue", **source, dialogueId=first["dialogueId"])["result"]
    elapsed = result["dialogue"]["elapsedMs"]
    assert type(elapsed) is int and elapsed >= 0
    assert result == {
        "dialogue": STORY
        | {"dialogueId": first["dialogueId"], "mode": "dialogue", "elapsedMs": elapsed}
    }
    second = generate(client, source)
    assert second["dialogueId"] != first["dialogueId"]
    assert client.call("dialogue", **source, dialogueId=first["dialogueId"])[
        "result"
    ] == {"dialogue": None}
    assert (
        client.call("dialogue", **source)["result"]["dialogue"]["dialogueId"]
        == second["dialogueId"]
    )
    assert client.call("versions", **revision)["result"] == {"versions": []}
    assert client.call("clearCache", **revision)["result"] == {"bytes": 0, "errors": []}
    assert not list((tmp_path / "Проект/cache").iterdir())
    assert generate(client, source)["error"]["code"] == "transcriptUnavailable"


# @verifies REQ-GEN-002
def test_failure_and_stop(
    client: Client, source: dict[str, str], tmp_path: Path
) -> None:
    saved = generate(client, source)["dialogueId"]
    (tmp_path / "missing").touch()
    error = generate(client, source)["error"]
    assert error["code"] == "dialogueFailed" and "нет модели" in error["message"]
    assert client.call("exportTranscript", **source)["result"]["count"] == 2
    (tmp_path / "missing").unlink()
    (tmp_path / "invalid").touch()
    assert generate(client, source)["error"]["code"] == "invalidDialogue"
    (tmp_path / "invalid").unlink()
    (tmp_path / "wait").touch()
    run = client.call("generateDialogue", **source)["result"]
    wait_for(tmp_path / "ready")
    for method in ("generateDialogue", "transcribe", "build", "clearCache"):
        assert client.call(method, **source)["error"]["code"] == "busy"
    assert client.call("stop", **run)["result"]["accepted"]
    assert client.read() == {
        "type": "event",
        "stage": "dialogue",
        "event": "stopped",
        **run,
    }
    assert (
        client.call("dialogue", **source)["result"]["dialogue"]["dialogueId"] == saved
    )


# @verifies REQ-GEN-013
def test_changed_input(client: Client, source: dict[str, str], tmp_path: Path) -> None:
    assert (
        client.call("generateDialogue", **source, style="x")["error"]["code"]
        == "invalidParams"
    )
    assert (
        client.call("dialogue", **source, dialogueId=None)["error"]["code"]
        == "invalidParams"
    )
    generate(client, source)
    (tmp_path / "replace").touch()
    assert generate(client, source)["error"]["code"] == "transcriptUnavailable"
    assert client.call("dialogue", **source)["result"] == {"dialogue": None}
    assert not list((tmp_path / "Проект/cache").glob("*.tmp"))
    other = tmp_path / "Другой"
    create_project(other, Draft("Другой", 5))
    revision = client.call("open", path=str(other))["result"]["inputRevision"]
    assert client.call("generateDialogue", **source)["error"]["code"] == "projectError"
    foreign = dict(source, inputRevision=revision)
    assert generate(client, foreign)["error"]["code"] == "transcriptUnavailable"
    assert client.call("dialogue", **foreign)["result"] == {"dialogue": None}


if __name__ == "__main__":
    with patch.object(Server, "chat", chat):
        runpy.run_module("backend", run_name="__main__")
