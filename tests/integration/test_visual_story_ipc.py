"""T09 с настоящим MKV, T44 и T45; подменены ответы локальной Qwen."""

import json
import os
import runpy
import subprocess
import sys
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from backend.cache.files import Files
from backend.cast import store
from backend.inference.server import Server, ServerError
from backend.models.catalog import QWEN_8B
from backend.project import open_project
from tests.fixtures.vertical import ffmpeg
from tests.integration.test_cast_store_flow import _faces, _save
from tests.integration.test_dialogue_flow import answer
from tests.integration.test_dialogue_ipc import STORY, chat, dialogue_client, generate
from tests.integration.test_model_ipc import Client
from tests.integration.test_transcription_ipc import EXAMPLE, wait_for


def visual_chat(server: Server, payload: dict[str, Any]) -> dict[str, object]:
    assert server._settings.model == QWEN_8B.model
    root = Path(os.environ["XDG_DATA_HOME"])
    content = payload["messages"][1]["content"]
    if isinstance(content, list):
        assert any(item["type"] == "image_url" for item in content)
        if (root / "replace_frame").exists():
            (root / "Серия.mkv").write_bytes(b"replacement")
        if (root / "failure").exists():
            raise ServerError("Ошибка анализа кадра")
        if (root / "empty").exists():
            return answer(events=[])
        extra: dict[str, object] = (
            {"roles": []} if "faces" in json.loads(content[0]["text"]) else {}
        )
        return answer(
            events=[
                {"sourceIds": ["F2"], "text": "Она спрятала ключ.", **extra},
                {"sourceIds": ["S1"], "text": "Она сообщила о находке.", **extra},
            ]
        )
    return chat(server, payload)


_popen = subprocess.Popen


def slow_png(command: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
    root = Path(os.environ["XDG_DATA_HOME"])
    if "image2pipe" in command and (root / "slow").exists():
        process = _popen(
            [sys.executable, "-c", "import time; time.sleep(20)"], **kwargs
        )
        (root / "decoding").write_text(command[-1], encoding="utf-8")
        return process
    return _popen(command, **kwargs)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=12",
        "-c:v",
        "libx264",
        str(film),
    )
    yield from dialogue_client(film, "tests.integration.test_visual_story_ipc")


@pytest.fixture
def visual(client: Client, tmp_path: Path) -> dict[str, str]:
    project = client.call("open", path=str(tmp_path / "Проект"))["result"]
    return {
        "inputRevision": project["inputRevision"],
        "transcriptId": "t1",
        "mode": "multimodal",
    }


# @verifies REQ-GEN-007
# @verifies REQ-GEN-016
def test_legacy_and_clear(
    client: Client, visual: dict[str, str], tmp_path: Path
) -> None:
    files = Files(open_project(tmp_path / "Проект"))
    files.put("dialogue-" + sha256(b"t1").hexdigest(), json.dumps(STORY).encode())
    speech = dict(visual, mode="dialogue")
    for method in ("generateDialogue", "dialogue"):
        invalid = client.call(method, **dict(visual, mode="auto"))
        assert invalid["error"]["code"] == "invalidParams"
    assert client.call("dialogue", **visual)["result"]["dialogue"] is None
    first = generate(client, visual)["dialogueId"]
    second = generate(client, visual)["dialogueId"]
    assert second != first
    assert (
        client.call("dialogue", **visual, dialogueId=first)["result"]["dialogue"]
        is None
    )
    assert (
        client.call("dialogue", **speech, dialogueId=second)["result"]["dialogue"]
        is None
    )
    assert client.call("dialogue", **speech)["result"]["dialogue"] == STORY
    default = {"inputRevision": visual["inputRevision"], "transcriptId": "t1"}
    assert client.call("dialogue", **default)["result"]["dialogue"] == STORY
    params = {"inputRevision": visual["inputRevision"]}
    assert client.call("clearCache", **params)["result"] == {"bytes": 0, "errors": []}
    assert not list(files.root.iterdir())


# @verifies REQ-GEN-004
# @verifies REQ-GEN-005
def test_visual_sources(client: Client, visual: dict[str, str]) -> None:
    run = generate(client, visual)
    story = client.call("dialogue", **visual, dialogueId=run["dialogueId"])["result"][
        "dialogue"
    ]
    assert story["mode"] == "multimodal" and story["transcriptId"] == "t1"
    assert type(story["elapsedMs"]) is int and story["elapsedMs"] > 0
    speech, silent = story["events"]
    assert speech["segmentIds"] == ["s1"] and speech["frames"] == []
    assert silent["segmentIds"] == []
    assert silent["frames"] == [{"frameId": "f75", "timeMs": 3000}]
    assert story["lines"][0]["eventIds"] == [speech["eventId"], silent["eventId"]]


# @verifies REQ-FACT-013
# @verifies REQ-CAST-006
def test_saved_narrator_only_in_characters(
    client: Client, visual: dict[str, str], tmp_path: Path
) -> None:
    project = open_project(tmp_path / "Проект")
    _save(project, _faces())
    version = store.cast_id(project)
    assert version
    # Старый журнал без streamIndex: t1 однозначно задаёт дорожку.
    rows = [
        dict(
            s,
            status="narrator",
            basis="narrator",
            reason="Повествование",
            frameIds=[],
            faceId="",
            voice="raw",
        )
        for s in EXAMPLE[5]["result"]["transcript"]["segments"]
    ]
    store.automate(
        project,
        version,
        os.replace,
        names={},
        dialogues={
            "voiceModel": "tracks",
            "transcriptId": "t1",
            "speakers": rows,
        },
    )
    for mode in ("characters", "multimodal", "dialogue"):
        params = dict(visual, mode=mode)
        run = generate(client, params)
        result = client.call("dialogue", **params, dialogueId=run["dialogueId"])[
            "result"
        ]["dialogue"]
        if mode == "characters":
            assert result["castId"] == store.cast_id(project)
            assert result["voiceModel"] == "tracks" and result["streamIndex"] == 2
            (source,) = result["events"][0]["speakers"]
            assert source["basis"] == "narrator" and source["segmentId"] == "s1"
            assert not source["faceId"] and not source["name"] and "voice" not in source
            assert result["events"][1]["speakers"] == []
        else:
            assert "voiceModel" not in result
            assert all("speakers" not in e for e in result["events"])


# @verifies REQ-GEN-002
# @verifies REQ-GEN-016
def test_failure_and_stop_during_decode(
    client: Client, visual: dict[str, str], tmp_path: Path
) -> None:
    speech = dict(visual, mode="dialogue")
    saved = [generate(client, params)["dialogueId"] for params in (speech, visual)]
    for flag, reason in (
        ("empty", "за всю серию"),
        ("failure", "Ошибка анализа кадра"),
    ):
        (tmp_path / flag).touch()
        assert reason in generate(client, visual)["error"]["message"]
        (tmp_path / flag).unlink()
    (tmp_path / "slow").touch()
    run = client.call("generateDialogue", **visual)["result"]
    ready = tmp_path / "decoding"
    wait_for(ready)
    assert client.call("stop", **run)["result"]["accepted"]
    assert client.read() == {
        "type": "event",
        "stage": "dialogue",
        "event": "stopped",
        **run,
    }
    assert not Path(ready.read_text(encoding="utf-8")).parent.exists()
    (tmp_path / "slow").unlink()

    # Сервер возвращает готовый сценарий уже после запроса остановки.
    (tmp_path / "wait").touch()
    run = client.call("generateDialogue", **visual)["result"]
    assert client.read()["event"] == "progress"
    wait_for(tmp_path / "ready")
    assert client.call("stop", **run)["result"]["accepted"]
    assert client.read() == {
        "type": "event",
        "stage": "dialogue",
        "event": "stopped",
        **run,
    }
    for params, expected in zip((speech, visual), saved, strict=True):
        assert (
            client.call("dialogue", **params)["result"]["dialogue"]["dialogueId"]
            == expected
        )


# @verifies REQ-GEN-013
# @verifies REQ-GEN-015
@pytest.mark.parametrize("flag", ["replace_frame", "replace"])
def test_replace_during_frame_or_script(
    client: Client, visual: dict[str, str], tmp_path: Path, flag: str
) -> None:
    for mode in ("dialogue", "multimodal"):
        assert generate(client, dict(visual, mode=mode))["event"] == "dialogueGenerated"
    files = Files(open_project(tmp_path / "Проект"))
    files.index()
    saved = {key: files.get(key) for key in files.keys("dialogue")}
    assert len(saved) == 2
    (tmp_path / flag).touch()
    assert generate(client, visual)["error"]["code"] == "transcriptUnavailable"
    for mode in ("dialogue", "multimodal"):
        assert (
            client.call("dialogue", **dict(visual, mode=mode))["result"]["dialogue"]
            is None
        )
    assert all(files.get(key) == value for key, value in saved.items())
    assert not list(files.root.glob("*.tmp"))


if __name__ == "__main__":
    with (
        patch.object(Server, "chat", visual_chat),
        patch.object(subprocess, "Popen", slow_png),
    ):
        runpy.run_module("backend", run_name="__main__")
