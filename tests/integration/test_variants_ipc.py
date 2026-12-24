"""Отдельный backend, настоящий проект и кэш, без весов и сетевых запросов."""

import json
import os
import runpy
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

import pytest

from backend.cache.files import Files
from backend.generation.scenes import Scene
from backend.inference.local_api import Target
from backend.inference.server import ServerError
from backend.ipc import scene_commands
from backend.project import open_project
from tests.integration.test_dialogue_ipc import STORY, dialogue_client
from tests.integration.test_model_ipc import HELLO, Client, backend
from tests.integration.test_scenes_ipc import CARD, seed
from tests.integration.test_transcription_ipc import wait_for

TARGET: Target = {
    "baseUrl": "http://127.0.0.1:9000/v1",
    "model": "тест",
    "context": 32768,
    "reasoning": "low",
}
SOURCE = {"transcriptId": "t1", "dialogueId": "d1", "mode": "dialogue"}
EXTERNAL = {"scenes": TARGET}
PASSAGE = {"text": "Героиня нашла ключ.", "sceneIds": [1]}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    yield from dialogue_client(film, "tests.integration.test_variants_ipc")


@pytest.fixture
def source(client: Client, tmp_path: Path) -> dict[str, Any]:
    revision = client.call("open", path=str(tmp_path / "Проект"))["result"][
        "inputRevision"
    ]
    seed(tmp_path, "dialogue", "d1")
    return dict(SOURCE, inputRevision=revision)


def run(client: Client, method: str, **params: object) -> dict[str, Any]:
    request = client.call(method, **params)["result"]
    event = client.read()
    if method == "generateNarrative" and event["event"] == "progress":
        assert event == dict(
            type="event",
            event="progress",
            stage="narrative",
            current=1,
            total=3,
            **request,
        )
        event = client.read()
    assert event["runId"] == request["runId"]
    return event


def start_diagnostic(
    client: Client, tmp_path: Path, method: str, **params: object
) -> None:
    command = {
        "type": "command",
        "requestId": "diagnose",
        "method": method,
        "params": params,
    }
    assert client.process.stdin
    client.process.stdin.write(json.dumps(command).encode() + b"\n")
    client.process.stdin.flush()
    wait_for(tmp_path / "diagnosing")


# @verifies REQ-LLM-001
@pytest.mark.parametrize("method", ["probeModel", "localModels"])
def test_diagnostics_without_project(
    client: Client, tmp_path: Path, method: str
) -> None:
    probe = method == "probeModel"
    params = (
        {"target": TARGET, "vision": True} if probe else {"baseUrl": TARGET["baseUrl"]}
    )
    assert (
        client.call(method, **params, extra=False)["error"]["code"] == "invalidParams"
    )
    assert "error" in client.call("probeModel", target=TARGET, vision=1)
    start_diagnostic(client, tmp_path, method, **params)
    # Медленная диагностика не удерживает блокировку диспетчера.
    assert client.call("hello", **HELLO)["result"] == HELLO
    (tmp_path / "release").touch()
    assert client.read() == {
        "type": "response",
        "requestId": "diagnose",
        "result": {"ok": True} if probe else {"models": [TARGET["model"]]},
    }


# @verifies REQ-LLM-003
def test_read_during_probe(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    selected = dict(source, sceneModels=EXTERNAL)
    version = run(client, "generateScenes", **selected, analysisId=None)["analysisId"]
    saved = run(client, "generateNarrative", **selected, analysisId=version)[
        "narrativeId"
    ]
    start_diagnostic(client, tmp_path, "probeModel", target=TARGET, vision=False)
    try:
        (entry,) = client.call("sceneSources", inputRevision=source["inputRevision"])[
            "result"
        ]["sources"]
        assert entry["variants"][0]["narratives"][0]["narrativeId"] == saved
        assert (
            client.call("scenes", **selected)["result"]["analysis"]["analysisId"]
            == version
        )
        assert (
            client.call("narrative", **selected, analysisId=version)["result"][
                "result"
            ]["narrativeId"]
            == saved
        )
    finally:
        (tmp_path / "release").touch()
    assert client.read()["result"] == {"ok": True}


# @verifies REQ-SCN-004
def test_save_scenes_during_dialogue(
    client: Client,
    source: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    selected = dict(source, sceneModels=EXTERNAL)
    version = run(client, "generateScenes", **selected, analysisId=None)["analysisId"]
    (tmp_path / "pause_dialogue").touch()
    with backend(tmp_path, "offline") as editor:
        revision = editor.call("open", path=str(tmp_path / "Проект"))["result"][
            "inputRevision"
        ]
        request = client.call(
            "generateDialogue", inputRevision=source["inputRevision"], transcriptId="t1"
        )["result"]
        wait_for(tmp_path / "generating")
        try:
            edited = editor.call(
                "saveScenes",
                **dict(selected, inputRevision=revision),
                analysisId=version,
                scenes=[dict(CARD, title="Правка")],
            )["result"]["analysis"]
        finally:
            (tmp_path / "resume").touch()
        event = client.read()
        assert event["runId"] == request["runId"] and event["event"] == "failed"
        assert "Сцены изменились" in event["error"]["message"]
        assert client.call("scenes", **selected)["result"]["analysis"] == edited
        assert not list((tmp_path / "Проект/cache").glob("*.tmp"))


# @verifies REQ-CACHE-007
def test_recover_checksum_mismatch(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    cache = tmp_path / "Проект/cache"

    def damage(kind: str) -> None:
        (path,) = cache.glob(f"*-{kind}-*.bin")
        path.write_bytes(path.read_bytes()[:-1])

    damage("dialogue")
    assert client.call("dialogue", **source)["result"]["dialogue"] is None
    source["dialogueId"] = run(
        client,
        "generateDialogue",
        transcriptId="t1",
        inputRevision=source["inputRevision"],
    )["dialogueId"]
    selected = dict(source, sceneModels=EXTERNAL)
    first = run(client, "generateScenes", **selected, analysisId=None)["analysisId"]
    damage("scenes")
    assert client.call("scenes", **selected)["result"]["analysis"] is None
    selected["analysisId"] = run(client, "generateScenes", **selected, analysisId=None)[
        "analysisId"
    ]
    assert selected["analysisId"] != first
    old = run(client, "generateNarrative", **selected)["narrativeId"]
    damage("narrative")
    assert client.call("narrative", **selected)["result"]["result"] is None
    new = run(client, "generateNarrative", **selected)["narrativeId"]
    assert new != old
    assert (
        client.call("narrative", **selected)["result"]["result"]["narrativeId"] == new
    )
    assert (
        client.call("clearCache", inputRevision=source["inputRevision"])["result"][
            "errors"
        ]
        == []
    )
    assert not list(cache.iterdir())


# @verifies REQ-LLM-002
# @verifies REQ-LLM-003
def test_offline_variants(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    first = run(client, "generateScenes", **source, analysisId=None)["analysisId"]
    selected = dict(source, sceneModels=EXTERNAL)
    second = run(client, "generateScenes", **selected, analysisId=None)["analysisId"]
    assert first != second
    other = dict(source, models={"events": TARGET})
    del other["dialogueId"]
    other["dialogueId"] = run(client, "generateDialogue", **other)["dialogueId"]
    assert other["dialogueId"] == "d2"
    selected["analysisId"] = second
    saved = {}
    for models in ({}, {"recap": TARGET}):
        event = run(client, "generateNarrative", **selected, storyModels=models)
        assert event["event"] == "narrativeReady" and event["stage"] == "narrative"
        saved[event["narrativeId"]] = models
    assert len(saved) == 2
    (tmp_path / "offline").touch()
    assert "error" in client.call("localModels", baseUrl=TARGET["baseUrl"])
    (tmp_path / "contact").unlink()
    revision = client.call("open", path=str(tmp_path / "Проект"))["result"][
        "inputRevision"
    ]
    source["inputRevision"] = other["inputRevision"] = selected["inputRevision"] = (
        revision
    )
    assert client.call("dialogue", **source)["result"]["dialogue"]["dialogueId"] == "d1"
    assert client.call("dialogue", **other)["result"]["dialogue"]["dialogueId"] == "d2"
    sources = client.call("sceneSources", inputRevision=revision)["result"]["sources"]
    by_id = {s["dialogueId"]: s for s in sources}
    assert by_id["d2"]["models"] == other["models"] and "variants" not in by_id["d2"]
    variants = {v["analysisId"]: v for v in by_id["d1"]["variants"]}
    assert variants.keys() == {first, second}
    assert variants[first]["sceneModels"] == {} and not variants[first]["narratives"]
    variant = variants[second]
    assert variant["sceneModels"] == EXTERNAL and not variant["edited"]
    assert (
        variant["sceneCount"] == variant["blockCount"] == 1
        and variant["elapsedMs"] >= 0
    )
    assert len(variant["narratives"]) == 2
    # @verifies REQ-PLT-001
    for summary in variant["narratives"]:
        models = saved[summary["narrativeId"]]
        assert summary["storyModels"] == models
        assert summary["threadCount"] == 1
        assert summary["recapCount"] == (2 if models else 1)
        result = client.call("narrative", **selected, storyModels=models)["result"][
            "result"
        ]
        assert result == {
            "narrativeId": summary["narrativeId"],
            "analysisId": second,
            "elapsedMs": summary["elapsedMs"],
            "threads": [dict(PASSAGE, title="Ключ")],
            "links": [],
            "plan": [PASSAGE],
            "recap": [PASSAGE] * (2 if models else 1),
        }
    assert not (tmp_path / "contact").exists()
    assert client.call("clearCache", inputRevision=revision)["result"]["bytes"] == 0
    assert not list((tmp_path / "Проект/cache").iterdir())


# @verifies REQ-PLT-002
# @verifies REQ-SCN-004
def test_stop_error_and_edit(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    default = run(client, "generateScenes", **source, analysisId=None)["analysisId"]
    selected = dict(source, sceneModels=EXTERNAL)
    selected["analysisId"] = run(client, "generateScenes", **selected, analysisId=None)[
        "analysisId"
    ]
    old = run(client, "generateNarrative", **selected)["narrativeId"]
    version = run(client, "generateNarrative", **selected)["narrativeId"]
    assert old != version
    (tmp_path / "wait").touch()
    request = client.call("generateNarrative", **selected)["result"]
    assert client.read()["event"] == "progress"
    for method in ("generateNarrative", "saveScenes", "clearCache", "generateDialogue"):
        assert client.call(method, **selected)["error"]["code"] == "busy"
    assert client.call("stop", **request)["result"]["accepted"]
    assert client.read() == dict(
        type="event", event="stopped", stage="narrative", **request
    )
    (tmp_path / "wait").unlink()
    (tmp_path / "offline").touch()
    assert run(client, "generateNarrative", **selected)["event"] == "failed"
    assert (
        client.call("narrative", **selected)["result"]["result"]["narrativeId"]
        == version
    )
    edited = client.call("saveScenes", **selected, scenes=[dict(CARD, title="Правка")])[
        "result"
    ]["analysis"]
    assert client.call("narrative", **selected)["result"]["result"] is None
    assert run(client, "generateNarrative", **selected)["event"] == "failed"
    selected["analysisId"] = edited["analysisId"]
    assert client.call("narrative", **selected)["result"]["result"] is None
    assert (
        client.call("scenes", **source)["result"]["analysis"]["analysisId"] == default
    )
    (entry,) = client.call("sceneSources", inputRevision=source["inputRevision"])[
        "result"
    ]["sources"]
    assert all(not v["narratives"] for v in entry["variants"])
    assert any(v["edited"] and v["sceneModels"] == EXTERNAL for v in entry["variants"])


@pytest.mark.parametrize("change", ["edit", "replace"])
def test_changed_during_generation(
    client: Client, source: dict[str, Any], tmp_path: Path, change: str
) -> None:
    version = run(client, "generateScenes", **source, analysisId=None)["analysisId"]
    (tmp_path / change).touch()
    event = run(client, "generateNarrative", **source, analysisId=version)
    assert event["event"] == "failed"
    expected = "Версия разбора" if change == "edit" else "Хронология недоступна"
    assert expected in event["error"]["message"]
    assert not list((tmp_path / "Проект/cache").glob("*-narrative-*"))


def test_concurrent_narrative(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    selected = dict(source, sceneModels=EXTERNAL)
    selected["analysisId"] = run(client, "generateScenes", **selected, analysisId=None)[
        "analysisId"
    ]
    assert run(client, "generateNarrative", **selected)["event"] == "narrativeReady"
    (tmp_path / "concurrent").touch()
    assert run(client, "generateNarrative", **selected)["event"] == "failed"
    current = client.call("narrative", **selected)["result"]["result"]
    assert current["narrativeId"] == "newer"
    assert not list((tmp_path / "Проект/cache").glob("*.tmp"))


if __name__ == "__main__":
    root = Path(os.environ["XDG_DATA_HOME"])

    def diagnose(*args: object, **kwargs: object) -> list[str]:
        if (root / "offline").exists():
            (root / "contact").touch()
            raise ServerError("Сервер недоступен")
        (root / "diagnosing").touch()
        wait_for(root / "release")
        return [TARGET["model"]]

    def dialogue(
        *args: object, models: dict[str, Target] | None = None
    ) -> dict[str, object]:
        assert models is None or models == {"events": TARGET}
        if (root / "pause_dialogue").exists():
            (root / "generating").touch()
            wait_for(root / "resume")
        return dict(STORY, dialogueId="d2" if models else "d3")

    def scenes(*args: object, models: dict[str, Target] | None = None) -> list[Scene]:
        assert models is None or models == EXTERNAL
        return [CARD] if not models else [{**CARD, "title": "Внешняя"}]

    def narrative(
        cards: list[Scene],
        models: dict[str, Target],
        stop: Event,
        progress: Callable[[int, int], None],
    ) -> dict[str, object]:
        progress(1, 3)
        if (root / "wait").exists():
            assert stop.wait(10)
        if (root / "offline").exists():
            (root / "contact").touch()
            raise ServerError("Сервер недоступен")
        if (root / "replace").exists():
            seed(root, "dialogue", "d2")
        elif (root / "concurrent").exists():
            files = Files(open_project(root / "Проект"))
            files.index()
            (key,) = files.keys("narrative")
            data = files.get(key)
            assert data
            files.put(
                key, json.dumps(dict(json.loads(data), narrativeId="newer")).encode()
            )
        elif (root / "edit").exists():
            project = open_project(root / "Проект")
            analysis = scene_commands.read(
                scene_commands.selection(project, dict(SOURCE), "scenes")
            )
            assert analysis
            choice = scene_commands.selection(
                project, dict(SOURCE, analysisId=analysis["analysisId"]), "saveScenes"
            )
            scene_commands.save(choice, [dict(CARD, title="Новая версия")])
        else:
            assert cards[0]["title"] == "Внешняя"
        return {
            "threads": [dict(PASSAGE, title="Ключ")],
            "links": [],
            "plan": [PASSAGE],
            "recap": [PASSAGE] * (2 if models else 1),
        }

    with (
        patch("backend.inference.local_api.list_models", diagnose),
        patch("backend.inference.local_api.probe", diagnose),
        patch("backend.generation.dialogue.generate_dialogue", dialogue),
        patch("backend.generation.scenes.generate_scenes", scenes),
        patch("backend.generation.narrative.generate_narrative", narrative),
    ):
        runpy.run_module("backend", run_name="__main__")
