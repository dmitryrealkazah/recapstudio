"""JSON Lines и настоящий кэш. Подмена только генерации T54, не проверки сцен."""

import json
import multiprocessing
import os
import runpy
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from threading import BrokenBarrierError, Event
from typing import Any
from unittest.mock import patch

import pytest

from backend.cache.files import Files
from backend.cast import store
from backend.contracts.generation import Dialogue, DialogueMode, Transcript
from backend.generation.scenes import Scene
from backend.ipc import dialogue_commands, scene_commands
from backend.project import open_project
from tests.integration.test_dialogue_ipc import STORY, dialogue_client
from tests.integration.test_model_ipc import Client
from tests.integration.test_transcription_ipc import EXAMPLE

SPEECH = EXAMPLE[5]["result"]["transcript"]
CARD: Scene = {
    "title": "Дверь",
    "summary": "Героиня открывает дверь.",
    "importance": "medium",
    "blocks": [{"text": "Нашла ключ и открыла дверь.", "eventIds": ["e1", "e2"]}],
}


def seed(root: Path, mode: DialogueMode, dialogue_id: str) -> None:
    project = open_project(root / "Проект")
    story = dict(STORY, mode=mode, dialogueId=dialogue_id)
    if mode == "characters":
        store.save(project, store.film_key(project), [], Event(), os.replace)
        story["castId"] = store.cast_id(project)
    choice = dialogue_commands.Selection(project, "t1", dialogue_id, mode)
    Files(project).put(choice.key, json.dumps(story).encode())


def generate(
    story: Dialogue,
    speech: Transcript,
    stop: Event,
    progress: Callable[[int, int], None],
) -> list[Scene]:
    root = Path(os.environ["XDG_DATA_HOME"])
    assert story["events"] == STORY["events"] and speech == SPEECH
    progress(1, 2)
    if (root / "wait").exists():
        assert stop.wait(10)
    if (root / "failure").exists():
        raise ValueError("Ошибка модели")
    if (root / "film").exists():
        (root / "Серия.mkv").write_bytes(b"replacement")
    if (root / "story").exists():
        seed(root, "dialogue", "d2")
    if (root / "cast").exists():
        project = open_project(root / "Проект")
        face = {
            "faceId": "f1:1",
            "groupId": "P001",
            "frame": 1,
            "timeMs": 40,
            "box": [0, 0, 20, 20],
            "quality": 1,
            "jpeg": "",
        }
        store.save(project, store.film_key(project), [face], Event(), os.replace)
    if (root / "version").exists():
        files = Files(open_project(root / "Проект"))
        files.index()
        (key,) = files.keys("scenes")
        raw = files.get(key)
        assert raw
        files.put(key, json.dumps(dict(json.loads(raw), analysisId="newer")).encode())
    return [CARD]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    yield from dialogue_client(film, "tests.integration.test_scenes_ipc")


@pytest.fixture
def source(client: Client, tmp_path: Path) -> dict[str, str]:
    project = client.call("open", path=str(tmp_path / "Проект"))["result"]
    seed(tmp_path, "dialogue", "d1")
    return {
        "inputRevision": project["inputRevision"],
        "transcriptId": "t1",
        "dialogueId": "d1",
        "mode": "dialogue",
    }


def run(
    client: Client, source: dict[str, str], version: str | None = None
) -> dict[str, Any]:
    request = client.call("generateScenes", **source, analysisId=version)["result"]
    while True:
        event = client.read()
        assert event["runId"] == request["runId"] and event["stage"] == "scenes"
        if event["event"] != "progress":
            return event
        assert (event["current"], event["total"]) == (1, 2)


# @verifies REQ-SCN-001
# @verifies REQ-CACHE-009
def test_sources_and_clear(
    client: Client, source: dict[str, str], tmp_path: Path
) -> None:
    revision = {"inputRevision": source["inputRevision"]}
    seed(tmp_path, "multimodal", "d2")
    seed(tmp_path, "characters", "d3")
    options = client.call("sceneSources", **revision)["result"]["sources"]
    assert sorted(options, key=lambda x: x["dialogueId"]) == [
        {k: v for k, v in SPEECH.items() if k != "segments"}
        | {"mode": mode, "dialogueId": f"d{i}", "eventCount": 2}
        for i, mode in enumerate(("dialogue", "multimodal", "characters"), 1)
    ]
    assert client.call("scenes", **source)["result"] == {"analysis": None}
    size = client.call("cache", **revision)["result"]["bytes"]
    assert run(client, source)["event"] == "scenesReady"
    assert client.call("cache", **revision)["result"]["bytes"] > size
    assert client.call("clearCache", **revision)["result"] == {"bytes": 0, "errors": []}
    assert client.call("sceneSources", **revision)["result"] == {"sources": []}
    assert not list((tmp_path / "Проект/cache").iterdir())
    assert (tmp_path / "Серия.mkv").read_bytes() == b"film"


# @verifies REQ-SCN-004
# @verifies REQ-GEN-015
def test_edits_cancel_and_retry(
    client: Client, source: dict[str, str], tmp_path: Path
) -> None:
    seed(tmp_path, "multimodal", "d2")
    other = dict(source, mode="multimodal", dialogueId="d2")
    untouched = run(client, other)["analysisId"]
    first = run(client, source)["analysisId"]
    initial = client.call("scenes", **source)["result"]["analysis"]
    assert initial == {
        "analysisId": first,
        "dialogueId": "d1",
        "edited": False,
        "scenes": [CARD],
        "elapsedMs": initial["elapsedMs"],
    }
    assert initial["elapsedMs"] >= 0
    cards = [dict(CARD, title="Ключ")]
    edited = client.call("saveScenes", **source, analysisId=first, scenes=cards)[
        "result"
    ]["analysis"]
    version = edited["analysisId"]
    assert first != version
    assert edited == dict(initial, analysisId=version, scenes=cards, edited=True)
    for stale in (first, None):
        assert "error" in client.call(
            "saveScenes", **source, analysisId=stale, scenes=[CARD]
        )
        assert run(client, source, stale)["event"] == "failed"
    bad = [dict(CARD, blocks=[{"text": "текст", "eventIds": ["e2", "e1"]}])]
    assert "error" in client.call(
        "saveScenes", **source, analysisId=version, scenes=bad
    )
    (tmp_path / "failure").touch()
    assert run(client, source, version)["event"] == "failed"
    (tmp_path / "failure").unlink()
    (tmp_path / "wait").touch()
    request = client.call("generateScenes", **source, analysisId=version)["result"]
    assert client.read()["event"] == "progress"
    for method in (
        "generateDialogue",
        "clearCache",
        "saveScenes",
        "recognizeCast",
        "build",
    ):
        assert client.call(method, **source)["error"]["code"] == "busy"
    assert client.call("stop", **request)["result"]["accepted"]
    assert client.read() == dict(
        type="event", event="stopped", stage="scenes", **request
    )
    (tmp_path / "wait").unlink()
    project = client.call("open", path=str(tmp_path / "Проект"))["result"]
    source["inputRevision"] = other["inputRevision"] = project["inputRevision"]
    assert client.call("scenes", **source)["result"]["analysis"] == edited
    assert run(client, source, version)["analysisId"] != version
    assert (
        client.call("scenes", **other)["result"]["analysis"]["analysisId"] == untouched
    )
    assert client.call("dialogue", **source)["result"]["dialogue"] == dict(
        STORY, mode="dialogue"
    )


# @verifies REQ-SCN-004
@pytest.mark.parametrize("change", ["film", "story", "cast", "version"])
def test_change_during_run(
    client: Client, source: dict[str, str], tmp_path: Path, change: str
) -> None:
    if change == "cast":
        seed(tmp_path, "characters", "d3")
        source.update(mode="characters", dialogueId="d3")
    version = run(client, source)["analysisId"]
    cache = tmp_path / "Проект/cache"
    (path,) = cache.glob("*-scenes-*.bin")
    before = path.read_bytes()
    (tmp_path / change).touch()
    assert run(client, source, version)["event"] == "failed"
    assert not list(cache.glob("*.tmp"))
    current = client.call("scenes", **source)["result"]["analysis"]
    if change == "version":
        assert current["analysisId"] == "newer"
    else:
        assert current is None and path.read_bytes() == before
        options = client.call("sceneSources", inputRevision=source["inputRevision"])[
            "result"
        ]["sources"]
        assert source["dialogueId"] not in [s["dialogueId"] for s in options]


def _edit(directory: Path, version: str, title: str, barrier: Any) -> str | None:
    project = open_project(directory)
    choice = scene_commands.Selection(
        dialogue_commands.Selection(project, "t1", "d1", "dialogue"), version
    )
    replace = Path.replace

    def race(pending: Path, final: Path) -> None:
        # Без блокировки оба процесса успеют проверить старую версию до replace.
        try:
            barrier.wait(timeout=1)
        except BrokenBarrierError:
            pass
        replace(pending, final)

    with patch.object(Path, "replace", race):
        barrier.wait(timeout=15)
        try:
            return scene_commands.save(choice, [dict(CARD, title=title)])["analysisId"]
        except ValueError as exc:
            if "Версия разбора изменилась" not in str(exc):
                raise
            return None


# @verifies REQ-SCN-004
def test_concurrent_edits(
    client: Client, source: dict[str, str], tmp_path: Path
) -> None:
    version = run(client, source)["analysisId"]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ProcessPoolExecutor(2, mp_context=ctx) as pool:
        barrier = manager.Barrier(2)
        jobs = {
            title: pool.submit(_edit, tmp_path / "Проект", version, title, barrier)
            for title in ("Ключ", "Замок")
        }
        results = {title: job.result(timeout=30) for title, job in jobs.items()}
    assert list(results.values()).count(None) == 1
    analysis = client.call("scenes", **source)["result"]["analysis"]
    assert results[analysis["scenes"][0]["title"]] == analysis["analysisId"]
    assert not list((tmp_path / "Проект/cache").glob("*.tmp"))


# @verifies REQ-SCN-004
# @verifies REQ-GEN-015
def test_foreign_file_takes_slot(
    client: Client, source: dict[str, str], tmp_path: Path
) -> None:
    (tmp_path / "occupy").touch()
    assert run(client, source)["event"] == "failed"
    cache = tmp_path / "Проект/cache"
    (foreign,) = cache.glob("*-scenes-*.bin")
    assert foreign.read_bytes() == b"foreign"
    assert not list(cache.glob("*.tmp"))
    assert client.call("scenes", **source)["result"]["analysis"] is None
    (tmp_path / "occupy").unlink()
    assert run(client, source)["event"] == "scenesReady"
    assert foreign.read_bytes() == b"foreign"


if __name__ == "__main__":
    slot = Files._slot

    def occupy(files: Files, key: str) -> Path:
        path = slot(files, key)
        if (
            key.startswith("scenes-")
            and (Path(os.environ["XDG_DATA_HOME"]) / "occupy").exists()
        ):
            path.write_bytes(b"foreign")
        return path

    with (
        patch("backend.generation.scenes.generate_scenes", generate),
        patch.object(Files, "_slot", occupy),
    ):
        runpy.run_module("backend", run_name="__main__")
