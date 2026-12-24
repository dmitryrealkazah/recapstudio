"""Настоящие JSON Lines, кэш и правки; генерация на синтетических данных."""

import json
import os
import runpy
import sys
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

import pytest

from backend.cache.files import Files, clear_cache, publish_new
from backend.contracts.generation import AudioSource, Dialogue, Transcript
from backend.generation.scenes import Scene
from backend.generation.transcription import _key, read_transcript_by_id, transcribe
from backend.ipc import continuity_commands, dialogue_commands
from backend.project import open_project
from tests.integration import test_audit_ipc as audit
from tests.integration import test_scenes_ipc as scenes
from tests.integration.test_dialogue_ipc import dialogue_client
from tests.integration.test_model_ipc import Client
from tests.integration.test_speech_model_ipc import BUNDLES
from tests.integration.test_transcription_ipc import wait_for
from tests.integration.test_variants_ipc import PASSAGE, SOURCE, TARGET, run

THREAD = dict(PASSAGE, title="Ключ")
PHASE = dict(PASSAGE, status="present", segmentIds=["s1"])
REPORT = {
    "histories": [
        {
            "name": "Героиня",
            "changes": [{"scene": 1, "kind": "motive", "text": "Хочет войти."}],
            "warnings": [],
        }
    ],
    "arcs": [
        {
            "thread": 1,
            "setup": PHASE,
            "development": PHASE,
            "outcome": dict(PHASE, status="open", text="Что за дверью, неизвестно."),
        }
    ],
}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    yield from dialogue_client(film, "tests.integration.test_continuity_ipc")


@pytest.fixture
def selected(
    client: Client, tmp_path: Path, request: pytest.FixtureRequest
) -> dict[str, Any]:
    revision = client.call("open", path=str(tmp_path / "Проект"))["result"][
        "inputRevision"
    ]
    source: dict[str, Any] = dict(SOURCE, inputRevision=revision)
    if getattr(request, "param", None) == "copy":
        project = open_project(tmp_path / "Проект")
        key = dialogue_commands.Selection(project, "t1", "d1", "dialogue").key
        Files(project).put(key, json.dumps(audit.ORIGINAL).encode())
        version = audit.check(client, source)["auditId"]
        source["dialogueId"] = audit.save(client, source, version)["correctedId"]
        (tmp_path / "copy").touch()
    else:
        scenes.seed(tmp_path, "dialogue", "d1")
    source["analysisId"] = scenes.run(client, source)["analysisId"]
    source["narrativeId"] = run(client, "generateNarrative", **source)["narrativeId"]
    return source


def start(client: Client, selected: dict[str, Any]) -> dict[str, Any]:
    request: dict[str, Any] = client.call("generateContinuity", **selected)["result"]
    assert client.read() == dict(
        type="event",
        event="progress",
        stage="continuity",
        current=1,
        total=2,
        **request,
    )
    return request


def summary(client: Client, selected: dict[str, Any]) -> dict[str, Any]:
    sources = client.call("sceneSources", inputRevision=selected["inputRevision"])[
        "result"
    ]["sources"]
    entry = next(s for s in sources if s["dialogueId"] == selected["dialogueId"])
    (variant,) = entry["variants"]
    (narrative,) = variant["narratives"]
    assert narrative["narrativeId"] == selected["narrativeId"]
    return dict(narrative)


# @verifies REQ-PLT-005
# @verifies REQ-LLM-003
@pytest.mark.parametrize("selected", ["original", "copy"], indirect=True)
def test_offline(client: Client, selected: dict[str, Any], tmp_path: Path) -> None:
    assert "checks" not in summary(client, selected)
    narrative = selected.copy()
    del narrative["narrativeId"]
    assert client.call("continuity", **narrative)["error"]["code"] == "invalidParams"
    before = client.call("narrative", **narrative)["result"]
    saved = {}
    for models in ({}, {"arcs": TARGET}, {"states": TARGET}):
        params = dict(selected, continuityModels=models)
        assert client.call("continuity", **params)["result"] == {"result": None}
        request = start(client, params)
        event = client.read()
        identity = event["continuityId"]
        assert event == dict(
            type="event",
            stage="continuity",
            event="continuityReady",
            continuityId=identity,
            **request,
        )
        saved[identity] = models
    assert len(saved) == 3
    assert client.call("narrative", **narrative)["result"] == before
    (tmp_path / "offline").touch()
    selected["inputRevision"] = client.call("open", path=str(tmp_path / "Проект"))[
        "result"
    ]["inputRevision"]
    checks = summary(client, selected)["checks"]
    assert {item["continuityId"] for item in checks} == saved.keys()
    for item in checks:
        identity = item["continuityId"]
        assert item["continuityModels"] == saved[identity] and item["elapsedMs"] >= 0
        params = dict(selected, continuityModels=saved[identity])
        assert client.call("continuity", **params)["result"]["result"] == dict(
            REPORT,
            analysisId=selected["analysisId"],
            narrativeId=selected["narrativeId"],
            continuityId=identity,
            elapsedMs=item["elapsedMs"],
        )
        assert run(client, "generateContinuity", **params)["continuityId"] == identity
    assert (
        client.call("clearCache", inputRevision=selected["inputRevision"])["result"][
            "bytes"
        ]
        == 0
    )
    assert not list((tmp_path / "Проект/cache").iterdir())


# @verifies REQ-PLT-005
@pytest.mark.parametrize(
    "change", ["film", "scenes", "narrative", "dialogue", "transcript"]
)
def test_stale(
    client: Client, selected: dict[str, Any], tmp_path: Path, change: str
) -> None:
    start(client, selected)
    saved = client.read()["continuityId"]
    (tmp_path / "pause").touch()
    request = start(client, dict(selected, continuityModels={"states": TARGET}))
    try:
        if change == "film":
            film = tmp_path / "Серия.mkv"
            film.write_bytes(b"replacement")
            # Даже при совпадении всех ID и самой расшифровки это другой MKV.
            Files(open_project(tmp_path / "Проект")).put(
                _key(film, 2, BUNDLES[0].model), json.dumps(scenes.SPEECH).encode()
            )
        else:
            files = Files(open_project(tmp_path / "Проект"))
            files.index()
            (key,) = files.keys(change)
            data = files.get(key)
            assert data
            record = json.loads(data)
            record["analysisId" if change == "scenes" else change + "Id"] = "newer"
            files.put(key, json.dumps(record).encode())
    finally:
        (tmp_path / "resume").touch()
    event = client.read()
    assert event["event"] == "failed" and event["runId"] == request["runId"]
    assert client.call("continuity", **selected)["result"] == {"result": None}
    sources = client.call("sceneSources", inputRevision=selected["inputRevision"])[
        "result"
    ]
    assert saved not in json.dumps(sources)
    assert len(list((tmp_path / "Проект/cache").glob("*-continuity-*"))) == 1


def test_missing_threads(
    client: Client, selected: dict[str, Any], tmp_path: Path
) -> None:
    files = Files(open_project(tmp_path / "Проект"))
    files.index()
    (key,) = files.keys("narrative")
    data = files.get(key)
    assert data
    files.put(key, json.dumps(dict(json.loads(data), threads=[])).encode())
    assert run(client, "generateContinuity", **selected)["event"] == "failed"
    assert "checks" not in summary(client, selected)


# @verifies REQ-PLT-005
def test_stop_and_error(
    client: Client, selected: dict[str, Any], tmp_path: Path
) -> None:
    (tmp_path / "wait").touch()
    request = start(client, selected)
    assert client.call("generateContinuity", **selected)["error"]["code"] == "busy"
    assert client.call("stop", **request)["result"]["accepted"]
    assert client.read() == dict(
        type="event", event="stopped", stage="continuity", **request
    )
    (tmp_path / "wait").unlink()
    (tmp_path / "offline").touch()
    event = run(client, "generateContinuity", **selected)
    assert event["event"] == "failed" and event["error"]["code"] == "continuityFailed"
    assert not list((tmp_path / "Проект/cache").glob("*-continuity-*"))


# @verifies REQ-PLT-005
def test_first_wins(client: Client, selected: dict[str, Any], tmp_path: Path) -> None:
    (tmp_path / "pause").touch()
    start(client, selected)
    try:
        fields = selected.copy()
        del fields["inputRevision"]
        choice = continuity_commands.selection(
            open_project(tmp_path / "Проект"), fields
        )
        with patch(
            "backend.generation.continuity.generate_continuity", return_value=REPORT
        ):
            winner = continuity_commands.run(
                choice, "other", Event(), lambda _: None, publish_new
            )
        assert winner["event"] == "continuityReady"
    finally:
        (tmp_path / "resume").touch()
    assert client.read()["event"] == "failed"
    assert (
        client.call("continuity", **selected)["result"]["result"]["continuityId"]
        == winner["continuityId"]
    )
    assert len(list((tmp_path / "Проект/cache").glob("*-continuity-*"))) == 1


def nonblocking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Та же блокировка ОС, но вместо ожидания сразу узнаём, что она занята."""
    if sys.platform == "win32":
        import msvcrt

        monkeypatch.setattr(msvcrt, "LK_LOCK", msvcrt.LK_NBLCK)
    else:
        import fcntl

        monkeypatch.setattr(fcntl, "LOCK_EX", fcntl.LOCK_EX | fcntl.LOCK_NB)


# @verifies REQ-PLT-005
@pytest.mark.parametrize("operation", ["clear", "transcribe"])
def test_locked_until_publication(
    client: Client,
    selected: dict[str, Any],
    tmp_path: Path,
    operation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = open_project(tmp_path / "Проект")
    nonblocking(monkeypatch)

    def change() -> None:
        if operation == "clear":
            assert not clear_cache(project).errors
            return
        audio = AudioSource(tmp_path / "speech.wav", 0, 1000)
        with (
            patch("backend.models.verified_speech_paths", return_value=(tmp_path,)),
            patch("backend.generation.source.prepare", return_value=nullcontext(audio)),
            patch("backend.generation.recognizer.recognize", return_value=()),
        ):
            transcribe(project, 2, BUNDLES[0].model, Event(), lambda *_: None)

    (tmp_path / "gate").touch()
    start(client, selected)
    try:
        wait_for(tmp_path / "publishing")
        with pytest.raises(OSError) as exc:
            change()
        assert isinstance(exc.value, (BlockingIOError, PermissionError))
        assert read_transcript_by_id(project, "t1") == scenes.SPEECH
    finally:
        (tmp_path / "release").touch()
        terminal = client.read()
    assert terminal["event"] == "continuityReady"
    assert client.call("continuity", **selected)["result"]["result"]
    change()
    assert read_transcript_by_id(project, "t1") is None
    assert client.call("continuity", **selected)["result"] == {"result": None}
    if operation == "clear":
        assert not list((tmp_path / "Проект/cache").iterdir())


if __name__ == "__main__":
    root = Path(os.environ["XDG_DATA_HOME"])

    def generate(
        cards: list[Scene],
        story: Dialogue,
        speech: Transcript,
        threads: object,
        models: object,
        stop: Event,
        progress: Callable[[int, int], None],
    ) -> dict[str, object]:
        if (root / "offline").exists():
            raise ValueError("Нет сервера")
        assert speech == scenes.SPEECH and threads == [THREAD]
        assert models in ({}, {"states": TARGET}, {"arcs": TARGET})
        if (root / "copy").exists():
            assert story["events"][1]["text"] == audit.ACCEPT[1]["text"]
            assert cards[0]["blocks"][0]["text"] == "Дверь открыта."
        else:
            assert cards == [scenes.CARD] and story["dialogueId"] == "d1"
        progress(1, 2)
        if (root / "wait").exists():
            assert stop.wait(10)
        if (root / "pause").exists():
            wait_for(root / "resume")
        return REPORT

    def cards(*args: Any) -> list[Scene]:
        return (
            audit.scenes(*args) if (root / "copy").exists() else scenes.generate(*args)
        )

    def publish(pending: Path, final: Path) -> None:
        if (root / "gate").exists() and "-continuity-" in final.name:
            (root / "publishing").touch()
            wait_for(root / "release")
        publish_new(pending, final)

    with (
        patch("backend.ipc.publish_new", publish),
        patch("backend.generation.audit_model.generate_audit", audit.generate),
        patch("backend.generation.scenes.generate_scenes", cards),
        patch(
            "backend.generation.narrative.generate_narrative",
            return_value={
                "threads": [THREAD],
                "links": [],
                "plan": [PASSAGE],
                "recap": [PASSAGE],
            },
        ),
        patch("backend.generation.continuity.generate_continuity", generate),
    ):
        runpy.run_module("backend", run_name="__main__")
