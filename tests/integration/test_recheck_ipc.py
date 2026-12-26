"""JSON Lines, настоящий проект и кэш, вместо генераторов — ответы без сервера."""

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
from backend.generation.transcription import _key
from backend.ipc import dialogue_commands
from backend.project import ProjectFile, open_project
from tests.integration import test_audit_ipc as audit
from tests.integration import test_continuity_ipc as continuity
from tests.integration import test_scenes_ipc as scenes
from tests.integration.test_dialogue_ipc import dialogue_client
from tests.integration.test_model_ipc import Client
from tests.integration.test_speech_model_ipc import BUNDLES
from tests.integration.test_variants_ipc import PASSAGE, SOURCE, TARGET, run

ASK = {"eventId": "e1", "question": "Что она нашла?", "visual": False}
ANSWER = {
    "status": "uncertain",
    "answer": "Возможно, ключ.",
    "speaker": "",
    "addressee": "",
    "subject": "",
    "actor": "Героиня",
    "knowledge": "",
    "level": "",
    "correction": "",
    "alternatives": [],
    "segmentIds": ["s1"],
    "eventIds": ["e1"],
    "sceneIds": [],
    "frameIds": [],
    "frames": [],
    "startMs": 0,
    "endMs": 1000,
}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    yield from dialogue_client(film, "tests.integration.test_recheck_ipc")


@pytest.fixture
def source(client: Client, tmp_path: Path) -> dict[str, Any]:
    revision = client.call("open", path=str(tmp_path / "Проект"))["result"][
        "inputRevision"
    ]
    scenes.seed(tmp_path, "dialogue", "d1")
    return dict(SOURCE, inputRevision=revision)


def full(client: Client, source: dict[str, Any]) -> dict[str, Any]:
    params = dict(source, analysisId=scenes.run(client, source)["analysisId"])
    params["narrativeId"] = run(client, "generateNarrative", **params)["narrativeId"]
    params["continuityModels"] = {"states": TARGET}
    params["continuityId"] = run(client, "generateContinuity", **params)["continuityId"]
    return params


def start(client: Client, source: dict[str, Any], **options: Any) -> dict[str, Any]:
    request: dict[str, Any] = client.call(
        "generateRecheck", **source, **(ASK | options)
    )["result"]
    assert client.read() == dict(
        type="event", event="progress", stage="recheck", current=1, total=2, **request
    )
    return request


def save(client: Client, source: dict[str, Any], **options: Any) -> str:
    request = start(client, source, **options)
    event = client.read()
    identity: str = event["recheckId"]
    assert event == dict(
        type="event",
        event="recheckReady",
        stage="recheck",
        recheckId=identity,
        **request,
    )
    return identity


def snapshot(root: Path) -> dict[Path, bytes]:
    return {
        p: p.read_bytes()
        for p in (root / "Проект").rglob("*")
        if p.is_file() and "-recheck-" not in p.name
    }


# @verifies REQ-REV-004
# @verifies REQ-LLM-003
def test_variants_offline(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    selected = full(client, source)
    before = snapshot(tmp_path)
    saved = {}
    for options in (
        {},
        {"visual": True},
        {"question": "Кто?"},
        {"eventId": "e2"},
        {"target": TARGET},
        {"target": dict(TARGET, reasoning="high")},
        {},
    ):
        saved[save(client, selected, **options)] = dict(ASK, target=None) | options
    assert len(saved) == 7
    assert snapshot(tmp_path) == before
    (tmp_path / "offline").touch()
    selected["inputRevision"] = client.call("open", path=str(tmp_path / "Проект"))[
        "result"
    ]["inputRevision"]
    items = client.call("rechecks", **selected)["result"]["items"]
    assert {item["recheckId"] for item in items} == saved.keys()
    for item in items:
        identity = item["recheckId"]
        assert item["elapsedMs"] >= 0
        assert item == dict(
            saved[identity], recheckId=identity, elapsedMs=item["elapsedMs"]
        )
        result = client.call("recheck", **selected, recheckId=identity)["result"]
        assert result == {"result": ANSWER | item}
    (tmp_path / "offline").unlink()
    for field in (
        "analysisId",
        "narrativeId",
        "continuityId",
        "dialogueId",
        "continuityModels",
        "storyModels",
        "sceneModels",
    ):
        value: object = {
            "continuityModels": {},
            "storyModels": {"plan": TARGET},
            "sceneModels": {"blocks": TARGET},
        }.get(field, "stale")
        other = selected | {field: value}
        assert client.call("rechecks", **other)["result"] == {"items": []}
        assert client.call("recheck", **other, recheckId=identity)["result"] == {
            "result": None
        }
        assert run(client, "generateRecheck", **other, **ASK)["event"] == "failed"
    assert (
        client.call("clearCache", inputRevision=selected["inputRevision"])["result"][
            "bytes"
        ]
        == 0
    )
    assert not list((tmp_path / "Проект/cache").iterdir())
    assert client.call("recheck", **selected, recheckId=identity)["result"] == {
        "result": None
    }


# @verifies REQ-REV-004
def test_optional_versions(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    initial = save(client, source)
    selected = full(client, source)
    analysis = dict(source, analysisId=selected["analysisId"])
    narrative = dict(analysis, narrativeId=selected["narrativeId"])
    for fields in (source, analysis, narrative, selected):
        identity = initial if fields is source else save(client, fields)
        assert json.loads((tmp_path / "versions").read_text()) == [
            fields.get(name) for name in ("analysisId", "narrativeId", "continuityId")
        ]
        (item,) = client.call("rechecks", **fields)["result"]["items"]
        assert item["recheckId"] == identity


# @verifies REQ-REV-004
def test_copy_without_analysis(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    project = open_project(tmp_path / "Проект")
    key = dialogue_commands.Selection(project, "t1", "d1", "dialogue").key
    Files(project).put(key, json.dumps(audit.ORIGINAL).encode())
    version = audit.check(client, source)["auditId"]
    corrected = dict(
        source, dialogueId=audit.save(client, source, version)["correctedId"]
    )
    before = snapshot(tmp_path)
    first = save(client, source)
    second = save(client, corrected)
    for fields, identity, other in (
        (source, first, second),
        (corrected, second, first),
    ):
        (item,) = client.call("rechecks", **fields)["result"]["items"]
        assert item["recheckId"] == identity
        assert client.call("recheck", **fields, recheckId=other)["result"] == {
            "result": None
        }
    assert snapshot(tmp_path) == before


# @verifies REQ-REV-004
def test_cancel_and_failure(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    identity = save(client, source)
    previous = client.call("recheck", **source, recheckId=identity)["result"]
    (tmp_path / "wait").touch()
    request = start(client, source)
    assert client.call("generateRecheck", **source, **ASK)["error"]["code"] == "busy"
    assert client.call("stop", **request)["result"]["accepted"]
    assert client.read() == dict(
        type="event", event="stopped", stage="recheck", **request
    )
    (tmp_path / "offline").touch()
    assert (
        run(client, "generateRecheck", **source, **ASK)["error"]["code"]
        == "recheckFailed"
    )
    assert client.call("recheck", **source, recheckId=identity)["result"] == previous
    assert len(list((tmp_path / "Проект/cache").glob("*-recheck-*"))) == 1


# @verifies REQ-REV-004
@pytest.mark.parametrize(
    "change", ["film", "cast", "dialogue", "scenes", "narrative", "continuity"]
)
def test_stale_at_commit(
    client: Client, source: dict[str, Any], tmp_path: Path, change: str
) -> None:
    if change == "cast":
        scenes.seed(tmp_path, "characters", "d1")
        source["mode"] = "characters"
    else:
        source = full(client, source)
    identity = save(client, source)
    (tmp_path / "change").write_text(change)
    request = start(client, source)
    event = client.read()
    assert event["event"] == "failed" and event["runId"] == request["runId"]
    assert (tmp_path / "changed").exists()
    assert client.call("recheck", **source, recheckId=identity)["result"] == {
        "result": None
    }
    assert len(list((tmp_path / "Проект/cache").glob("*-recheck-*"))) == 1


def test_invalid(client: Client, source: dict[str, Any]) -> None:
    invalid: dict[str, Any]
    for invalid in (
        {"question": "  "},
        {"visual": 1},
        {"eventId": ""},
        {"target": {}},
        {"dialogueId": None},
        {"analysisId": None},
        {"sceneModels": {}},
        {"narrativeId": "x"},
        {"continuityId": "x"},
        {"other": 1},
    ):
        assert (
            client.call("generateRecheck", **(source | ASK | invalid))["error"]["code"]
            == "invalidParams"
        )
    assert client.call("recheck", **source)["error"]["code"] == "invalidParams"
    assert (
        client.call("rechecks", **source, recheckId="x")["error"]["code"]
        == "invalidParams"
    )
    assert (
        run(client, "generateRecheck", **source, **dict(ASK, eventId="missing"))[
            "event"
        ]
        == "failed"
    )


if __name__ == "__main__":
    root = Path(os.environ["XDG_DATA_HOME"])

    def generate(
        project: ProjectFile,
        story: dict[str, Any],
        speech: object,
        event_id: str,
        question: str,
        visual: bool,
        target: object,
        analysis: Any,
        narrative: Any,
        report: Any,
        stop: Event,
        progress: Callable[[int, int], None],
    ) -> dict[str, object]:
        if (root / "offline").exists():
            raise ValueError("Нет сервера")
        assert speech == scenes.SPEECH
        if story["dialogueId"] != "d1":
            assert story["events"][1]["text"] == audit.ACCEPT[1]["text"]
        if analysis is not None:
            assert analysis["scenes"] == [scenes.CARD]
        if narrative is not None:
            assert narrative["threads"] == [continuity.THREAD]
        if report is not None:
            assert report["histories"] == continuity.REPORT["histories"]
        (root / "versions").write_text(
            json.dumps(
                [
                    analysis and analysis["analysisId"],
                    narrative and narrative["narrativeId"],
                    report and report["continuityId"],
                ]
            )
        )
        progress(1, 2)
        if (root / "wait").exists():
            assert stop.wait(10)
        return ANSWER

    put = Files.put

    def inject(files: Files, key: str, data: bytes, **kwargs: Any) -> None:
        if key.startswith("recheck-") and (root / "change").exists():
            publish = kwargs["publish"]

            def commit(pending: Path, final: Path) -> None:
                change = (root / "change").read_text()
                if change == "film":
                    film = root / "Серия.mkv"
                    film.write_bytes(b"replacement")
                    put(
                        files,
                        _key(film, 2, BUNDLES[0].model),
                        json.dumps(scenes.SPEECH).encode(),
                    )
                elif change == "cast":
                    (path,) = files.root.glob("*-cast-*.bin")
                    path.unlink()
                else:
                    (parent,) = files.keys(change)
                    raw = files.get(parent)
                    assert raw
                    record = json.loads(raw)
                    record["analysisId" if change == "scenes" else change + "Id"] = (
                        "newer"
                    )
                    put(files, parent, json.dumps(record).encode())
                (root / "changed").touch()
                publish(pending, final)

            kwargs["publish"] = commit
        put(files, key, data, **kwargs)

    with (
        patch.object(Files, "put", inject),
        patch("backend.generation.audit_model.generate_audit", audit.generate),
        patch("backend.generation.scenes.generate_scenes", scenes.generate),
        patch(
            "backend.generation.narrative.generate_narrative",
            return_value={
                "threads": [continuity.THREAD],
                "links": [],
                "plan": [PASSAGE],
                "recap": [PASSAGE],
            },
        ),
        patch(
            "backend.generation.continuity.generate_continuity",
            return_value=continuity.REPORT,
        ),
        patch("backend.generation.recheck.generate_recheck", generate),
    ):
        runpy.run_module("backend", run_name="__main__")
