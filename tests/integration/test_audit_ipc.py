"""JSON Lines, реальный кэш и правки; без весов и локального сервера."""

import json
import os
import runpy
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, BrokenBarrierError, Event
from typing import Any
from unittest.mock import patch

import pytest

from backend.cache.files import Files
from backend.cast import store
from backend.contracts.generation import Dialogue, SpeechSource, Transcript
from backend.generation.audit import Finding, apply
from backend.generation.scenes import Scene
from backend.ipc import (
    audit_commands,
    dialogue_commands,
    local_commands,
    scene_commands,
)
from backend.project import open_project
from tests.integration.test_cast_store_flow import _faces, _save
from tests.integration.test_dialogue_ipc import STORY, dialogue_client
from tests.integration.test_model_ipc import Client
from tests.integration.test_scenes_ipc import CARD, SPEECH, run, seed

ORIGINAL = dict(
    STORY,
    events=STORY["events"][:1],
    lines=[{"eventIds": ["e1"], "text": "Нашла ключ."}],
)
ROWS: list[Finding] = [
    {
        "segmentIds": ["s1"],
        "status": "conflict",
        "fact": "Ключ найден.",
        "eventIds": ["e1"],
        "text": "Она нашла ключ.",
    },
    {
        "segmentIds": ["s2"],
        "status": "missing",
        "fact": "Дверь открыта.",
        "eventIds": [],
        "text": "Она открыла дверь.",
    },
]
EXTERNAL = {
    "audit": {
        "model": "qwen4",
        "baseUrl": "http://localhost:9000/v1",
        "context": 65536,
        "reasoning": "low",
    }
}
ACCEPT = [
    {"index": 0, "action": "reject"},
    {"index": 1, "action": "accept", "text": "Дверь открылась."},
]


def generate(
    story: Dialogue,
    speech: Transcript,
    models: local_commands.Models,
    stop: Event,
    progress: Callable[[int, int], None],
) -> list[Finding]:
    root = Path(os.environ["XDG_DATA_HOME"])
    assert story == ORIGINAL and speech == SPEECH
    assert models == (EXTERNAL if (root / "external").exists() else {})
    progress(1, 2)
    if (root / "wait").exists():
        assert stop.wait(10)
    if (root / "error").exists():
        raise ValueError("Нет сервера")
    if (root / "invalid").exists():
        return [{**ROWS[0], "eventIds": ["wrong"]}, ROWS[1]]
    if (root / "replace").exists():
        seed(root, "dialogue", "d2")
    return ROWS


def scenes(
    story: Dialogue,
    speech: Transcript,
    stop: Event,
    progress: Callable[[int, int], None],
) -> list[Scene]:
    assert story["lines"] == [] and speech == SPEECH
    assert story["events"][1]["text"] == ACCEPT[1]["text"]
    progress(1, 2)
    return [
        {
            **CARD,
            "blocks": [
                {
                    "text": "Дверь открыта.",
                    "eventIds": [e["eventId"] for e in story["events"]],
                }
            ],
        }
    ]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    yield from dialogue_client(film, "tests.integration.test_audit_ipc")


@pytest.fixture
def source(client: Client, tmp_path: Path) -> dict[str, Any]:
    opened = client.call("open", path=str(tmp_path / "Проект"))["result"]
    project = open_project(tmp_path / "Проект")
    selected = dialogue_commands.Selection(project, "t1", "d1", "dialogue")
    Files(project).put(selected.key, json.dumps(ORIGINAL).encode())
    return {
        "inputRevision": opened["inputRevision"],
        "transcriptId": "t1",
        "mode": "dialogue",
        "dialogueId": "d1",
    }


def check(client: Client, source: dict[str, Any]) -> dict[str, Any]:
    request = client.call("generateAudit", **source)["result"]
    assert client.read() == dict(
        type="event", event="progress", stage="audit", current=1, total=2, **request
    )
    end = client.read()
    assert end["stage"] == "audit" and end["runId"] == request["runId"]
    return end


def save(
    client: Client, source: dict[str, Any], version: str, decisions: object = ACCEPT
) -> dict[str, Any]:
    report: dict[str, Any] = client.call(
        "saveAudit", **source, auditId=version, decisions=decisions
    )["result"]["report"]
    assert report["auditId"] != version and report["decisions"] == decisions
    return report


# @verifies REQ-CAST-006
# @verifies REQ-AUDIT-004
@pytest.mark.parametrize("legacy", [False, True])
def test_corrected_character_sources(
    client: Client, source: dict[str, Any], tmp_path: Path, legacy: bool
) -> None:
    project = open_project(tmp_path / "Проект")
    _save(project, _faces())
    version = store.cast_id(project)
    assert version
    expected = [
        dict(s, faceId="", name="", basis=basis, reason="Проверка", frameIds=[])
        for s, basis in zip(SPEECH["segments"], ("narrator", "unknown"), strict=True)
    ]
    store.automate(
        project,
        version,
        os.replace,
        names={},
        dialogues={
            "voiceModel": "tracks",
            "transcriptId": "t1",
            "speakers": [dict(s, status=s["basis"], voice="v1") for s in expected],
        },
    )
    params = dict(source, mode="characters")
    selected = dialogue_commands.Selection(project, "t1", "d1", "characters")
    event = dict(ORIGINAL["events"][0], segmentIds=["s2"])
    story = dict(
        ORIGINAL, mode="characters", castId=store.cast_id(project), events=[event]
    )
    if not legacy:
        story.update(voiceModel="tracks", streamIndex=2)
        event["speakers"] = expected[1:]
    files = Files(project)
    files.put(selected.key, json.dumps(story).encode())
    audit = audit_commands.Selection(selected, {})
    report = audit_commands.Report(
        auditId="a1",
        dialogueId="d1",
        rows=ROWS,
        elapsedMs=1,
        decisions=[],
        correctedId=None,
    )
    files.put(
        audit.key,
        json.dumps({"auditModels": {}, "report": report, "copies": {}}).encode(),
    )
    accepted = [{"index": i, "action": "accept"} for i in range(2)]
    saved = save(client, params, "a1", accepted)
    copy = dict(params, dialogueId=saved["correctedId"])
    corrected = client.call("dialogue", **copy)["result"]["dialogue"]
    conflict, missing = corrected["events"]
    assert conflict["segmentIds"] == ["s1", "s2"] and missing["segmentIds"] == ["s2"]
    if legacy:
        assert "speakers" not in conflict and "speakers" not in missing
    else:
        assert conflict["speakers"] == expected and missing["speakers"] == expected[1:]
        for change in (
            {"voiceModel": "community"},
            {"streamIndex": 3},
            {"castId": "other"},
        ):
            files.put(selected.key, json.dumps({**story, **change}).encode())
            assert client.call("dialogue", **copy)["result"]["dialogue"] is None
        files.put(selected.key, json.dumps(story).encode())
    assert client.call("dialogue", **params)["result"]["dialogue"] == story


# @verifies REQ-AUDIT-001
# @verifies REQ-AUDIT-002
def test_offline_gaps_and_failed_publication(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    empty = {"gaps": [["s2"]], "report": None}
    assert client.call("audit", **source)["result"] == empty
    for field in ("mode", "dialogueId"):
        assert "error" in client.call(
            "generateAudit", **{k: v for k, v in source.items() if k != field}
        )
    (tmp_path / "wait").touch()
    request = client.call("generateAudit", **source)["result"]
    assert client.read()["event"] == "progress"
    assert client.call("saveAudit", **source)["error"]["code"] == "busy"
    assert client.call("stop", **request)["result"]["accepted"]
    assert client.read() == dict(
        type="event", event="stopped", stage="audit", **request
    )
    (tmp_path / "wait").unlink()
    for problem in ("invalid", "error", "replace"):
        assert client.call("audit", **source)["result"] == empty
        flag = tmp_path / problem
        flag.touch()
        assert check(client, source)["event"] == "failed"
        flag.unlink()
    assert "error" in client.call("audit", **source)
    assert not list((tmp_path / "Проект/cache").glob("*-audit-*"))


# @verifies REQ-AUDIT-003
# @verifies REQ-AUDIT-004
def test_versions_without_server(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    revision = {"inputRevision": source["inputRevision"]}
    first = check(client, source)["auditId"]
    other = dict(source, auditModels=EXTERNAL)
    assert client.call("audit", **other)["result"]["report"] is None
    (tmp_path / "external").touch()
    second = check(client, other)["auditId"]
    (tmp_path / "error").touch()
    initial = client.call("audit", **other)["result"]["report"]
    assert initial == {
        "auditId": second,
        "dialogueId": "d1",
        "elapsedMs": initial["elapsedMs"],
        "rows": ROWS,
        "decisions": [],
        "correctedId": None,
    }
    assert initial["elapsedMs"] >= 0 and second != first
    for version, decisions in (
        (first, ACCEPT),
        (second, [{"index": 2, "action": "accept"}]),
        (second, None),
    ):
        assert "error" in client.call(
            "saveAudit", **other, auditId=version, decisions=decisions
        )
    assert client.call("audit", **other)["result"]["report"] == initial
    edited = save(client, other, second)
    assert "error" in client.call("saveAudit", **other, auditId=second, decisions=[])
    copy = dict(source, dialogueId=edited["correctedId"])
    assert "error" in client.call("audit", **copy)
    ready = client.call("generateAudit", **other)["result"]
    assert client.read() == dict(
        type="event",
        event="auditReady",
        stage="audit",
        auditId=edited["auditId"],
        **ready,
    )
    assert client.call("audit", **other)["result"]["report"] == edited
    assert client.call("dialogue", **source)["result"]["dialogue"] == ORIGINAL
    story = client.call("dialogue", **copy)["result"]["dialogue"]
    assert story["lines"] == [] and story["events"][1]["segmentIds"] == ["s2"]
    assert story["events"][1]["text"] == ACCEPT[1]["text"]
    analysis_id = run(client, copy)["analysisId"]
    cards = client.call("scenes", **copy)["result"]["analysis"]["scenes"]
    analysis = client.call("saveScenes", **copy, analysisId=analysis_id, scenes=cards)[
        "result"
    ]["analysis"]
    analysis_id = analysis["analysisId"]
    request = client.call("generateNarrative", **copy, analysisId=analysis_id)["result"]
    event = client.read()
    assert event["runId"] == request["runId"] and event["event"] == "narrativeReady"
    newer = save(client, other, edited["auditId"], [{"index": 0, "action": "accept"}])
    assert newer["correctedId"] not in (None, edited["correctedId"])
    latest = save(client, other, newer["auditId"], [ACCEPT[0]])
    assert latest["correctedId"] is None
    options = client.call("sceneSources", **revision)["result"]["sources"]
    assert len(options) == 3
    assert {"auditModels": EXTERNAL, "auditId": latest["auditId"]} in options[0][
        "audits"
    ]
    assert {"auditModels": {}, "auditId": first} in options[0]["audits"]
    assert "variants" not in options[0] and "variants" not in options[2]
    assert options[1]["originalId"] == "d1" and options[1]["auditModels"] == EXTERNAL
    assert (
        options[1]["eventCount"] == 2 and options[1]["dialogueId"] == copy["dialogueId"]
    )
    variant = options[1]["variants"][0]
    assert (
        variant["analysisId"] == analysis_id
        and variant["narratives"][0]["narrativeId"] == event["narrativeId"]
    )
    revision["inputRevision"] = client.call("open", path=str(tmp_path / "Проект"))[
        "result"
    ]["inputRevision"]
    copy.update(revision)
    other.update(revision)
    assert client.call("dialogue", **copy)["result"]["dialogue"] == story
    assert client.call("scenes", **copy)["result"]["analysis"] == analysis
    result = client.call("narrative", **copy, analysisId=analysis_id)["result"][
        "result"
    ]
    assert result["narrativeId"] == event["narrativeId"]
    assert client.call("audit", **other)["result"]["report"] == latest
    seed(tmp_path, "dialogue", "d2")
    assert "error" in client.call(
        "saveAudit", **other, auditId=latest["auditId"], decisions=[]
    )
    assert client.call("dialogue", **copy)["result"]["dialogue"] is None
    assert client.call("scenes", **copy)["result"]["analysis"] is None
    assert len(client.call("sceneSources", **revision)["result"]["sources"]) == 1
    assert client.call("clearCache", **revision)["result"] == {"bytes": 0, "errors": []}
    assert not list((tmp_path / "Проект/cache").iterdir())


def restore(
    story: Dialogue,
    speech: Transcript,
    rows: list[Finding],
    decisions: object,
    dialogue_id: str,
    *,
    sources: dict[str, SpeechSource] | None = None,
    **options: Any,
) -> Dialogue:
    root = Path(os.environ["XDG_DATA_HOME"])
    if (root / "replace-film").exists():
        (root / "Серия.mkv").write_bytes(b"replacement")
    return apply(
        story, speech, rows, decisions, dialogue_id, sources=sources, **options
    )


# @verifies REQ-AUDIT-004
def test_film_changes_during_copy_restore(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    report = save(client, source, check(client, source)["auditId"])
    copy = dict(source, dialogueId=report["correctedId"])
    (tmp_path / "replace-film").touch()
    response = client.call("dialogue", **copy)
    assert (tmp_path / "Серия.mkv").read_bytes() == b"replacement"
    assert response["error"]["code"] == "projectError"
    assert "result" not in response


# @verifies REQ-AUDIT-004
def test_failed_replace_preserves_report_and_copy(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    report = save(client, source, check(client, source)["auditId"])
    project = open_project(tmp_path / "Проект")
    choice = audit_commands.Selection(
        dialogue_commands.Selection(project, "t1", "d1", "dialogue"), {}
    )
    with (
        patch.object(Path, "replace", side_effect=OSError("Нет места")),
        pytest.raises(OSError),
    ):
        audit_commands.save(
            choice, report["auditId"], [{"index": 0, "action": "accept"}]
        )
    assert client.call("audit", **source)["result"]["report"] == report
    sources = client.call("sceneSources", inputRevision=source["inputRevision"])[
        "result"
    ]["sources"]
    assert [s["dialogueId"] for s in sources] == ["d1", report["correctedId"]]
    assert not list((tmp_path / "Проект/cache").glob("*.tmp"))


# @verifies REQ-AUDIT-004
def test_concurrent_save(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    version = check(client, source)["auditId"]
    project = open_project(tmp_path / "Проект")
    choice = audit_commands.Selection(
        dialogue_commands.Selection(project, "t1", "d1", "dialogue"), {}
    )
    barrier = Barrier(2)
    replace = Path.replace

    def race(pending: Path, final: Path) -> None:
        try:
            barrier.wait(timeout=1)
        except BrokenBarrierError:
            pass
        replace(pending, final)

    def edit(index: int) -> audit_commands.Report | None:
        barrier.wait(timeout=10)
        try:
            return audit_commands.save(
                choice, version, [{"index": index, "action": "accept"}]
            )
        except ValueError as exc:
            assert "Версия проверки" in str(exc)
            return None

    with patch.object(Path, "replace", race), ThreadPoolExecutor(2) as pool:
        results = list(pool.map(edit, [0, 1]))
    assert results.count(None) == 1
    report = client.call("audit", **source)["result"]["report"]
    assert report in results and report["correctedId"]
    assert not list((tmp_path / "Проект/cache").glob("*.tmp"))


# @verifies REQ-AUDIT-004
@pytest.mark.parametrize("target", ["decisions", "scenes"])
def test_regeneration_cannot_hide_edits(
    client: Client, source: dict[str, Any], tmp_path: Path, target: str
) -> None:
    saved = save(client, source, check(client, source)["auditId"])
    project = open_project(tmp_path / "Проект")
    parent = dialogue_commands.Selection(project, "t1", "d1", "dialogue")
    copy = dict(source, dialogueId=saved["correctedId"])
    version = run(client, copy)["analysisId"]
    analysis = scene_commands.Selection(
        dialogue_commands.Selection(project, "t1", copy["dialogueId"], "dialogue"),
        version,
    )
    cards = client.call("scenes", **copy)["result"]["analysis"]["scenes"]

    def regenerate(*args: object) -> dict[str, Any]:
        if target == "decisions":
            audit_commands.save(
                audit_commands.Selection(parent, {}), saved["auditId"], []
            )
        else:
            scene_commands.save(analysis, cards)
        return dict(STORY, dialogueId="new")

    with patch("backend.generation.dialogue.generate_dialogue", regenerate):
        result = dialogue_commands.run(
            parent, "run", Event(), lambda _: None, os.replace
        )
    assert result["event"] == "failed" and "изменил" in result["error"]["message"]
    assert client.call("dialogue", **source)["result"]["dialogue"] == ORIGINAL


def visual(
    project: object,
    story: Dialogue,
    speech: Transcript,
    voices: object,
    models: local_commands.Models,
    stop: Event,
    progress: Callable[[int, int], None],
) -> list[Finding]:
    assert not models and not voices and story["mode"] != "dialogue"
    progress(1, 2)
    if (Path(os.environ["XDG_DATA_HOME"]) / "wait").exists():
        assert stop.wait(10)
        raise InterruptedError
    result: list[Finding] = [
        Finding(
            segmentIds=[],
            eventIds=[],
            fact="Ключ падает.",
            status="missing",
            text="Ключ падает.",
            frames=[
                {"frameId": "f1000", "timeMs": 40000},
                {"frameId": "f1001", "timeMs": 40040},
            ],
            cutsBefore=[],
            reason="Изменилось положение ключа",
            checkedIds=[],
        )
    ]
    for event in story["events"]:
        result.append(
            Finding(
                segmentIds=event["segmentIds"],
                eventIds=[event["eventId"]],
                fact=event["text"],
                status="covered",
                text="",
                frames=[],
                cutsBefore=[],
                reason="Подтверждено",
                checkedIds=[event["eventId"]],
            )
        )
    return result


# @verifies REQ-AUDIT-005
# @verifies REQ-AUDIT-004
@pytest.mark.parametrize("mode", ["multimodal", "characters"])
def test_visual_versions(
    client: Client, source: dict[str, Any], tmp_path: Path, mode: Any
) -> None:
    assert "error" in client.call("audit", **source, auditKind="contradictions")
    if mode == "characters":
        project = open_project(tmp_path / "Проект")
        _save(project, _faces())
        original_story = dict(
            STORY, mode=mode, dialogueId="video", castId=store.cast_id(project)
        )
        key = dialogue_commands.Selection(project, "t1", "video", mode).key
        Files(project).put(key, json.dumps(original_story).encode())
    else:
        seed(tmp_path, mode, "video")
    base = dict(source, mode=mode, dialogueId="video")
    params = dict(base, auditKind="contradictions")
    assert client.call("audit", **params)["result"]["report"] is None
    (tmp_path / "wait").touch()
    request = client.call("generateAudit", **params)["result"]
    assert client.read()["event"] == "progress"
    assert client.call("stop", **request)["result"]["accepted"]
    assert client.read()["event"] == "stopped"
    (tmp_path / "wait").unlink()
    assert client.call("audit", **params)["result"]["report"] is None
    end = check(client, params)
    assert end["event"] == "auditReady"
    assert client.call("audit", **base)["result"]["report"] is None
    assert (
        client.call("audit", **params, auditModels={"events": EXTERNAL["audit"]})[
            "result"
        ]["report"]
        is None
    )
    saved = save(client, params, end["auditId"], [{"index": 0, "action": "accept"}])
    assert client.call("audit", **params)["result"]["report"] == saved
    assert "error" in client.call(
        "saveAudit", **params, auditId=end["auditId"], decisions=[]
    )
    sources = client.call("sceneSources", inputRevision=source["inputRevision"])[
        "result"
    ]["sources"]
    original = next(s for s in sources if s["dialogueId"] == "video")
    copy = next(s for s in sources if s["dialogueId"] == saved["correctedId"])
    assert copy["auditKind"] == original["audits"][0]["auditKind"] == "contradictions"
    corrected = dict(base, dialogueId=saved["correctedId"])
    result = client.call("dialogue", **corrected)["result"]["dialogue"]
    assert result["events"][-1]["frames"] == saved["rows"][0]["frames"]
    assert not result["events"][-1]["segmentIds"]
    assert (
        client.call("dialogue", **base)["result"]["dialogue"]["events"]
        == STORY["events"]
    )
    project = open_project(tmp_path / "Проект")
    files = Files(project)
    files.index()
    key = audit_commands.Selection(
        dialogue_commands.Selection(project, "t1", "video", mode), {}, True
    ).key
    record = json.loads(files.get(key) or b"")
    other = save(client, source, check(client, source)["auditId"])
    record["report"]["rows"][0]["frames"][0]["frameId"] = "f999"
    files.put(key, json.dumps(record).encode())
    assert "error" in client.call("audit", **params)
    assert "error" in client.call(
        "saveAudit", **params, auditId=saved["auditId"], decisions=[]
    )
    assert "error" in client.call("dialogue", **corrected)
    remaining = client.call("sceneSources", inputRevision=source["inputRevision"])[
        "result"
    ]["sources"]
    by_id = {item["dialogueId"]: item for item in remaining}
    assert saved["correctedId"] not in by_id and not by_id["video"].get("audits")
    assert (
        other["correctedId"] in by_id
        and by_id["d1"]["audits"][0]["auditId"] == other["auditId"]
    )


if __name__ == "__main__":
    with (
        patch("backend.generation.audit.apply", restore),
        patch("backend.generation.audit_model.generate_audit", generate),
        patch("backend.generation.contradictions.generate", visual),
        patch("backend.generation.scenes.generate_scenes", scenes),
        patch(
            "backend.generation.narrative.generate_narrative",
            return_value={"threads": [], "links": [], "plan": [], "recap": []},
        ),
    ):
        runpy.run_module("backend", run_name="__main__")
