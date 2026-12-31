"""Отдельный процесс IPC и файловый кэш; вместо моделей — проверяемые ответы."""

import os
import runpy
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

import pytest

from tests.integration import test_scenes_ipc as scenes
from tests.integration.test_dialogue_ipc import dialogue_client
from tests.integration.test_model_ipc import Client
from tests.integration.test_recheck_ipc import ANSWER, ASK, save
from tests.integration.test_variants_ipc import PASSAGE, SOURCE, TARGET, run

VOICES = {"speakers": [{"segmentId": "s1", "voice": "A"}]}
MEMORY = {"facts": [{"id": "f1", "text": "Нашла ключ."}]}
REPORT = {"rows": [{"factIds": ["f1"]}]}
STORY = {"threads": [], "links": [], "plan": [PASSAGE], "recap": [PASSAGE]}
DRAFT = dict(STORY, scenes=[scenes.CARD])
REGION = {"x": 0.1, "y": 0, "width": 0.5, "height": 1}
DETAIL = {"crops": [], "ocrStatus": "unavailable", "ocrText": "Нет OCR"}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    yield from dialogue_client(film, "tests.integration.test_insight_ipc")


@pytest.fixture
def source(client: Client, tmp_path: Path) -> dict[str, Any]:
    revision = client.call("open", path=str(tmp_path / "Проект"))["result"][
        "inputRevision"
    ]
    scenes.seed(tmp_path, "dialogue", "d1")
    return dict(SOURCE, inputRevision=revision)


def generate(
    client: Client, source: dict[str, Any], kind: str, **options: object
) -> str:
    request = client.call("generateInsight", kind=kind, **source, **options)["result"]
    if kind == "facts":
        assert client.read() == dict(
            type="event",
            event="progress",
            stage="insight",
            current=1,
            total=2,
            **request,
        )
    event = client.read()
    identity: str = event["insightId"]
    assert event == dict(
        type="event",
        event="insightReady",
        stage="insight",
        insightId=identity,
        **request,
    )
    return identity


# @verifies REQ-FACT-008
# @verifies REQ-REV-004
def test_offline_variants(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    voices = generate(client, source, "speakers")
    facts = generate(client, source, "facts", target=TARGET, speakersId=voices)
    selected = dict(source, analysisId=scenes.run(client, source)["analysisId"])
    selected["narrativeId"] = run(client, "generateNarrative", **selected)[
        "narrativeId"
    ]
    cache = tmp_path / "Проект/cache"
    original = {p: p.read_bytes() for p in cache.iterdir()}
    draft = generate(
        client, selected, "draft", memoryId=facts, modelsForDraft={"plan": TARGET}
    )
    review = generate(client, selected, "review", memoryId=facts, target=TARGET)
    answer = save(
        client,
        selected,
        visual=True,
        memoryId=facts,
        speakersId=voices,
        independent=True,
        detail=True,
        region=REGION,
    )
    assert all(p.read_bytes() == data for p, data in original.items())
    (tmp_path / "offline").touch()
    revision = client.call("open", path=str(tmp_path / "Проект"))["result"][
        "inputRevision"
    ]
    source["inputRevision"] = selected["inputRevision"] = revision
    expected: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        voices: ({"kind": "speakers", "target": None}, VOICES),
        facts: ({"kind": "facts", "target": TARGET, "speakersId": voices}, MEMORY),
        draft: (
            {
                "kind": "draft",
                "memoryId": facts,
                "target": None,
                "modelsForDraft": {"plan": TARGET},
            },
            DRAFT,
        ),
        review: ({"kind": "review", "memoryId": facts, "target": TARGET}, REPORT),
    }
    items = client.call("insights", **selected)["result"]["items"]
    assert {i["insightId"] for i in items} == expected.keys()
    for item in items:
        identity = item["insightId"]
        summary, payload = expected[identity]
        assert item["elapsedMs"] >= 0
        assert item == dict(summary, insightId=identity, elapsedMs=item["elapsedMs"])
        assert client.call("insight", **selected, insightId=identity)["result"] == {
            "result": item | payload
        }
    assert {
        i["insightId"] for i in client.call("insights", **source)["result"]["items"]
    } == {voices, facts, draft}
    assert client.call("insight", **source, insightId=review)["result"] == {
        "result": None
    }
    (summary_answer,) = client.call("rechecks", **selected)["result"]["items"]
    assert summary_answer == dict(
        ASK,
        visual=True,
        recheckId=answer,
        memoryId=facts,
        speakersId=voices,
        independent=True,
        withDetail=True,
        region=REGION,
        target=None,
        elapsedMs=summary_answer["elapsedMs"],
    )
    assert client.call("recheck", **selected, recheckId=answer)["result"] == {
        "result": dict(ANSWER | summary_answer, detail=DETAIL)
    }
    assert client.call("clearCache", inputRevision=revision)["result"]["bytes"] == 0
    assert not list(cache.iterdir())


# @verifies REQ-REV-004
def test_auto_region(client: Client, source: dict[str, Any]) -> None:
    for options in ({}, {"region": None}):
        identity = save(client, source, visual=True, detail=True, **options)
        result = client.call("recheck", **source, recheckId=identity)["result"][
            "result"
        ]
        assert result["withDetail"] is True and result["detail"] == DETAIL
        assert "region" not in result


# @verifies REQ-FACT-008
# @verifies REQ-REV-004
def test_reject_substitutions(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    voices = generate(client, source, "speakers")
    facts = generate(client, source, "facts")
    invalid: dict[str, Any]
    for invalid in (
        {"kind": "draft"},
        {"kind": "speakers", "target": TARGET},
        {"kind": "review", "memoryId": facts},
        {"kind": "facts", "memory": MEMORY},
        {"kind": "draft", "memoryId": facts, "modelsForDraft": {"audit": TARGET}},
        {"kind": "facts", "memoryId": facts},
        {"kind": "facts", "speakersId": None},
        {"kind": "unknown"},
        {"kind": "facts", "speakers": VOICES},
    ):
        assert (
            client.call("generateInsight", **source, **invalid)["error"]["code"]
            == "invalidParams"
        )
    for invalid in (
        {"detail": True},
        {"visual": True, "region": REGION},
        {"visual": True, "region": None},
        {"visual": True, "detail": False, "region": None},
        {"independent": 1},
        {"memory": MEMORY},
        {"speakers": VOICES},
        {"withDetail": True},
    ):
        assert (
            client.call("generateRecheck", **source, **(ASK | invalid))["error"]["code"]
            == "invalidParams"
        )
    assert (
        run(client, "generateInsight", **source, kind="draft", memoryId=voices)["event"]
        == "failed"
    )
    assert (
        run(client, "generateRecheck", **source, **ASK, speakersId=facts)["event"]
        == "failed"
    )
    scenes.seed(tmp_path, "multimodal", "d2")
    other = dict(source, mode="multimodal", dialogueId="d2")
    assert client.call("insight", **other, insightId=facts)["result"] == {
        "result": None
    }
    assert (
        run(client, "generateInsight", **other, kind="draft", memoryId=facts)["event"]
        == "failed"
    )
    assert (
        run(client, "generateRecheck", **other, **ASK, memoryId=facts)["event"]
        == "failed"
    )
    assert not (tmp_path / "called").exists()


# @verifies REQ-FACT-008
def test_missing_memory_before_publication(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    memory = generate(client, source, "facts")
    (tmp_path / "remove").touch()
    event = run(
        client,
        "generateInsight",
        **source,
        kind="draft",
        memoryId=memory,
        modelsForDraft={"plan": TARGET},
    )
    assert event["error"]["code"] == "insightFailed"
    assert not list((tmp_path / "Проект/cache").glob("*-insight-*"))


# @verifies REQ-FACT-008
def test_cancel_error_and_changed_source(
    client: Client, source: dict[str, Any], tmp_path: Path
) -> None:
    first = generate(client, source, "facts")
    second = generate(client, source, "facts")
    assert first != second
    for mode in ("wait", "offline", "film"):
        flag = tmp_path / mode
        flag.touch()
        request = client.call("generateInsight", **source, kind="facts")["result"]
        if mode == "wait":
            assert client.read()["event"] == "progress"
            assert client.call("stop", **request)["result"]["accepted"]
            assert client.read() == dict(
                type="event", event="stopped", stage="insight", **request
            )
        else:
            if mode == "film":
                assert client.read()["event"] == "progress"
            assert client.read()["error"]["code"] == "insightFailed"
        flag.unlink()
        items = client.call("insights", **source)["result"]["items"]
        assert {i["insightId"] for i in items} == (
            set() if mode == "film" else {first, second}
        )
        assert len(list((tmp_path / "Проект/cache").glob("*-insight-*"))) == 2


if __name__ == "__main__":
    root = Path(os.environ["XDG_DATA_HOME"])

    def facts(
        story: Any,
        speech: Any,
        target: Any,
        stop: Event,
        progress: Callable[[int, int], None],
        speakers: Any = None,
        memory_id: str | None = None,
    ) -> object:
        if (root / "offline").exists():
            raise ValueError("Нет сервера")
        assert (target, speakers) in ((TARGET, VOICES), (None, None))
        progress(1, 2)
        if (root / "wait").exists():
            assert stop.wait(10)
        if (root / "film").exists():
            (root / "Серия.mkv").write_bytes(b"replacement")
        return MEMORY

    def review(*args: Any) -> object:
        assert args[2]["scenes"] == [scenes.CARD] and args[3]["recap"] == [PASSAGE]
        assert args[4:6] == (MEMORY, TARGET)
        return REPORT

    def draft(*args: Any) -> object:
        (root / "called").touch()
        assert args[2:4] == (MEMORY, {"plan": TARGET})
        if (root / "remove").exists():
            (memory,) = (root / "Проект/cache").glob("*-insight-*")
            memory.unlink()
        return DRAFT

    def recheck(*args: Any, **kwargs: Any) -> object:
        (root / "called").touch()
        assert kwargs == {"detail": True} or kwargs == {
            "memory": MEMORY,
            "speakers": VOICES,
            "independent": True,
            "detail": True,
            "region": REGION,
        }
        args[-1](1, 2)
        return dict(ANSWER, detail=DETAIL)

    with (
        patch("backend.generation.scenes.generate_scenes", scenes.generate),
        patch("backend.generation.narrative.generate_narrative", return_value=STORY),
        patch("backend.generation.speakers.generate_speakers", return_value=VOICES),
        patch("backend.generation.facts.generate_facts", facts),
        patch("backend.generation.fact_review.generate_review", review),
        patch("backend.generation.fact_draft.generate_draft", draft),
        patch("backend.generation.recheck.generate_recheck", recheck),
    ):
        runpy.run_module("backend", run_name="__main__")
