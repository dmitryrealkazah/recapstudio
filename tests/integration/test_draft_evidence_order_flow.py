from contextlib import nullcontext
from copy import deepcopy
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation.characters import Annotations
from backend.generation.dialogue import Json
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.generation.fact_roles import Sources
from backend.generation.story_memory import assemble
from tests.integration.test_draft_selection_flow import _series
from tests.integration.test_fact_draft_flow import VERSION, _answer, _request
from tests.integration.test_fact_review_flow import _reply


# @verifies REQ-PLT-006
# @verifies REQ-FACT-008
@pytest.mark.parametrize("late_voice", [False, True])
def test_selected_speech_follows_transcript_across_overlapping_facts(
    late_voice: bool,
) -> None:
    story, speech, sample, _ = _series(4)
    phrases = speech["segments"]
    phrases[1]["segmentId"] = "s9"
    phrases[2]["segmentId"] = "s10"
    # В событии есть только ответ. Предыдущая фраза приходит из обоих фактов.
    del story["events"][1]
    story["events"][1]["segmentIds"] = ["s10"]
    excluded, _, first, last = sample["facts"]
    first.update(segmentIds=["s9", "s10"], startMs=100, kind="suspicion")
    for person in first["participants"].values():
        person["segmentId"] = "s10"
    last.update(segmentIds=["s9", "s3"], startMs=100)
    ticks = [1, 8 if late_voice else 3, 6, 9]
    faces: Annotations = {
        t: [{"id": f"p{i}", "name": f"Лицо {i}"}] for i, t in enumerate(ticks)
    }
    speakers = [
        dict(s, basis="direct", faceId=f"p{i}", frameIds=[f"f{ticks[i]}"])
        for i, s in enumerate(phrases)
    ]
    links = Sources(
        story, speech, {"speakers": speakers}, faces, lambda key: int(key[1:]) * 40
    )
    memory = assemble(VERSION, story, speech, [excluded, first, last], links, faces)
    original = deepcopy((story, speech, memory))
    requests: dict[str, list[Json]] = {"plan": [], "recap": []}

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage in requests:
            requests[stage].append(data)
        return _reply(_answer(stage, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(
            story,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            goal={"includeIds": ["fact3", "fact4"], "excludeIds": ["fact1"]},
        )
    assert (story, speech, memory) == original
    validate_draft(result, VERSION, memory, story, speech, Event())
    for stage, points in requests.items():
        assert [p["throughMs"] for p in points] == [320 if late_voice else 280, 380]
        assert [p["segmentIds"] for p in result[stage]] == [
            ["s9", "s10"] if late_voice else ["s0", "s10", "s9"],
            ["s3", "s9"],
        ]
        for i, data in enumerate(points, 2):
            ids = ["s9", phrases[i]["segmentId"]]
            assert data["speech"] == [phrases[1], phrases[i]]
            assert data["segmentIds"] == data["facts"][0]["segmentIds"] == ids
            assert [v["segmentId"] for v in data["voices"]] == ids
            assert [v["characterId"] for v in data["voices"]] == ["p1", f"p{i}"]


# @verifies REQ-FACT-008
def test_legacy_requests_keep_event_order_without_selection() -> None:
    story, speech, sample, _ = _series(2)
    del story["events"][0]
    fact = sample["facts"][1]
    fact.update(segmentIds=["s0", "s1"], startMs=0)
    memory = {"facts": [fact]}
    seen = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage in ("plan", "recap"):
            seen.append(stage)
            assert data["speech"] == speech["segments"][::-1]
            assert "voices" not in data and "selectedFactIds" not in data
        return _reply(_answer(stage, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert seen == ["plan", "recap"]
    assert "selection" not in result
    validate_draft(result, VERSION, memory, story, speech, Event())
