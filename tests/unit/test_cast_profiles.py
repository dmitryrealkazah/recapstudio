from threading import Event
from typing import Any
from unittest.mock import Mock

import pytest

from backend.cast import name_model, names
from backend.contracts.generation import Segment


# @verifies REQ-CAST-007
def test_second_person_only_once_for_known_name() -> None:
    lines = [
        "Я Оля.",
        "Оля, ты здесь?",
        "Это вы, Оля?",
        "Оля, привет!",
        "Вера, ты где?",
        "Оля, она у тебя?",
    ]
    segments = [
        Segment(segmentId=str(i), text=t, startMs=i, endMs=i + 1)
        for i, t in enumerate(lines)
    ]
    candidates: dict[int, list[dict[str, Any]]] = {
        0: [{"name": "Оля", "kind": "self", "segmentId": "0"}]
    }
    for _ in range(2):
        name_model.addresses(segments, candidates, Event())
    assert set(candidates) == {0, 1, 2}
    for i in (1, 2):
        assert candidates[i] == [
            {"name": "Оля", "kind": "address", "segmentId": str(i)}
        ]


# @verifies REQ-FACT-010
# @verifies REQ-CAST-009
@pytest.mark.parametrize("profile", ["P1", "P2", ""])
def test_offscreen_hint_is_not_a_speaker(profile: str) -> None:
    segment = Segment(segmentId="s", text="Оля, ты здесь?", startMs=0, endMs=500)
    row = {
        "name": "Оля",
        "kind": "address",
        "speaker": "",
        "addressee": "P1",
        "frameId": "f0",
    }
    claim = names._evidence(
        row,
        [segment],
        0,
        {"f0": (0, {"P1": "abc"})},
        {},
        {0: profile} if profile else {},
    )
    assert claim
    item, strong = claim
    assert not strong and not item["speaker"]
    assert item["conflict"] == (profile == "P1")
    assert ("профиль" in item["reason"]) == bool(profile)
    if profile:
        assert profile in item["reason"]


# @verifies REQ-CAST-007
# @verifies REQ-FACT-010
def test_conflicting_profile_blocks_otherwise_strong_pair() -> None:
    segments = [
        Segment(segmentId=str(i), text=text, startMs=t, endMs=t + 500)
        for i, (t, text) in enumerate(
            [(0, "Я Оля."), (9000, "Оля, ты здесь?"), (9500, "Да."), (18000, "Я Оля.")]
        )
    ]
    frames = {f"f{i}": (i, {p: "abc"}) for i, p in enumerate(["P1", "P2", "P1", "P1"])}
    direct = {0: "P1", 1: "P2", 2: "P1"}
    claims = []
    for i in [0, 1, 3]:
        row = {
            "name": "Оля",
            "kind": "address" if i == 1 else "self",
            "speaker": "P2" if i == 1 else "P1",
            "addressee": "P1" if i == 1 else "",
            "frameId": "f2" if i == 1 else f"f{i}",
        }
        claim = names._evidence(row, segments, i, frames, direct, {3: "P2"})
        assert claim and claim[1] == (i != 3)
        claims.append(claim)
    verdict = Mock(return_value=True)
    group = names._resolve({"P1", "P2"}, claims, segments, verdict)["P1"]
    assert not group["name"] and all(r["conflict"] for r in group["evidence"])
    assert not group["evidence"][-1]["speaker"]
    verdict.assert_not_called()
