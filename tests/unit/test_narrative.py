from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation.narrative import _expand_retry, _validate, generate_narrative
from backend.generation.scenes import Scene
from backend.inference.local_api import StructuredOutputError
from backend.inference.server import Cancelled, ContextOverflow, Server, ServerError

_SCENE = Scene(
    title="Встреча", summary="Сестры встретились.", importance="high", blocks=[]
)


# @verifies REQ-PLT-001
def test_link_across_threads() -> None:
    data = {
        "threads": [
            {
                "title": "Поиск",
                "text": "Ира нашла ключ и передала брату.",
                "sceneIds": [1, 2],
            },
            {
                "title": "Бегство",
                "text": "Брат получил ключ и открыл дверь.",
                "sceneIds": [2, 3],
            },
        ],
        "links": [
            {
                "fromScene": 1,
                "toScene": 3,
                "text": "Найденным Ирой ключом брат открыл дверь.",
            }
        ],
    }
    _validate("threads", data, 3, {})
    assert data["links"] == [
        {
            "fromScene": 1,
            "toScene": 3,
            "text": "Найденным Ирой ключом брат открыл дверь.",
        }
    ]


# @verifies REQ-PLT-001
@pytest.mark.parametrize("a,b", [(0, 2), (1, 1), (True, 2), (1, 2.0), (2, 1), (1, 4)])
def test_link_requires_ordered_existing_scenes(a: object, b: object) -> None:
    data = {
        "threads": [{"title": "Поиск", "text": "Искали ключ.", "sceneIds": [1, 2]}],
        "links": [{"fromScene": a, "toScene": b, "text": "Ключ открыл дверь."}],
    }
    with pytest.raises(ValueError):
        _validate("threads", data, 3, {})


# @verifies REQ-PLT-002
@pytest.mark.parametrize(
    "ids", [[], [True, 2], [1, 2.0], [1, 1], [1, 3], [0, 1], [2, 1], [1], [1, 2, 3]]
)
def test_plan_rejects_non_partition(ids: list[object]) -> None:
    with pytest.raises(ValueError):
        _validate("plan", {"plan": [{"text": "Поворот", "sceneIds": ids}]}, 2, {})


# @verifies REQ-PLT-002
@pytest.mark.parametrize(
    "ends",
    [
        [],
        [0, 3],
        [-1, 3],
        [True, 3],
        [1.0, 3],
        [2, 2, 3],
        [2, 1, 3],
        [1, 2],
        [4],
        [10**30, 3],
    ],
)
def test_retry_rejects_invalid_end_before_expansion(ends: list[object]) -> None:
    data = {"plan": [{"end": end, "text": "Встреча"} for end in ends]}
    with pytest.raises(ValueError):
        _expand_retry("plan", data, 3, {})


# @verifies REQ-PLT-002
@pytest.mark.parametrize(
    "points", [[], [1], [1, 1], [2, 1], [True, 2], [1, 2.0], [1, 3], [1, 2, 3]]
)
def test_retry_requires_each_plan_point_in_order(points: list[object]) -> None:
    prior = {"plan": [{"sceneIds": [1, 2]}, {"sceneIds": [3]}]}
    data = {"recap": [{"point": point, "text": "Встреча"} for point in points]}
    with pytest.raises(ValueError):
        _expand_retry("recap", data, 3, prior)


# @verifies REQ-PLT-002
@pytest.mark.parametrize(
    "row",
    [
        {"sceneIds": [1, 2], "text": "Встреча"},
        {"sceneIds": [1], "text": " "},
        {"sceneIds": [1], "text": "Test"},
        {"sceneIds": [1], "text": "Встреча", "eventIds": ["e1"]},
    ],
)
def test_recap_cannot_replace_sources(row: object) -> None:
    plan = {"plan": [{"sceneIds": [1]}, {"sceneIds": [2, 3]}]}
    with pytest.raises(ValueError):
        _validate(
            "recap", {"recap": [row, {"sceneIds": [2, 3], "text": "Уход"}]}, 3, plan
        )


# @verifies REQ-PLT-001
def test_no_partial_series_on_overflow() -> None:
    with patch.object(Server, "chat") as chat, pytest.raises(ContextOverflow):
        generate_narrative([_SCENE] * 800, {}, Event(), Mock())
    chat.assert_not_called()


# @verifies REQ-LLM-002
@pytest.mark.parametrize(
    "error,attempts", [(StructuredOutputError(), 2), (ServerError(), 1)]
)
def test_no_fallback(error: Exception, attempts: int) -> None:
    with (
        patch.object(Server, "chat", side_effect=error) as chat,
        pytest.raises(type(error)),
    ):
        generate_narrative([_SCENE], {}, Event(), Mock())
    assert chat.call_count == attempts


# @verifies REQ-PLT-002
def test_stop_before_retry() -> None:
    stop = Event()
    with (
        patch.object(Server, "chat", side_effect=lambda _: stop.set()) as chat,
        pytest.raises(Cancelled),
    ):
        generate_narrative([_SCENE], {}, stop, Mock())
    chat.assert_called_once()
