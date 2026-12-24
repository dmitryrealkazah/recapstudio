import json
from threading import Event
from unittest.mock import Mock

import pytest

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.continuity import _phase, _Review, _rows, _speech_scenes
from backend.generation.dialogue import Json, _Budget
from backend.generation.narrative import Thread
from backend.generation.scenes import Scene
from backend.inference.local_api import StructuredOutputError
from backend.inference.server import Cancelled, ContextOverflow, ServerError

_UNKNOWN: Json = {
    "status": "uncertain",
    "text": "Данных нет.",
    "sceneIds": [],
    "segmentIds": [],
}


def _reply(*items: Json) -> Json:
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": json.dumps({"items": items})},
            }
        ]
    }


# @verifies REQ-PLT-004
def test_direct_links_follow_blocks_once_per_scene() -> None:
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {"eventId": "e1", "text": "Звонок.", "segmentIds": ["s7"]},
            {"eventId": "e2", "text": "Ответ.", "segmentIds": ["s7", "s8"]},
            {"eventId": "e3", "text": "Разговор продолжается.", "segmentIds": ["s8"]},
        ],
    )
    scenes = [
        Scene(
            title="Звонок",
            summary="Сняли трубку.",
            importance="high",
            blocks=[{"eventIds": ["e1", "e2"], "text": "Звонок и ответ."}],
        ),
        Scene(
            title="Разговор",
            summary="Продолжение разговора.",
            importance="medium",
            blocks=[{"eventIds": ["e3"], "text": "Разговор продолжается."}],
        ),
    ]
    assert _speech_scenes(scenes, story) == {"s7": [1], "s8": [1, 2]}


# @verifies REQ-PLT-004
@pytest.mark.parametrize(
    "bad",
    [
        {"status": "open"},
        {"status": "gap"},
        {"status": "present", "segmentIds": [1]},
        {"status": "done"},
        {"text": " \n"},
        {"sceneIds": [1, 1]},
        {"sceneIds": [3]},
        {"sceneIds": [True]},
        {"segmentIds": [2]},
        {"segmentIds": [3, 1]},
        {"segmentIds": [3, 3]},
        {"segmentIds": [1.0]},
        {"extra": False},
    ],
)
def test_invalid_outcome(bad: Json) -> None:
    with pytest.raises(ValueError):
        _phase(_UNKNOWN | bad, range(1, 3), {1: "a", 3: "b"}, True)


# @verifies REQ-PLT-004
def test_open_only_at_end_with_source() -> None:
    raw = _UNKNOWN | {
        "status": "open",
        "text": "Кто забрал письмо, не раскрыто.",
        "segmentIds": [1],
    }
    with pytest.raises(ValueError):
        _phase(raw, range(1, 2), {1: "z"}, False)
    assert _phase(raw, range(1, 2), {1: "z"}, True)["segmentIds"] == ["z"]
    assert _phase(_UNKNOWN, range(1, 2), {}, True) == _UNKNOWN


@pytest.mark.parametrize("numbers", [[1], [1, 1], [2, 1], [True, 2], [1, 2, 3]])
def test_require_exact_threads(numbers: list[int]) -> None:
    reply = _reply(*({"thread": i} for i in numbers))
    with pytest.raises(ValueError):
        _rows(reply, range(1, 3), {"thread"})


def _review(server: Mock) -> _Review:
    speech = Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        streamIndex=0,
        title="Речь",
        segments=[
            {"segmentId": name, "text": "Фраза", "startMs": i, "endMs": i + 1}
            for i, name in enumerate(("z", "a"))
        ],
    )
    return _Review(
        server,
        _Budget(),
        Event(),
        [Thread(title="Линия", text="План", sceneIds=[1])] * 2,
        speech,
        {},
    )


# @verifies REQ-PLT-004
def test_split_retry_rejects_other_threads_evidence() -> None:
    def arc(n: int, phrase: int) -> Json:
        return {
            "thread": n,
            "setup": _UNKNOWN,
            "development": _UNKNOWN,
            "outcome": _UNKNOWN | {"segmentIds": [phrase]},
        }

    server = Mock()
    server.chat.side_effect = [
        StructuredOutputError(),
        _reply(arc(1, 2), arc(2, 1)),
        _reply(arc(1, 1)),
        _reply(arc(2, 2)),
    ]
    scene = Scene(title="Встреча", summary="Разговор", importance="high", blocks=[])
    result = _review(server).arcs(range(1, 3), [scene], [], {1: [1], 2: [2]})
    assert [a["outcome"]["segmentIds"] for a in result] == [["z"], ["a"]]
    assert server.chat.call_count == 4


def test_search_does_not_accept_index_from_other_chunk() -> None:
    server = Mock()
    server.chat.return_value = _reply({"thread": 1, "segmentIds": [1]})
    with pytest.raises(ServerError, match="evidence"):
        _review(server).search(range(1, 2), range(2, 3), {1: []})
    assert server.chat.call_count == 2


def test_never_truncate_source_phrase() -> None:
    server = Mock()
    review = _review(server)
    review.speech["segments"][0]["text"] = "а" * 10000
    with pytest.raises(ContextOverflow):
        review.search(range(1, 2), range(1, 2), {1: []})
    server.chat.assert_not_called()


# @verifies REQ-PLT-005
def test_stop_prevents_retry_and_splitting() -> None:
    server = Mock()
    review = _review(server)

    def interrupt(body: Json) -> None:
        review.stop.set()
        raise StructuredOutputError()

    server.chat.side_effect = interrupt
    with pytest.raises(Cancelled):
        review.search(range(1, 3), range(1, 3), {1: [], 2: []})
    server.chat.assert_called_once()


# @verifies REQ-PLT-004
def test_single_arc_reselects_excess_evidence_without_losing_epilogue() -> None:
    server = Mock()
    review = _review(server)
    review.speech["segments"] = [
        {
            "segmentId": f"s{i}",
            "text": "я" * 60 if i < 100 else "Письмо вернулось.",
            "startMs": i,
            "endMs": i + 1,
        }
        for i in range(1, 101)
    ]
    seen: list[int] = []
    selected: list[int] = []
    attempts = 0

    def chat(body: Json) -> Json:
        nonlocal attempts
        assert (
            sum(len(m["content"].encode()) for m in body["messages"]) + 512
            <= 12288 - 2048
        )
        data = json.loads(body["messages"][1]["content"])
        ids = [row[0] for row in data["speech"]]
        if "scenes" not in data:
            seen.extend(ids)
            selected.append(ids[0])
            return _reply({"thread": 1, "segmentIds": [ids[0]]})
        assert len(selected) > 1
        assert ids == [*selected, 100]
        assert data["speech"][-1] == [100, "Письмо вернулось.", []]
        attempts += 1
        # На первом ответе ссылка на отброшенную при отборе фразу.
        outcome = _UNKNOWN | {
            "text": "Письмо вернулось.",
            "status": "gap",
            "segmentIds": [2 if attempts == 1 else 100],
        }
        return _reply(
            {
                "thread": 1,
                "setup": _UNKNOWN,
                "development": _UNKNOWN,
                "outcome": outcome,
            }
        )

    server.chat.side_effect = chat
    scene = Scene(
        title="Почта", summary="Отправка письма.", importance="high", blocks=[]
    )
    ids = list(range(1, 101))
    result = review.arcs(range(1, 2), [scene], [], {1: ids})
    assert seen == ids
    assert attempts == 2
    assert result[0]["outcome"]["segmentIds"] == ["s100"]


# @verifies REQ-PLT-004
@pytest.mark.parametrize(("length", "calls"), [(1900, 2), (2300, 1)])
def test_keep_last_when_selection_cannot_shrink_pair(length: int, calls: int) -> None:
    server = Mock()
    review = _review(server)
    for segment in review.speech["segments"]:
        segment["text"] = "я" * length
    review.speech["segments"][-1]["text"] += " Письмо вернулось."

    def chat(body: Json) -> Json:
        data = json.loads(body["messages"][1]["content"])
        if "scenes" not in data:
            # В первом случае пара помещается только в запрос отбора.
            # Во втором даже отбор делит пару на одиночные порции.
            assert [i for i, _ in data["speech"]] == [1, 2]
            return _reply({"thread": 1, "segmentIds": [1]})
        assert data["speech"] == [[2, review.speech["segments"][-1]["text"], []]]
        assert data["evidence"] == [[1, [2]]]
        outcome = _UNKNOWN | {
            "status": "gap",
            "text": "Письмо вернулось.",
            "segmentIds": [2],
        }
        return _reply(
            {
                "thread": 1,
                "setup": _UNKNOWN,
                "development": _UNKNOWN,
                "outcome": outcome,
            }
        )

    server.chat.side_effect = chat
    scene = Scene(
        title="Почта", summary="Отправка письма.", importance="high", blocks=[]
    )
    result = review.arcs(range(1, 2), [scene], [], {1: [1, 2]})
    assert server.chat.call_count == calls
    assert result[0]["outcome"]["segmentIds"] == ["a"]
