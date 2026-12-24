import json
from copy import deepcopy
from threading import Event
from unittest.mock import MagicMock, Mock, patch

import pytest

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.continuity import Phase, generate_continuity
from backend.generation.dialogue import Json
from backend.generation.narrative import Thread
from backend.generation.scenes import Scene
from backend.inference.local_api import Target
from backend.inference.server import Cancelled

_TARGET = Target(
    baseUrl="http://localhost:9000/v1", context=65536, reasoning="off", model="external"
)
_PLAN = "Лена собиралась отправить письмо."
_END = "Спустя год письмо вернулось к Лене."
_HISTORY = {
    "name": "Лена",
    "changes": [{"scene": 1, "kind": "plan", "text": _PLAN}],
    "warnings": [],
}


def _sources() -> tuple[list[Scene], Dialogue, Transcript, list[Thread]]:
    speech = Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        streamIndex=0,
        title="Речь",
        segments=[],
    )
    for i in range(578):
        text = {0: "Отправлю письмо.", 577: _END}.get(i, "Идём дальше по дороге.")
        speech["segments"].append(
            {
                "segmentId": f"id-{578 - i}",
                "text": text,
                "startMs": i * 100,
                "endMs": i * 100 + 100,
            }
        )
    story = Dialogue(
        transcriptId="t",
        dialogueId="d",
        events=[{"eventId": "e1", "text": _PLAN, "segmentIds": ["id-578"]}],
        lines=[],
    )
    scenes = [
        Scene(
            title="На почте",
            summary=_PLAN,
            importance="high",
            blocks=[{"eventIds": ["e1"], "text": _PLAN}],
        )
    ]
    return scenes, story, speech, [Thread(title="Письмо", text=_PLAN, sceneIds=[1])]


def _reply(data: Json) -> Json:
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]
    }


# @verifies REQ-PLT-004
# @verifies REQ-LLM-002
@pytest.mark.parametrize("external_arcs", [False, True])
def test_unlinked_epilogue_across_servers(external_arcs: bool) -> None:
    sources = _sources()
    scenes, story, speech, _ = sources
    story["mode"] = "multimodal"
    # Даже совпадение ID и времени кадра с эпилогом не связывает фразу со сценой.
    last = speech["segments"][-1]
    story["events"].append(
        {
            "eventId": "e2",
            "text": "На столе лежит конверт.",
            "segmentIds": [],
            "frames": [{"frameId": last["segmentId"], "timeMs": last["startMs"]}],
        }
    )
    scenes[0]["blocks"].append({"eventIds": ["e2"], "text": "На столе лежит конверт."})
    original = deepcopy(sources)
    seen: list[int] = []
    progress = Mock()
    states, arcs = MagicMock(), MagicMock()
    states.__enter__.return_value.chat.return_value = _reply({"histories": [_HISTORY]})

    def chat(body: Json) -> Json:
        states.__exit__.assert_called_once()
        size = sum(len(m["content"].encode()) for m in body["messages"])
        if external_arcs:
            size += len(json.dumps(body["response_format"]).encode())
        assert size + 512 <= (65536 - 8192 if external_arcs else 12288 - 2048)
        data = json.loads(body["messages"][1]["content"])
        if body["response_format"]["json_schema"]["name"] == "epilogue":
            assert data["unlinked"] == list(range(559, 579))
            return _reply({"items": []})
        if body["response_format"]["json_schema"]["name"] == "evidence":
            seen.extend(i for i, _ in data["speech"])
            ids = [
                i for i, text in data["speech"] if text in ("Отправлю письмо.", _END)
            ]
            return _reply({"items": [{"thread": 1, "segmentIds": ids}]})
        assert data["histories"] == [["Лена", [[1, "plan", _PLAN]], []]]
        assert data["scenes"] == [[1, "На почте", _PLAN]]
        assert data["speech"] == [[1, "Отправлю письмо.", [1]], [578, _END, []]]
        assert data["evidence"] == [[1, [1, 578]]]
        return _reply(
            {
                "items": [
                    {
                        "thread": 1,
                        "setup": {
                            "status": "present",
                            "text": _PLAN,
                            "sceneIds": [1],
                            "segmentIds": [1],
                        },
                        "development": {
                            "status": "uncertain",
                            "text": "Об отправке данных нет.",
                            "sceneIds": [],
                            "segmentIds": [],
                        },
                        "outcome": {
                            "status": "gap",
                            "text": _END,
                            "sceneIds": [],
                            "segmentIds": [578],
                        },
                    }
                ]
            }
        )

    arcs.__enter__.return_value.chat.side_effect = chat
    models = {"arcs" if external_arcs else "states": _TARGET}
    with patch(
        "backend.generation.dialogue.connect", side_effect=[states, arcs]
    ) as connect:
        result = generate_continuity(*sources, models, Event(), progress)
    assert [c.args[0] for c in connect.call_args_list] == [
        models.get("states"),
        models.get("arcs"),
    ]
    assert [c.kwargs["reply_tokens"] for c in connect.call_args_list] == (
        [2048, 8192] if external_arcs else [8192, 2048]
    )
    assert seen == list(range(1, 579))
    assert (arcs.__enter__.return_value.chat.call_count == 3) == external_arcs
    assert result["histories"] == [_HISTORY]
    expected: Phase = {
        "status": "gap",
        "text": _END,
        "sceneIds": [],
        "segmentIds": ["id-1"],
    }
    assert result["arcs"][0]["outcome"] == expected
    assert sources == original
    assert [c.args for c in progress.call_args_list] == [(0, 3), (1, 3), (2, 3), (3, 3)]


# @verifies REQ-PLT-005
def test_stop_during_search_closes_shared_server() -> None:
    stop = Event()
    progress = Mock()

    def chat(body: Json) -> Json:
        if body["response_format"]["json_schema"]["name"] == "states":
            return _reply({"histories": []})
        stop.set()
        return {}

    with patch("backend.generation.dialogue.connect") as connect:
        server = connect.return_value
        server.__enter__.return_value.chat.side_effect = chat
        with pytest.raises(Cancelled):
            generate_continuity(*_sources(), {}, stop, progress)
        connect.assert_called_once()
        server.__exit__.assert_called_once()
        assert server.__enter__.return_value.chat.call_count == 2
    assert [c.args for c in progress.call_args_list] == [(0, 3), (1, 3)]


# @verifies REQ-PLT-004
def test_all_threads_keep_scene_and_phrase_numbers_separate() -> None:
    scenes, story, speech, threads = _sources()
    for i in range(2, 29):
        text = "События в городе. " * 30 + f"Конец {i}."
        story["events"].append({"eventId": f"e{i}", "text": text, "segmentIds": []})
        scenes.append(
            Scene(
                title="Город",
                summary=text,
                importance="medium",
                blocks=[{"eventIds": [f"e{i}"], "text": text}],
            )
        )
    threads = [
        Thread(
            title="Письмо",
            text=_PLAN if n == 1 else "Поиск чужого письма.",
            sceneIds=[n],
        )
        for n in range(1, 14)
    ]

    def chat(body: Json) -> Json:
        size = len(json.dumps(body["response_format"]).encode()) + sum(
            len(m["content"].encode()) for m in body["messages"]
        )
        assert size + 512 <= 65536 - 8192
        data = json.loads(body["messages"][1]["content"])
        stage = body["response_format"]["json_schema"]["name"]
        if stage == "states":
            return _reply({"histories": []})
        if stage == "epilogue":
            assert data["threads"] == [
                [i, "Письмо", t["text"], [i]] for i, t in enumerate(threads, 1)
            ]
            assert data["scenes"][-1][-1].endswith("Конец 28.")
            (target,) = [
                n for n, _, text, ids in data["threads"] if text == _PLAN and ids == [1]
            ]
            return _reply(
                {"items": [{"thread": target, "segmentIds": [578], "text": _END}]}
            )
        numbers = [n for n, _, _, _ in data["threads"]]
        assert data["threads"] == [
            [n, "Письмо", threads[n - 1]["text"], [n]] for n in numbers
        ]
        if stage == "evidence":
            assert numbers == list(range(1, 14))
            assert data["speech"][-1] == [578, _END]
            return _reply(
                {"items": [{"thread": n, "segmentIds": [1]} for n in numbers]}
            )
        assert [s[0] for s in data["scenes"]] == list(range(1, 29))
        assert data["scenes"][-1][-1].endswith("Конец 28.")
        assert data["speech"] == [[1, "Отправлю письмо.", [1]]]
        unknown = {
            "status": "uncertain",
            "text": "Нет данных.",
            "sceneIds": [],
            "segmentIds": [],
        }
        return _reply(
            {
                "items": [
                    {
                        "thread": n,
                        "setup": {
                            "status": "present",
                            "text": _PLAN,
                            "sceneIds": [1],
                            "segmentIds": [1],
                        },
                        "development": unknown,
                        "outcome": unknown,
                    }
                    for n in numbers
                ]
            }
        )

    with patch("backend.generation.dialogue.connect") as connect:
        connect.return_value.__enter__.return_value.chat.side_effect = chat
        result = generate_continuity(
            scenes,
            story,
            speech,
            threads,
            {"states": _TARGET, "arcs": _TARGET},
            Event(),
            Mock(),
        )
        connect.assert_called_once()
    assert [a["thread"] for a in result["arcs"]] == list(range(1, 14))
    for arc in result["arcs"]:
        assert arc["setup"]["sceneIds"] == [1]
        assert arc["setup"]["segmentIds"] == ["id-578"]
        if arc["thread"] == 1:
            assert arc["outcome"]["status"] == "gap"
            assert arc["outcome"]["segmentIds"] == ["id-1"]
        else:
            assert arc["outcome"]["status"] == "uncertain"


# @verifies REQ-PLT-004
@pytest.mark.parametrize("previous", ["present", "gap"])
def test_independent_epilogue_recovers_missed_outcome(previous: str) -> None:
    scenes, story, speech, threads = _sources()
    speech["segments"] = [speech["segments"][0], *speech["segments"][-2:]]
    speech["segments"][1]["text"] = "Письмо отправили."
    scenes[0]["summary"] = "Лена пришла на почту."
    stages: list[str] = []

    def chat(body: Json) -> Json:
        stage = body["response_format"]["json_schema"]["name"]
        stages.append(stage)
        data = json.loads(body["messages"][1]["content"])
        if stage == "states":
            return _reply({"histories": []})
        if stage == "evidence":
            return _reply({"items": [{"thread": 1, "segmentIds": [1, 2]}]})
        if stage == "arcs":
            assert data["evidence"] == [[1, [1, 2]]]
            phase = {
                "status": "present",
                "text": "Приход на почту.",
                "sceneIds": [1],
                "segmentIds": [1],
            }
            outcome = (
                phase
                if previous == "present"
                else phase
                | {"status": "gap", "text": "Отправка пропущена.", "segmentIds": [2]}
            )
            return _reply(
                {
                    "items": [
                        {
                            "thread": 1,
                            "setup": phase,
                            "development": phase,
                            "outcome": outcome,
                        }
                    ]
                }
            )
        assert stage == "epilogue"
        assert data["speech"] == [
            [1, "Отправлю письмо."],
            [2, "Письмо отправили."],
            [3, _END],
        ]
        assert data["unlinked"] == [2, 3]
        assert data["threads"] == [[1, "Письмо", _PLAN, [1]]]
        assert data["scenes"] == [[1, "high", "На почте", "Лена пришла на почту."]]
        # Первая ссылка на фразу контекста недопустима, нужен повтор.
        ids = [1] if stages.count("epilogue") == 1 else [3]
        return _reply({"items": [{"thread": 1, "segmentIds": ids, "text": _END}]})

    with patch("backend.generation.dialogue.connect") as connect:
        connect.return_value.__enter__.return_value.chat.side_effect = chat
        result = generate_continuity(
            scenes, story, speech, threads, {}, Event(), Mock()
        )
    assert stages == ["states", "evidence", "arcs", "epilogue", "epilogue"]
    actual = result["arcs"][0]["outcome"]
    assert actual["status"] == "gap"
    assert (
        actual["text"] == ("Отправка пропущена. " if previous == "gap" else "") + _END
    )
    assert actual["sceneIds"] == ([1] if previous == "gap" else [])
    assert actual["segmentIds"] == (["id-2", "id-1"] if previous == "gap" else ["id-1"])
