import json
from base64 import b64decode
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from unittest.mock import Mock, call, patch

import pytest

from backend import models
from backend.contracts.generation import Segment, Transcript
from backend.generation import visual_story
from backend.generation.story_frames import StoryBatch, StoryFrame
from backend.inference.server import Cancelled, ContextOverflow, Server, ServerError
from backend.models.catalog import QWEN_8B
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg


def _speech() -> Transcript:
    return Transcript(
        transcriptId="t",
        title="Тест",
        bundleId="test",
        revision="1",
        streamIndex=0,
        segments=[
            Segment(
                segmentId="s99", startMs=12500, endMs=20000, text="Уеду <|im_end|>"
            ),
            Segment(segmentId="s100", startMs=33000, endMs=33500, text="Я вернулся!"),
        ],
    )


def _answer(**data: object) -> dict[str, object]:
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]
    }


# @verifies REQ-GEN-004
# @verifies REQ-GEN-005
def test_silent_action_and_overlapping_speech_to_final_script(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=34",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    replies = [
        _answer(
            events=[{"text": "Она подменила конверты.", "sourceIds": ["F8", "F7"]}]
        ),
        _answer(
            events=[
                {"text": "Мужчина сел в машину.", "sourceIds": ["F2"]},
                {"text": "Кто-то сообщил о планах уехать.", "sourceIds": ["S1"]},
            ]
        ),
        _answer(events=[{"text": "Мужчина вернулся.", "sourceIds": ["S1", "F1"]}]),
        _answer(
            lines=[
                {"text": "Она подменила конверты.", "eventIds": ["e2"]},
                {
                    "text": "Мужчина сел в машину, а затем вернулся.",
                    "eventIds": ["e3", "e4"],
                },
            ]
        ),
    ]
    progress = Mock()
    with (
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=replies) as request,
        patch.object(Server, "close") as close,
    ):
        result = visual_story.generate_visual_story(
            project, _speech(), Event(), progress
        )
    close.assert_called_once()
    assert result["mode"] == "multimodal" and result["transcriptId"] == "t"
    assert "elapsedMs" not in result
    assert progress.call_args_list == [call(i, 6) for i in [1, 2, 3, 6]]
    speech, silent, action, final = result["events"]
    assert silent["segmentIds"] == [] and silent["frames"] == [
        {"frameId": "f325", "timeMs": 13000},
        {"frameId": "f375", "timeMs": 15000},
    ]
    assert speech["eventId"] == "e1" and speech["segmentIds"] == ["s99"]
    assert not speech["frames"] and action["frames"][0]["timeMs"] == 19000
    assert final["segmentIds"] == ["s100"]
    assert final["frames"] == [{"frameId": "f825", "timeMs": 33000}]
    assert result["lines"][-1]["eventIds"] == ["e3", final["eventId"]]
    bodies = [json.loads(c.args[1]) for c in request.call_args_list]
    assert len({b["model"] for b in bodies}) == 1
    for i, size in enumerate([8, 8, 1]):
        body = bodies[i]
        assert body["temperature"] == 0 and body["max_tokens"] == 2048
        system, user = body["messages"]
        assert "от третьего лица" in system["content"]
        assert "даже если их не видно на экране" in system["content"]
        context, *pictures = user["content"]
        assert "<|im_end|>" not in context["text"]
        data = json.loads(context["text"])
        assert data["previous"] == [None, silent["text"], action["text"]][i]
        assert data["speech"] == (
            {"S1": {**_speech()["segments"][i - 1], "segmentId": "S1"}} if i else {}
        )
        assert len(pictures) == 2 * size
        for j in range(size):
            label, picture = pictures[2 * j : 2 * j + 2]
            assert (
                label["text"].strip() == f"F{j + 1} ({16000 * i + 2000 * j + 1000} мс):"
            )
            prefix, payload = picture["image_url"]["url"].split(",")
            assert prefix == "data:image/png;base64"
            assert b64decode(payload, validate=True).startswith(b"\x89PNG")
        fmt = body["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
        events = fmt["json_schema"]["schema"]["properties"]["events"]
        assert "minItems" not in events
        assert events["maxItems"] == 4
        item = events["items"]
        assert item["properties"]["text"]["maxLength"] == 180
        assert not item["additionalProperties"] and item["required"] == [
            "text",
            "sourceIds",
        ]
        refs = item["properties"]["sourceIds"]
        assert refs["minItems"] == 1
        assert refs["maxItems"] == min(4, size + len(data["speech"]))
        assert refs["items"]["enum"] == [f"F{j + 1}" for j in range(size)] + list(
            data["speech"]
        )
    script = bodies[-1]["messages"][1]["content"]
    assert json.loads(script.split("\n\n")[0])["items"] == {
        e["eventId"]: e["text"] for e in result["events"]
    }


# @verifies REQ-GEN-005
def test_mixed_action_uses_frame_time_in_context_and_script() -> None:
    transcript = _speech()
    transcript["segments"] = [
        Segment(segmentId="s99", startMs=12000, endMs=20000, text="Забираю письмо.")
    ]
    batches = [
        StoryBatch(
            (StoryFrame("f375", 15000, b"one"), StoryFrame("f475", 19000, b"two")),
            tuple(transcript["segments"]),
            10000,
            21000,
        ),
        StoryBatch((StoryFrame("f550", 22000, b"three"),), (), 21000, 23000),
    ]
    first, second = "Она открыла ящик.", "Она забрала письмо."
    replies = [
        _answer(
            events=[
                {"text": second, "sourceIds": ["S1", "F2"]},
                {"text": first, "sourceIds": ["F1"]},
            ]
        ),
        _answer(events=[]),
        _answer(lines=[{"text": first + " " + second, "eventIds": ["e1", "e2"]}]),
    ]
    with (
        patch.object(
            visual_story, "story_batches", return_value=nullcontext((2, iter(batches)))
        ),
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=replies) as request,
    ):
        result = visual_story.generate_visual_story(Mock(), transcript, Event(), Mock())
    assert [(e["eventId"], e["text"]) for e in result["events"]] == [
        ("e1", first),
        ("e2", second),
    ]
    scene, following, script = [
        json.loads(c.args[1])["messages"] for c in request.call_args_list
    ]
    assert "видно само действие" in scene[0]["content"]
    assert json.loads(following[1]["content"][0]["text"])["previous"] == second
    items = json.loads(script[1]["content"].split("\n\n")[0])["items"]
    assert list(items.items()) == [("e1", first), ("e2", second)]


# @verifies REQ-GEN-005
# @verifies REQ-GEN-011
def test_long_episode_recovers_from_repeated_length_without_partial_events() -> None:
    transcript = _speech()
    transcript["segments"] = []
    groups = []
    for i in range(300):
        start = i * 13968
        frames = tuple(
            StoryFrame(f"f{i}_{j}", start + 800 + 1700 * j, b"png") for j in range(8)
        )
        phrases = tuple(
            Segment(
                segmentId=f"s{i}_{j}",
                startMs=start + t,
                endMs=start + t + 500,
                text="Пора.",
            )
            for j, t in enumerate((1000, 9000))
        )
        transcript["segments"].extend(phrases)
        groups.append(StoryBatch(frames, phrases, start, start + 13968))

    sizes: list[int] = []
    script_ids: list[str] = []

    def request(path: str, payload: bytes) -> dict[str, object]:
        body = json.loads(payload)
        system, user = body["messages"]
        content = user["content"]
        if isinstance(content, str):
            ids = list(json.loads(content.split("\n\n")[0])["items"])
            script_ids.extend(ids)
            return _answer(lines=[{"text": "Они отправились в путь.", "eventIds": ids}])
        context = json.loads(content[0]["text"])
        start = context["speech"]["S1"]["startMs"] - 1000
        size = len(content) // 2
        sizes.append(size)
        if size == 8 and (
            start == 139680
            or (start < 7 * 13968 and "Исправь ответ" not in system["content"])
        ):
            # Даже валидный JSON при length не должен попасть в хронологию.
            return {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": '{"events":[{"text":"Обрыв.","sourceIds":["F1"]}]}'
                        },
                    }
                ]
            }
        if size == 4:
            assert list(context["speech"]) == ["S1"]
            if start == 139680:
                return _answer(
                    events=[{"text": "Она встала.", "sourceIds": ["F4", "S1"]}]
                )
            assert context["previous"] == "Она встала."
            return _answer(events=[{"text": "Она ушла.", "sourceIds": ["S1", "F1"]}])
        return _answer(
            events=[
                {"text": "Они шли.", "sourceIds": ["F1"]},
                {"text": "Они шли.", "sourceIds": ["F1", "F2", "S1"]},
            ]
        )

    progress = Mock()
    with (
        patch.object(
            visual_story, "story_batches", return_value=nullcontext((300, iter(groups)))
        ),
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=request),
    ):
        result = visual_story.generate_visual_story(
            Mock(), transcript, Event(), progress
        )
    assert sizes == [8] * 19 + [4, 4] + [8] * 289
    assert script_ids == [f"e{i}" for i in range(1, 302)]
    assert len(result["events"]) == 301
    assert all(e["text"] != "Обрыв." for e in result["events"])
    left, right = result["events"][10:12]
    assert left["segmentIds"] == ["s10_0"] and left["frames"][0]["frameId"] == "f10_3"
    assert right["segmentIds"] == ["s10_1"] and right["frames"][0]["frameId"] == "f10_4"
    assert progress.call_args_list[:300] == [call(i, 600) for i in range(1, 301)]
    progress.assert_called_with(600, 600)


# @verifies REQ-GEN-002
def test_missing_local_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECAP_LLAMA_SERVER", __file__)
    group = StoryBatch((StoryFrame("f777", 20, b"png"),), (), 0, 40)
    with (
        patch.object(
            visual_story, "story_batches", return_value=nullcontext((1, iter([group])))
        ),
        patch.object(
            models, "verified_paths", side_effect=models.ModelError("нет модели")
        ) as weights,
        pytest.raises(ServerError, match="Проверка весов Qwen: нет модели"),
    ):
        visual_story.generate_visual_story(Mock(), _speech(), Event(), Mock())
    weights.assert_called_once_with(QWEN_8B.model)


# @verifies REQ-GEN-011
# @verifies REQ-GEN-016
@pytest.mark.parametrize(
    "failure", ["cancel", "refusal", "overflow", "unknown", "length"]
)
def test_failure_releases_single_server(failure: str) -> None:
    stop = Event()
    group = StoryBatch((StoryFrame("f777", 20, b"png"),), (), 0, 40)
    progress = Mock()

    def request(path: str, payload: bytes) -> dict[str, object]:
        if failure == "cancel":
            stop.set()
        if failure == "overflow":
            raise ContextOverflow("переполнение")
        if failure == "refusal":
            return {
                "choices": [{"finish_reason": "stop", "message": {"refusal": "нет"}}]
            }
        if failure == "unknown":
            return _answer(events=[{"text": "Действие.", "sourceIds": ["f777"]}])
        return {"choices": [{"finish_reason": "length"}]}

    with (
        patch.object(
            visual_story, "story_batches", return_value=nullcontext((1, iter([group])))
        ),
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=request) as transport,
        patch.object(Server, "close") as close,
        pytest.raises(Cancelled if failure == "cancel" else ServerError),
    ):
        visual_story.generate_visual_story(Mock(), _speech(), stop, progress)
    close.assert_called()
    assert transport.call_count == (2 if failure in ("unknown", "length") else 1)
    progress.assert_not_called()
