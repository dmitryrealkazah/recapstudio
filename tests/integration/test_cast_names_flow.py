import json
import os
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.cast import names, store
from backend.contracts.generation import Segment, Transcript
from backend.generation.speakers_audio import Voice
from backend.inference.local_api import Target
from backend.project import Draft, create_project


# @verifies REQ-CAST-007
# @verifies REQ-CAST-009
@pytest.mark.parametrize(
    "separate, moving, different",
    [(True, True, True), (True, True, False), (False, True, True), (True, False, True)],
)
def test_two_roles_and_visible_speech(
    tmp_path: Path, separate: bool, moving: bool, different: bool
) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Фильм", 5, film))
    start = 10000 if separate else 1000
    segments = [
        Segment(segmentId=f"s{i}", startMs=t, endMs=t + 1000, text=text)
        for i, (t, text) in enumerate(
            [
                (0, "Меня зовут Вера."),
                (start, "Вера, ты здесь?"),
                (start + 1000, "Да."),
                (start + 2000, "Алла её зовут."),
            ]
        )
    ]
    transcript = Transcript(
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=1,
        transcriptId="t",
        segments=segments,
    )
    anchors = [s["startMs"] // 40 + 12 for s in segments]
    faces = [
        {
            "faceId": f"f{f}:1",
            "groupId": p,
            "frame": f,
            "timeMs": f * 40,
            "box": [0.1, 0.1, 0.5, 0.5],
            "quality": 0.9,
            "jpeg": jpeg,
        }
        for f, p, jpeg in zip(
            anchors,
            ["P001", "P002", "P001", "P001"],
            ["YWJj", "ZGVm", "Z2hp", "amts"],
            strict=True,
        )
    ]
    store.save(project, store.film_key(project), faces, Event(), os.replace)
    before = store.edit(
        project,
        {
            "castId": store.cast_id(project),
            "action": "rename",
            "id": "P001",
            "name": "Старое",
        },
    )
    target = Target(
        baseUrl="http://127.0.0.1:8080/v1",
        model="qwen4",
        context=65536,
        reasoning="off",
    )
    video = Mock(pts=list(range(400)))
    video.film.source.fps = 25
    video.film.source.time_base = Fraction(1, 25)

    def decode(
        _: object, positions: list[int], *args: object, **kwargs: object
    ) -> Iterator[tuple[int, bytes]]:
        for i in positions:
            img = np.full((200, 200), 130, dtype=np.uint8)
            img[40:50, 40:55] = img[40:50, 85:100] = 0
            if i in anchors and (i != anchors[0] or moving):
                img[90:100, 50:90] = 0
            yield i, cv2.imencode(".png", img)[1].tobytes()

    first = {"segmentId": "s0", "name": "Вера", "kind": "self"}
    second = {"segmentId": "s1", "name": "Вера", "kind": "address"}
    prompts = []

    def exchange(
        port: int, stop: Event, closed: Event, request: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if request is None:
            return {"data": [{"id": "qwen4"}]}
        assert request["model"] == "qwen4" and request["reasoning_effort"] == "off"
        content = request["messages"][1]["content"]
        prompts.append(content)
        assert "Старое" not in str(content)
        if isinstance(content, str):
            rows = [
                first,
                second,
                {"segmentId": "s3", "name": "Алла", "kind": "address"},
                {"segmentId": "s0", "name": "Нина", "kind": "self"},
            ]
        else:
            assert any(c["type"] == "image_url" for c in content)
            if (
                "different"
                in request["response_format"]["json_schema"]["schema"]["properties"]
            ):
                assert len(content) == 4
                return {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps({"different": different})
                            },
                        }
                    ]
                }
            data = json.loads(content[0]["text"])
            assert all(name == "Вера" for _, name in data["candidates"])
            rows = [
                dict(first, frameId="f12", speaker="P001", addressee=""),
                dict(
                    second, frameId=f"f{anchors[2]}", speaker="P002", addressee="P001"
                ),
                dict(first, frameId="f900", speaker="P001", addressee=""),
                dict(first, frameId="f12", speaker="P001", addressee="P999"),
            ]
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"rows": rows})},
                }
            ]
        }

    audio = [Voice(v, frozenset(range(0, 1000, 20)), "") for v in ("a", "b", "a", "a")]
    with (
        patch("backend.inference.local_api._exchange", exchange),
        patch.object(names, "admit", return_value=video),
        patch.object(names, "voices", return_value=audio),
        patch.object(names, "decode", decode),
        patch("backend.generation.speakers.decode", decode),
        patch.object(names, "_check_film"),
    ):
        result = names.identify(project, transcript, target, Event(), Mock())
    assert len(prompts) == (3 if separate else 2) + int(separate and moving)
    assert store.catalog(project) == before
    assert result["P002"] == {"name": "", "evidence": []}
    assert result["P001"]["name"] == (
        "Вера" if separate and moving and different else ""
    )
    intro, address = result["P001"]["evidence"]
    assert intro["jpeg"] == "YWJj" and intro["speaker"] == "P001"
    assert address["jpeg"] == "Z2hp" and address["speaker"] == "P002"
    assert address["addressee"] == address["subject"] == "P001"
    assert address["timeMs"] == start and address["text"] == "Вера, ты здесь?"
