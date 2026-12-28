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
    store.automate(project, before["castId"], os.replace, names=result)
    assert store.catalog(project) == before
    assert store.story_sources(project, transcript)[0][1][12][0]["name"] == "Старое"


# @verifies REQ-CAST-007
# @verifies REQ-CAST-009
@pytest.mark.parametrize(
    "selection, count, between",
    [
        ("mention", 2, False),
        ("missed", 2, False),
        ("partial", 2, False),
        ("missed", 1, False),
        ("missed", 3, False),
        ("missed", 2, True),
        ("missed", 3, True),
    ],
)
def test_missed_exchange(
    tmp_path: Path, selection: str, count: int, between: bool
) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Фильм", 5, film))
    lines = ["Я забыл представиться.", "Борис.", "А, Рита.", "Очень приятно, Рита."]
    segments = [
        Segment(segmentId=f"s{i}", startMs=i * 1000, endMs=i * 1000 + 1000, text=text)
        for i, text in enumerate(lines)
    ]
    transcript = Transcript(
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=1,
        transcriptId="t",
        segments=segments,
    )
    detections = [(25 * i, i) for i in range(1, count + 1)]
    if between:
        # На «Борис» модель видит только кадры 25 и 35 с P001.
        detections = [(25, 1), (30, count), (35, 1), *detections[1:-1]]
    faces = [
        {
            "faceId": f"f{frame}:1",
            "groupId": f"P{i:03}",
            "frame": frame,
            "timeMs": frame * 40,
            "box": [0.1, 0.1, 0.5, 0.5],
            "quality": 0.9,
            "jpeg": ["YWJj", "ZGVm", "Z2hp"][i - 1],
        }
        for frame, i in detections
    ]
    store.save(project, store.film_key(project), faces, Event(), os.replace)
    target = Target(
        baseUrl="http://127.0.0.1:8080/v1", model="qwen4", context=8192, reasoning="off"
    )
    video = Mock(pts=list(range(100)))
    video.film.source.fps = 25
    video.film.source.time_base = Fraction(1, 25)
    png = cv2.imencode(".png", np.zeros((200, 200), dtype=np.uint8))[1].tobytes()

    def decode(
        _: object, positions: list[int], *args: object, **kwargs: object
    ) -> Iterator[tuple[int, bytes]]:
        for i in positions:
            yield i, png

    first = {"segmentId": "s1", "name": "Борис", "kind": "self"}
    dialogue = (
        [
            dict(s, status="unknown", basis="unknown", voice="", faceId="")
            for s in segments
        ]
        if selection == "mention"
        else None
    )
    server = Mock()

    def chat(request: dict[str, Any]) -> dict[str, Any]:
        content = request["messages"][1]["content"]
        rows = [first] if selection == "partial" else []
        if dialogue and isinstance(content, str):
            rows = [dict(first, kind="mention")]
        if isinstance(content, list):
            assert sum(c["type"] == "image_url" for c in content) == count
            if between:
                assert "f30" not in [
                    json.loads(c["text"])["frameId"]
                    for c in content[1:]
                    if c["type"] == "text"
                ]
            assert json.loads(content[0]["text"])["candidates"] == [
                *([] if dialogue else [["s1", "Борис"]]),
                ["s2", "Рита"],
                ["s3", "Рита"],
            ]
            rows = [dict(r, frameId="f25", speaker="P001", addressee="") for r in rows]
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"rows": rows})},
                }
            ]
        }

    server.chat.side_effect = chat
    with (
        patch.object(names, "connect") as connect,
        patch.object(names, "admit", return_value=video),
        patch.object(names, "voices", return_value=[None] * 4),
        patch.object(names, "decode", decode),
        patch("backend.generation.speakers._inspect"),
        patch(
            "backend.generation.speakers._summaries",
            return_value=[{"status": "unknown"}] * 4,
        ),
        patch.object(names, "_check_film"),
    ):
        connect.return_value.__enter__.return_value = server
        result = names.identify(
            project, transcript, target, Event(), Mock(), dialogue=dialogue
        )
    assert server.chat.call_count == 2
    version = store.cast_id(project)
    assert version
    saved = (
        {"voiceModel": "tracks", "transcriptId": "t", "speakers": dialogue}
        if dialogue
        else None
    )
    store.automate(project, version, os.replace, names=result, dialogues=saved)
    catalog = store.catalog(project)
    assert catalog
    if dialogue:
        assert catalog["dialogues"]["speakers"][1]["mentionedName"] == "Борис"
    for group in catalog["groups"]:
        assert not group["name"] and not group.get("autoName")
        rows = group.get("evidence", [])
        if count != 2:
            assert not rows
            continue
        if selection == "partial" and group["id"] == "P001":
            assert rows[0]["speaker"] == "P001" and rows[0]["text"] == lines[1]
            rows = rows[1:]
        assert [r["text"] for r in rows] == lines[1 if selection == "missed" else 2 :]
        for row in rows:
            assert not (
                row["speaker"] or row["addressee"] or row["subject"] or row["conflict"]
            )
            assert "Неизвестно" in row["reason"]
            assert row["jpeg"] == group["samples"][0]["jpeg"]
