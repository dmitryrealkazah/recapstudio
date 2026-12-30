import json
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.contracts.generation import Segment, Transcript
from backend.generation.visual_story import generate_visual_story
from backend.inference.server import Server
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg
from tests.integration.test_dialogue_flow import answer


# @verifies REQ-GEN-017
# @verifies REQ-GEN-005
@pytest.mark.parametrize("with_faces", [False, True])
@pytest.mark.parametrize("reaction", [False, True])
def test_motion_before_cut_during_speech(
    tmp_path: Path, with_faces: bool, reaction: bool
) -> None:
    film = tmp_path / "move.mkv"
    pixels = np.zeros((85, 180, 320, 3), dtype=np.uint8)
    for i in range(55, 60):
        size = (i - 53) * 10
        pixels[i, 40 : 40 + size, 80 : 80 + size] = 180
    pixels[60:, :, :, 2] = 255
    if reaction:
        # Более сильное перемещение во втором плане не вытесняет начало.
        for i, width in enumerate((20, 50, 90), 61):
            pixels[i:, 20:140, 80 : 80 + width] = 255
    ffmpeg(
        "-itsoffset",
        "1.25",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "320x180",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "0",
        str(film),
        data=pixels.tobytes(),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    transcript = Transcript(
        transcriptId="t",
        title="Тест",
        bundleId="test",
        revision="1",
        streamIndex=0,
        segments=[
            Segment(segmentId="s7", startMs=2050, endMs=2500, text="Оставь здесь.")
        ],
    )
    event = {"text": "Предмет приблизился.", "sourceIds": ["F5", "F4"]}
    if with_faces:
        event["roles"] = []
    with (
        patch.object(Server, "_start"),
        patch.object(
            Server,
            "_request",
            side_effect=[
                answer(events=[event]),
                answer(lines=[{"text": event["text"], "eventIds": ["e1"]}]),
            ],
        ) as request,
        patch.object(Server, "close"),
    ):
        result = generate_visual_story(
            project,
            transcript,
            Event(),
            Mock(),
            ("catalog", {}) if with_faces else None,
        )
    scene, _ = request.call_args_list
    system, user = json.loads(scene.args[1])["messages"]
    assert "кадр самого действия" in system["content"]
    assert "не считай движение непрерывным" in system["content"]
    data = json.loads(user["content"][0]["text"])
    assert data["series"] == [
        ["F3", "F4", "F5", "F6", "F7"] if reaction else ["F3", "F4", "F5", "F6"]
    ]
    assert data["cutsBefore"] == ["F6"]
    assert data["speech"]["S1"]["text"] == "Оставь здесь."
    labels = [part["text"].strip() for part in user["content"][1::2]]
    expected = [15, 45, 50, 58, 59, *([62, 65] if reaction else [70]), 72]
    assert labels == [f"F{i} ({n * 40} мс):" for i, n in enumerate(expected, 1)]
    assert result["events"][0]["frames"] == [
        {"frameId": "f58", "timeMs": 2320},
        {"frameId": "f59", "timeMs": 2360},
    ]
    assert result["events"][0]["segmentIds"] == []
