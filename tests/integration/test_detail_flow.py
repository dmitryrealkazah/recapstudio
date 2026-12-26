import os
from base64 import b64decode
from pathlib import Path
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from backend.generation.detail import inspect_detail
from backend.generation.detail_ocr import recognize
from backend.generation.dialogue import Json
from backend.generation.recheck_frames import extract
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg


# @verifies REQ-FACT-005
def test_original_positions_and_region(tmp_path: Path) -> None:
    film = tmp_path / "Номер.mkv"
    ffmpeg(
        "-itsoffset",
        "1.2",
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=640x360:r=25:d=4,"
        "drawbox=x=560:y=310:w=64:h=32:color=white:t=fill:enable='eq(n,75)'",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    stop = Event()
    _, _, frames = extract(
        project,
        [{"frameId": "f75", "timeMs": 3000}],
        2000,
        4000,
        {},
        stop,
    )
    for frame in frames:
        frame["png"] = "размеченное превью не источник"
    with patch(
        "backend.generation.detail.recognize", side_effect=OSError("Нет пакета")
    ):
        result = inspect_detail(project, frames, None, stop)
    assert result["ocrStatus"] == "unavailable" and "Нет пакета" in result["ocrText"]
    assert len(result["crops"]) == 3
    best = result["crops"][0]
    assert (best["frameId"], best["timeMs"]) == ("f75", 3000)
    assert best["x"] + best["width"] >= 624 / 640
    assert best["y"] + best["height"] >= 342 / 360

    region: Json = {"x": 0.75, "y": 0.75, "width": 0.25, "height": 0.25}
    with patch("backend.generation.detail.recognize", return_value=["42", "43", "42"]):
        result = inspect_detail(project, frames, region, stop)
    assert result["ocrStatus"] == "uncertain" and "расходятся" in result["ocrText"]
    best = result["crops"][0]
    assert region.items() <= best.items()
    assert best["ocr"] == "42"
    image = cv2.imdecode(
        np.frombuffer(b64decode(best["png"]), np.uint8), cv2.IMREAD_COLOR
    )
    assert image is not None and image.shape[:2] == (576, 1024)
    assert image[350, 640].min() > 230
    assert image[10, 10, 2] < 20
    with pytest.raises(ValueError, match="времени"):
        inspect_detail(project, [frames[0] | {"timeMs": 1}], None, stop)


# @verifies REQ-FACT-005
def test_fine_print_survives_sharper_wide_shot(tmp_path: Path) -> None:
    film = tmp_path / "Два плана.mkv"
    wide = np.full((360, 640), 35, np.uint8)
    wide[:, ::4] = 255
    page = np.full_like(wide, 215)
    page[:, :200:6] = 165
    for i in range(5):
        cv2.putText(
            page, "FORM 123456", (405, 140 + i * 20), 0, 0.6, 125, 1, cv2.LINE_AA
        )
    ffmpeg(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        "640x360",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-crf",
        "0",
        str(film),
        data=wide.tobytes() * 8 + page.tobytes() * 4,
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    frames: list[Json] = [{"frameId": f"f{i}", "timeMs": i * 40} for i in range(12)]
    # В ручной области нет текста: менее резкий план должен остаться и без этой подсказки.
    manual: Json = {"x": 0, "y": 0.25, "width": 0.25, "height": 0.5}
    for region in (None, manual):
        with patch("backend.generation.detail.recognize", return_value=[""] * 3):
            crops = inspect_detail(project, frames, region, Event())["crops"]
        assert len({c["frameId"] for c in crops}) == 3
        assert any(c["timeMs"] < 320 for c in crops)
        assert any(c["timeMs"] >= 320 for c in crops)
        if region is None:
            assert crops[0]["timeMs"] >= 320 and crops[0]["x"] > 0.35
        else:
            assert all(manual.items() <= c.items() for c in crops)


# @verifies REQ-FACT-005
@pytest.mark.skipif(os.name != "nt", reason="Требуется Windows OCR с ru или en-US")
def test_windows_ocr_digits() -> None:
    image = np.full((220, 720, 3), 255, np.uint8)
    cv2.putText(image, "12345", (70, 165), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 0, 0), 8)
    png = cv2.imencode(".png", image)[1].tobytes()
    first, second = recognize([png, png], Event())
    assert first == second
    assert "".join(first.split()) == "12345"
