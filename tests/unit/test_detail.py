from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.generation.detail import _crop, _reading, _validate
from backend.generation.detail_ocr import _wait
from backend.generation.dialogue import Json
from backend.inference.server import Cancelled


# @verifies REQ-FACT-005
@pytest.mark.parametrize(
    "values, status",
    [
        (["СЕЙФ  42", "СЕЙФ\n42"], "read"),
        (["СЕЙФ 42", "СЕЙФ 43", "СЕЙФ 42"], "uncertain"),
        (["СЕЙФ 42", ""], "uncertain"),
        (["СЕЙФ 42"], "uncertain"),
        (["...", "..."], "uncertain"),
        (["", ""], "uncertain"),
    ],
)
def test_reading(values: list[str], status: str) -> None:
    crops: list[Json] = [{} for _ in values]
    with patch("backend.generation.detail.recognize", return_value=values):
        state, text = _reading(crops, [b"png"] * len(values), Event())
    assert state == status and text
    assert [c["ocr"] for c in crops] == [" ".join(s.split()) for s in values]
    assert (text == "СЕЙФ 42") == (status == "read")


# @verifies REQ-FACT-005
@pytest.mark.parametrize(
    "fields",
    [{"x": -0.1}, {"y": float("nan")}, {"width": 0}, {"height": True}, {"y": 0.6}],
)
def test_bounds(fields: Json) -> None:
    valid: Json = {"x": 0.5, "y": 0, "width": 0.5, "height": 0.5}
    _validate(valid)
    with pytest.raises(ValueError, match="область"):
        _validate(valid | fields)


# @verifies REQ-FACT-005
@pytest.mark.parametrize("start", [0.1, 0.3 - 0.2])
def test_pixel_boundaries_on_both_axes(start: float) -> None:
    png = cv2.imencode(".png", np.zeros((360, 640, 3), np.uint8))[1].tobytes()
    region: Json = {"x": start, "y": start, "width": 0.2, "height": 0.2}
    bounds = _crop(png, region).bounds
    assert bounds == {
        "x": 64 / 640,
        "y": 36 / 360,
        "width": 128 / 640,
        "height": 72 / 360,
    }


# @verifies REQ-FACT-005
@pytest.mark.parametrize("angle", [-35, 0, 30])
def test_auto_prefers_parallel_lines_over_sharp_stripes(angle: int) -> None:
    gray = np.full((360, 640), 200, np.uint8)
    gray[:, :220:4] = 0
    fallback = _crop(cv2.imencode(".png", gray)[1].tobytes(), None)
    assert not fallback.printed and fallback.bounds["x"] == 0
    page = gray[:, 320:].copy()
    for i in range(4):
        cv2.putText(
            page, "TEXT 456789", (100, 145 + i * 19), 0, 0.53, 120, 1, cv2.LINE_AA
        )
    gray[:, 320:] = cv2.warpAffine(
        page, cv2.getRotationMatrix2D((160, 165), angle, 1), (320, 360), borderValue=200
    )
    crop = _crop(cv2.imencode(".png", gray)[1].tobytes(), None)
    assert crop.printed
    assert crop.bounds["x"] * 640 >= 240
    assert 95 <= crop.bounds["y"] * 360 + 90 <= 235


# @verifies REQ-FACT-005
def test_ocr_stop_and_timeout() -> None:
    stop = Event()
    process = Mock()
    process.poll.return_value = None
    with (
        patch("backend.generation.detail_ocr.monotonic", side_effect=[0, 31]),
        pytest.raises(TimeoutError),
    ):
        _wait(process, stop)
    process.kill.assert_called_once()
    process.wait.assert_called_once()
    process.reset_mock()
    stop.set()
    with pytest.raises(Cancelled):
        _wait(process, stop)
    process.kill.assert_called_once()
    process.wait.assert_called_once()
