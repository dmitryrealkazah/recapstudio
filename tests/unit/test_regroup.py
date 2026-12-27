from copy import deepcopy
from math import cos, radians, sin
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.cast.detect import Vector
from backend.cast.regroup import Face, regroup


def _row(key: str, frame: int, angle: int) -> Face:
    return {
        "groupId": key,
        "faceId": f"f{frame}:{key}",
        "frame": frame,
        "timeMs": frame * 40,
        "quality": 1,
        "box": [0.1, 0.1, 0.4, 0.4],
        "angle": angle,
    }


def _feature(cv: Any, model: Any, row: Face) -> Vector:
    angle = radians(row["angle"])
    return np.array([cos(angle), sin(angle)], dtype=np.float32)


def _run(groups: dict[str, list[Face]]) -> list[tuple[str, str]]:
    original = deepcopy(groups)
    with (
        patch("backend.cast.regroup.import_module"),
        patch("backend.cast.regroup._feature", _feature),
    ):
        result = regroup(Mock(), groups, (Path(), Path(__file__)), Event(), Mock())
    assert groups == original
    return result


# @verifies REQ-CAST-002
@pytest.mark.parametrize(
    ("frame", "angle", "match"),
    [(5, 62, True), (10, 62, False), (5, 70, False), (100, 25, True)],
)
def test_continuity_requires_independent_similarity(
    frame: int, angle: int, match: bool
) -> None:
    groups = {"A": [_row("A", 0, 0)], "B": [_row("B", frame, angle)]}
    assert _run(groups) == ([("B", "A")] if match else [])


# @verifies REQ-CAST-002
def test_bridge_cannot_override_shared_frame_or_incompatible_faces() -> None:
    groups = {
        "A": [_row("A", 0, 0)],
        "B": [_row("B", 50, 20)],
        "C": [_row("C", 0, 50)],
    }
    assert _run(groups) == [("B", "A")]
    groups["C"] = [_row("C", 100, 65)]
    assert _run(groups) == [("B", "A")]
    groups["C"] = [_row("C", 0, 40)]
    assert _run(groups) == []


# @verifies REQ-CAST-002
def test_match_multiple_views_but_not_one_lucky_pair() -> None:
    groups = {
        "A": [_row("A", 0, 0), _row("A", 50, 90)],
        "B": [_row("B", 100, 95), _row("B", 150, 5)],
    }
    assert _run(groups) == [("B", "A")]
    groups["B"][1]["angle"] = 180
    assert _run(groups) == []


# @verifies REQ-CAST-002
def test_cancel_before_loading_sface() -> None:
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        regroup(Mock(), {}, (Path(), Path()), stop, Mock())
