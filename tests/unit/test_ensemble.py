from copy import deepcopy
from math import cos, radians, sin
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import numpy as np

from backend.cast.ensemble import compare
from backend.cast.regroup import Face


def _row(key: str, frame: int, angle: int, quality: float = 0.2) -> Face:
    return {
        "groupId": key,
        "faceId": f"{key}:{frame}",
        "frame": frame,
        "timeMs": frame * 40,
        "box": [0.1, 0.1, 0.3, 0.3],
        "quality": quality,
        "angle": angle,
    }


def _run(*rows: Face) -> tuple[list[tuple[str, str]], list[Face]]:
    groups: dict[str, list[Face]] = {}
    for row in rows:
        groups.setdefault(row["groupId"], []).append(row)
    before = deepcopy(groups)

    def features(cv: Any, paths: Any, faces: Any, check: Any) -> Any:
        for face in faces:
            angle = face["angle"]
            if isinstance(paths, Path):
                angle = face.get("mobile", angle)
            yield face, np.array([cos(radians(angle)), sin(radians(angle))], np.float32)

    with patch("backend.cast.ensemble._features", features):
        result = compare(groups, (Path(), Path()), Path(), Event(), Mock())
    assert groups == before
    return result


# @verifies REQ-CAST-002
def test_joint_confirmation_and_motion() -> None:
    a = _row("A", 0, 0)
    b = _row("B", 50, 60)
    # Обе модели подтверждают сходство ниже одиночного порога 0.55.
    assert _run(a, b) == ([("B", "A")], [])
    assert _run(a, dict(b, mobile=90)) == ([], [])
    assert not _run(a, dict(b, quality=0.05))[0]
    c = _row("B", 5, 67, 0.05)
    assert not _run(a, c)[0]
    assert _run(a, c, _row("B", 10, 67, 0.05)) == ([("B", "A")], [])
    assert not _run(a, c, _row("B", 20, 67, 0.05))[0]
    assert not _run(a, c, _row("B", 10, 67), _row("C", 5, 170))[0]


# @verifies REQ-CAST-002
def test_views_and_competing_people() -> None:
    a = [_row("A", 0, 0), _row("A", 10, 90)]
    b = [_row("B", 50, 95), _row("B", 70, 5)]
    assert _run(*a, *b) == ([("B", "A")], [])
    assert not _run(*a, b[0], _row("B", 70, 180))[0]
    merges, suggestions = _run(a[0], b[1], _row("C", 70, 5, 0.01))
    assert not merges
    assert [row["id"] for row in suggestions] == ["B", "C"]


# @verifies REQ-CAST-002
def test_full_frame_history_and_no_bridge() -> None:
    a = [_row("A", i, 0) for i in range(13)]
    a.append(_row("A", 100, 0, 0.01))
    b = _row("B", 50, 15)
    assert _run(*a, b, _row("C", 100, 60)) == ([("B", "A")], [])
    merges, suggestions = _run(*a, b, _row("C", 110, 65))
    assert merges == [("B", "A")]
    assert len(suggestions) == 1
    assert suggestions[0]["id"] == "C" and suggestions[0]["targetId"] == "A"


# @verifies REQ-CAST-002
def test_ranked_unique_limit() -> None:
    rows = [_row(str(i), i * 10, i, 0.01) for i in range(12)]
    merges, pairs = _run(*rows)
    assert not merges and len(pairs) == 30
    assert len({(row["id"], row["targetId"]) for row in pairs}) == 30
    assert pairs == sorted(pairs, key=lambda row: -row["score"])
    assert all(0 <= row["score"] <= 1 and row["reason"] for row in pairs)
    assert _run(*reversed(rows)) == (merges, pairs)
