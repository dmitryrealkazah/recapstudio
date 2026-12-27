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
@pytest.mark.parametrize("small", ["A", "B"])
def test_distant_groups_each_need_one_reliable_sample(small: str) -> None:
    groups = {"A": [_row("A", 0, 0), _row("A", 10, 0)], "B": [_row("B", 50, 0)]}
    for row in groups[small]:
        row["quality"] = 0.099
    assert _run(groups) == []
    groups[small][-1]["quality"] = 0.1
    assert _run(groups) == [("B", "A")]


# @verifies REQ-CAST-002
def test_low_quality_competitor_still_blocks_ambiguous_merge() -> None:
    groups = {"A": [_row("A", 0, 0)], "B": [_row("B", 50, 20)]}
    assert _run(groups) == [("B", "A")]
    # B и C видны одновременно и одинаково похожи на A.
    groups["C"] = [_row("C", 50, 20)]
    assert _run(groups) == []
    groups["C"][0]["quality"] = 0.05
    assert _run(groups) == []


# @verifies REQ-CAST-002
def test_low_quality_requires_continuity_even_between_noncentral_members() -> None:
    groups = {
        "A": [_row("A", 5, 0)],
        "B": [_row("B", 0, 0)],
        "C": [_row("C", 10, 0)],
    }
    assert _run(groups) == [("B", "A"), ("C", "A")]
    # У A есть соседство с B и C, но между B и C его нет.
    groups["C"][0]["quality"] = 0.05
    assert _run(groups) == []


# @verifies REQ-CAST-002
def test_shared_frame_outside_both_samples_blocks_merge() -> None:
    groups = {
        key: [_row(key, start + i, 0) for i in range(23)] + [_row(key, 100, 0)]
        for key, start in (("A", 0), ("B", 50))
    }
    for rows in groups.values():
        rows[-1]["quality"] = 0.01
    assert _run(groups) == []
    groups["B"][-1] = _row("B", 150, 0)
    assert _run(groups) == [("B", "A")]


# @verifies REQ-CAST-002
@pytest.mark.parametrize("overlap", [True, False])
def test_sface_only_samples_and_overlapping_neighbors(overlap: bool) -> None:
    rows = [_row("A", i * 10, 0) for i in range(24)]
    neighbor = _row("B", 231, 0)
    for row in [*rows, neighbor]:
        row["quality"] = 0.05
    if not overlap:
        neighbor["box"] = [0.6, 0.6, 0.2, 0.2]
    groups = {"A": rows, "B": [neighbor]}
    progress = Mock()
    with (
        patch("backend.cast.regroup.import_module"),
        patch("backend.cast.regroup._feature", side_effect=_feature) as feature,
    ):
        merges = regroup(Mock(), groups, (Path(), Path(__file__)), Event(), progress)
    expected = rows[::2] + [neighbor] + ([rows[-1]] if overlap else [])
    assert [c.args[2] for c in feature.call_args_list] == expected
    assert merges == ([("B", "A")] if overlap else [])
    total = len(expected) + 2
    assert [c.args for c in progress.call_args_list] == [
        (i, total) for i in range(total + 1)
    ]


# @verifies REQ-CAST-002
def test_cancel_before_loading_sface() -> None:
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        regroup(Mock(), {}, (Path(), Path()), stop, Mock())
