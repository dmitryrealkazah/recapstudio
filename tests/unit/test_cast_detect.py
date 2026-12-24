from fractions import Fraction

import numpy as np

from backend.cast.detect import _assign, _Face, _Group, _positions


def _face(cosine: float) -> _Face:
    vector = np.array([cosine, (1 - cosine**2) ** 0.5], dtype=np.float32)
    return _Face([0.1, 0.2, 0.3, 0.4], vector, 1, "")


# @verifies REQ-CAST-002
def test_strongest_pair_wins_even_if_second_and_groups_never_merge() -> None:
    groups: list[_Group] = []
    assert _assign(groups, [_face(1)], 0, 0) == [1]
    assert _assign(groups, [_face(0.6), _face(1)], 1, 0) == [2, 1]
    assert _assign(groups, [], 2, 1) == []
    assert _assign(groups, [_face(1), _face(0.6)], 3, 2) == [1, 2]
    assert _assign(groups, [_face(1), _face(1)], 4, 3) == [1, 2]


# @verifies REQ-CAST-002
def test_track_bonus_ends_at_cut_or_missing_detection() -> None:
    for step, shot, expected in [(1, 0, 1), (1, 1, 2), (2, 0, 2)]:
        groups: list[_Group] = []
        _assign(groups, [_face(1)], 0, 0)
        assert _assign(groups, [_face(0.35)], step, shot) == [expected]


# @verifies REQ-CAST-002
def test_sampling_grid_plus_centers_and_low_fps() -> None:
    assert _positions(27, (2,), Fraction(25)) == [0, 1, 5, 10, 14, 15, 20, 25]
    assert _positions(4, (1, 2), Fraction(2)) == [0, 1, 2, 3]
    frames = _positions(24000, (), Fraction(24000, 1001))
    assert {int(i * Fraction(4800, 1001)) for i in range(5005)} <= set(frames)
    assert frames == sorted(set(frames)) and frames[-1] < 24000
