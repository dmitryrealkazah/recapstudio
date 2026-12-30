from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest

from backend.generation.action_frames import Motion, bursts
from backend.generation.story_frames import _groups, _samples


def _scores(images: list[bytes]) -> list[int]:
    motion = Motion(len(images))
    for i, (a, b) in enumerate(pairwise(images), 1):
        motion.observe(i, a, b)
    return motion.scores


# @verifies REQ-GEN-017
def test_small_moving_object_with_low_mean_change() -> None:
    images = []
    for i in range(75):
        image = np.zeros((18, 32, 3), dtype=np.uint8)
        x = max(0, min(8, i - 42))
        image[4:7, x : x + 3] = 160
        images.append(image.tobytes())
    # В каждом переходе изменились 6 пикселей, средняя разность всего 1,67.
    scores = _scores(images)
    assert max(scores) == 6
    ((before, peak, after),) = bursts(scores, (), Fraction(25), lambda: None)
    assert before < 43 <= peak < 50 <= after
    assert before % 5 == after % 5 == 0


# @verifies REQ-GEN-017
@pytest.mark.parametrize(
    ("cut", "start", "finish", "peak"),
    [
        (25, 8, 15, 11),  # центр плана 12 раньше результата
        (10, 5, 9, 6),  # центр 5 уже не показывает исходное положение
        (25, 9, 16, 12),  # сосед 5 Гц на кадре 15 ещё внутри движения
    ],
)
def test_short_shot_keeps_both_positions_of_small_object(
    cut: int, start: int, finish: int, peak: int
) -> None:
    images = []
    for i in range(50):
        image = np.zeros((18, 32, 3), dtype=np.uint8)
        x = max(0, min(finish, i) - start + 1)
        image[4:7, x : x + 3] = 160
        images.append(image.tobytes())
    scores = _scores(images)
    assert scores[start : finish + 1] == [6] * (finish - start + 1)
    (points,) = bursts(scores, (cut,), Fraction(25), lambda: None)
    before, selected, after = points[:3]
    assert selected == peak and before < start and finish <= after < cut
    assert images[before] == images[0] and images[after] == images[finish]


# @verifies REQ-GEN-017
def test_long_run_stays_near_peak() -> None:
    scores = [0] * 100
    scores[40:64] = [6] * 24
    scores[41:43] = [25, 25]
    ((before, peak, after),) = bursts(scores, (), Fraction(25), lambda: None)
    assert peak == 41 and before < peak < after < 63


# @verifies REQ-GEN-017
def test_noise_uniform_flash_and_cut_do_not_trigger() -> None:
    rng = np.random.default_rng(42)
    images = [
        rng.integers(30, 45, (18, 32, 3), dtype=np.uint8).tobytes() for _ in range(50)
    ]
    images[8] = bytes([255]) * len(images[0])
    images[22:25] = [bytes([75]) * len(images[0])] * 3
    assert not any(_scores(images))
    images[35] = bytes([255]) * 90 + images[35][90:]
    assert not bursts(_scores(images), (), Fraction(25), lambda: None)
    scores = [0] * 100
    scores[49:52] = [12, 100, 12]
    assert not bursts(scores, (50,), Fraction(25), lambda: None)
    assert not bursts([0] + [15] * 99, (), Fraction(25), lambda: None)


# @verifies REQ-GEN-017
def test_late_peak_next_short_shot_and_group_boundary() -> None:
    scores = [0] * 400
    scores[335:340] = [6, 8, 24, 70, 95]
    cuts = (340, 341)
    series = bursts(scores, cuts, Fraction(25), lambda: None)
    assert series == [(330, 338, 339, 340)]
    base = [
        p
        for a, b in [(0, 340), (340, 341), (341, 400)]
        for p in _samples(a, b, Fraction(25))
    ]
    groups = _groups(base, cuts, series)
    positions = [s.position for g in groups for s in g]
    assert positions == sorted({i for i, _ in base} | set(series[0]))
    assert all(len(group) <= 8 for group in groups)
    assert [s.cut_before for s in groups[1][:4]] == [False, False, False, True]
    assert [s.position for s in groups[1][:4]] == list(series[0])


# @verifies REQ-GEN-017
def test_stronger_reaction_does_not_replace_start() -> None:
    scores = [0] * 100
    scores[57:60] = [6, 8, 10]
    scores[61:64] = [30, 40, 50]
    assert bursts(scores, (60,), Fraction(25), lambda: None) == [(50, 58, 59, 62, 65)]


# @verifies REQ-GEN-017
def test_post_cut_neighbour_can_also_show_position_before_next_motion() -> None:
    scores = [0] * 100
    scores[57:60] = [6, 8, 10]
    scores[71:83] = [6] * 12
    assert bursts(scores, (60,), Fraction(25), lambda: None) == [
        (50, 58, 59, 70, 76, 82)
    ]


# @verifies REQ-GEN-017
def test_plateau_keeps_last_frame_and_reaction() -> None:
    scores = [0] * 100
    scores[44:52] = [6] * 8
    assert bursts(scores, (52,), Fraction(25), lambda: None) == [(35, 47, 51, 60)]


# @verifies REQ-GEN-017
def test_local_selection_independent_of_previous_shot() -> None:
    scores = [0] * 160
    scores[20:25] = [20, 30, 50, 35, 20]
    scores[102:110] = [6] * 8
    for offset in (0, 10, 80, 100):
        cuts = (100 - offset,) if offset < 100 else ()
        selected = bursts(scores[offset:], cuts, Fraction(25), lambda: None)
        assert selected[-1][1] + offset == 105
        if offset < 20:
            assert len(selected) == 2


# @verifies REQ-GEN-017
def test_weak_scattered_changes_and_frequent_cuts() -> None:
    assert not bursts(
        [0] * 25 + ([0] * 9 + [7, 9, 10]) * 50 + [0] * 25,
        (),
        Fraction(25),
        lambda: None,
    )
    scores = ([0] * 5 + [30, 40, 50]) * 100
    cuts = tuple(range(8, len(scores), 8))
    series = bursts(scores, cuts, Fraction(25), lambda: None)
    assert len(series) == 50
    assert all(len(s) <= 5 for s in series)
    ordered = [point for s in series for point in s]
    assert ordered == sorted(set(ordered))


# @verifies REQ-GEN-017
def test_limit_and_cancellation_during_long_shot() -> None:
    scores = ([0] * 9 + [17, 19, 20]) * 500
    series = bursts(scores, (), Fraction(25), lambda: None)
    assert 0 < len(series) <= 30
    assert all(len(s) == 3 for s in series)
    calls = 0

    def cancel() -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        bursts(scores, (), Fraction(25), cancel)
