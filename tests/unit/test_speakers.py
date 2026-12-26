import numpy as np

from backend.contracts.generation import Segment
from backend.generation.speakers import _Evidence, _summaries, _track
from backend.generation.speakers_audio import Vector, Voice, _cluster, _features


# @verifies REQ-FACT-006
def test_pitch_groups_ignore_level_and_reject_noise_and_mixture() -> None:
    t = np.arange(16000) / 16000
    low = 5000 * np.sin(2 * np.pi * 145 * t)
    high = 5000 * np.sin(2 * np.pi * 235 * t)
    centres: list[tuple[Vector, int]] = []
    for samples, expected in [(low, "v1"), (high, "v2"), (low * 0.3, "v1")]:
        vector, active, _ = _features(samples)
        assert vector is not None and 500 in active
        assert _cluster(centres, vector) == expected
    for samples in (
        low + high,
        np.r_[low, high],
        np.random.default_rng(42).normal(0, 1000, len(t)),
        low * 0,
    ):
        vector, active, reason = _features(samples)
        assert vector is None and not active and reason
    _, active, _ = _features(np.r_[low, low * 0, low])
    assert 500 in active and 1500 not in active and 2500 in active


# @verifies REQ-FACT-006
def test_sustained_pitch_step_rejects_candidate_but_glide_keeps_voice() -> None:
    t = np.arange(16000) / 16000
    low, high = (5000 * np.sin(2 * np.pi * f * t) for f in (145, 200))
    centres: list[tuple[Vector, int]] = []
    for samples, expected in [(low, "v1"), (high, "v2")]:
        vector, _, _ = _features(samples)
        assert vector is not None and _cluster(centres, vector) == expected

    for samples in (np.r_[low, high], np.r_[high, low]):
        vector, active, reason = _features(samples)
        assert vector is None and not active and reason
        segment = Segment(segmentId="s1", startMs=0, endMs=2000, text="Да. Нет.")
        evidence = _Evidence(frames=["f12"], moving={"p1": "Анна"})
        (row,) = _summaries([segment], [Voice("", active, reason)], [evidence])
        assert row["status"] == "unknown" and not row["name"]

    # Та же высота в начале и конце, но плавная интонация без скачка.
    glide = 5000 * np.sin(2 * np.pi * (145 * t + 55 * t**2 / 2))
    vector, active, _ = _features(glide)
    assert vector is not None and 500 in active


# @verifies REQ-FACT-006
def test_compensate_head_motion_and_reject_cut() -> None:
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, (128, 128), dtype=np.uint8)
    face = {"box": [0.25, 0.25, 0.5, 0.5]}
    moved = np.roll(image, (3, 5), axis=(0, 1))
    assert _track({0: image, 1: moved}, 0, [0, 1], face) == {1: False}
    moved[78:86, 56:80] = 0
    assert _track({0: image, 1: moved}, 0, [0, 1], face) == {1: True}
    # Даже если лицо снова совпало, через смену плана трек не продолжается.
    assert not _track(
        {0: image, 1: np.flipud(image), 2: moved, 3: image}, 0, [0, 1, 2, 3], face
    )


# @verifies REQ-FACT-006
def test_offscreen_past_tense_and_partial_motion() -> None:
    texts = [
        "Девушка решила уйти.",
        "Она не вернулась домой.",
        "Илья отправился на поиски.",
        "Он сказал тебе об этом?",
        "Я отправился домой.",
        "Она ждёт автобус.",
        "Он вернулся домой.",
    ]
    segments = [
        Segment(segmentId=f"s{i}", startMs=i * 1000, endMs=(i + 1) * 1000, text=text)
        for i, text in enumerate(texts)
    ]
    groups = [Voice("v1", frozenset(), "")] * len(texts)
    evidence = [_Evidence() for _ in texts]
    evidence[-1].partial.add("p2")
    rows = _summaries(segments, groups, evidence)
    assert [r["status"] for r in rows] == ["narrator"] * 3 + ["unknown"] * 4
    evidence[-1].moving["p1"] = "Анна"
    assert all(r["status"] == "unknown" for r in _summaries(segments, groups, evidence))


# @verifies REQ-FACT-006
def test_narrator_needs_repeated_cues_and_conflicting_faces_remain_unknown() -> None:
    segments = [
        Segment(segmentId=f"s{i}", startMs=i * 2000, endMs=i * 2000 + 1000, text=text)
        for i, text in enumerate(
            ["Тем временем он ушёл.", "Позже он вернулся.", "Спустя год.", "Привет!"]
        )
    ]
    groups = [Voice("v1", frozenset(), "")] * 4
    evidence = [_Evidence() for _ in segments]
    assert [s["status"] for s in _summaries(segments, groups, evidence)] == [
        "narrator",
        "narrator",
        "narrator",
        "unknown",
    ]
    groups[0] = Voice("v2", frozenset(), "")
    assert all(s["status"] == "unknown" for s in _summaries(segments, groups, evidence))
    evidence[1].moving["p1"] = "Анна"
    evidence[2].moving["p2"] = "Роман"
    for item in _summaries(segments, groups, evidence):
        assert item["status"] == "unknown" and not item["name"]
