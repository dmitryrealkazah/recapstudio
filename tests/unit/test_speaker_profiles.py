from fractions import Fraction
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.contracts.generation import Segment
from backend.generation.speaker_profiles import bindings, inspect, summaries
from backend.generation.speakers import _Evidence, _mouth
from backend.generation.speakers_audio import Voice

ACTIVE = frozenset(range(0, 1000, 20))
VOICE = Voice("v1", ACTIVE, "")
SEGMENTS = [
    Segment(segmentId=f"s{i}", startMs=i * 1000, endMs=(i + 1) * 1000, text="Да.")
    for i in range(4)
]


# @verifies REQ-FACT-010
def test_rejected_speech_skips_decode_but_keeps_progress_and_cancellation() -> None:
    video = Mock(pts=tuple(range(100)))
    video.film.source.fps = 25
    video.film.source.time_base = Fraction(1, 25)
    faces = {12: [{"id": "a"}], 37: [{"id": "b"}]}
    rejected = [Voice("", ACTIVE, "Возможна смена голоса.")] * len(SEGMENTS)
    advance = Mock()
    with patch("backend.generation.speakers.decode") as decode:
        evidence = inspect(video, faces, SEGMENTS, rejected, Mock(), advance)
        assert advance.call_count == len(faces)
        rows = summaries(SEGMENTS, rejected, evidence)
        assert len(rows) == len(SEGMENTS)
        assert all(
            not row["frameIds"] and row["reason"] == rejected[0].reason for row in rows
        )
        advance.reset_mock()
        check = Mock(side_effect=[None, InterruptedError()])
        with pytest.raises(InterruptedError):
            inspect(video, faces, SEGMENTS, rejected, check, advance)
        advance.assert_called_once_with()
        decode.assert_not_called()


# @verifies REQ-FACT-006
def test_rejected_phrase_does_not_count_toward_narration() -> None:
    segments: list[Segment] = [
        {**s, "text": "Тем временем он ушёл."} for s in SEGMENTS[:3]
    ]
    evidence = [_Evidence() for _ in segments]
    groups = [VOICE, VOICE, Voice("v1", frozenset({20}), "Недостаточно речи.")]
    assert all(
        row["status"] == "unknown" for row in summaries(segments, groups, evidence)
    )
    assert all(
        row["status"] == "narrator"
        for row in summaries(segments, [VOICE] * 3, evidence)
    )


# @verifies REQ-FACT-006
def test_narrow_opening_not_cheek_or_general_brightness() -> None:
    first = np.full((100, 100), 100, dtype=np.uint8)
    second = first.copy()
    second[73:76, 33:66] = 50
    assert not _mouth(first, second)
    assert _mouth(first, second, profiles=True)
    assert not _mouth(first, np.roll(second, 20, axis=1), profiles=True)
    assert not _mouth(first, first + 10, profiles=True)


# @verifies REQ-FACT-010
def test_independent_sources_only_and_no_majority_vote() -> None:
    groups = [VOICE] * 4
    items = [
        _Evidence(frames=["f1", "f2"], moving={"a": "Анна"}, unstable=True),
        _Evidence(frames=["f3"]),
        _Evidence(),
        _Evidence(partial={"b"}),
    ]
    assert bindings(SEGMENTS, groups, items) == ({0: "a"}, {})
    items[1].moving["a"] = "Анна"
    overlap = [SEGMENTS[0], SEGMENTS[0], *SEGMENTS[2:]]
    assert bindings(overlap, groups, items)[1] == {}
    assert bindings(SEGMENTS, groups, items) == ({0: "a", 1: "a"}, {2: "a"})
    items[3].moving["b"] = "Борис"
    assert bindings(SEGMENTS, groups, items) == ({}, {})
    assert all(r["status"] == "unknown" for r in summaries(SEGMENTS, groups, items))


# @verifies REQ-FACT-006
# @verifies REQ-FACT-010
def test_short_clean_audio_not_mixture_or_competition() -> None:
    active = frozenset(range(0, 400, 20))
    short = Voice("", active, "Короткая речь.", short_speech=True)
    groups = [
        short,
        Voice("", active, "Возможна смена голоса или помехи."),
        short,
        Voice("", frozenset({20}), short.reason, short_speech=True),
    ]
    items = [_Evidence(moving={"a": "Анна"}) for _ in groups]
    items[2].competing = True
    assert bindings(SEGMENTS, groups, items) == ({0: "a"}, {})
    rows = summaries(SEGMENTS, groups, items)
    assert [r["name"] for r in rows] == ["Анна", "", "", ""]
    assert "губ" in rows[0]["reason"] and "помехи" in rows[1]["reason"]
    assert "разных лиц" in rows[2]["reason"]
    items[0].moving["b"] = "Борис"
    assert bindings(SEGMENTS, groups, items) == ({}, {})


# @verifies REQ-FACT-010
def test_reason_alone_does_not_authorize_filtered_speech() -> None:
    filtered = Voice(
        "", frozenset(range(0, 400, 20)), "Слишком мало речи для WeSpeaker."
    )
    items = [_Evidence(moving={"a": "Анна"})]
    assert bindings(SEGMENTS[:1], [filtered], items) == ({}, {})
    (row,) = summaries(SEGMENTS[:1], [filtered], items)
    assert row["status"] == "unknown" and not row["name"]


# @verifies REQ-FACT-010
def test_unnamed_face_available_for_names_without_inventing_name() -> None:
    items = [
        _Evidence(moving={"a": ""}),
        _Evidence(moving={"a": ""}),
        _Evidence(),
        _Evidence(),
    ]
    groups = [VOICE, VOICE, VOICE, Voice("v2", ACTIVE, "")]
    assert bindings(SEGMENTS, groups, items) == ({0: "a", 1: "a"}, {2: "a"})
    assert all(r["status"] == "unknown" for r in summaries(SEGMENTS, groups, items))
