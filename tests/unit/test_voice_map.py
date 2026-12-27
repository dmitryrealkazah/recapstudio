from backend.contracts.generation import Segment
from backend.generation.speakers import _Evidence
from backend.generation.speakers_audio import Voice
from backend.generation.voice_map import _summaries, support


def _segments(count: int) -> list[Segment]:
    return [
        Segment(
            segmentId=f"S{i}", startMs=i * 2000, endMs=i * 2000 + 900, text="Он вошёл."
        )
        for i in range(count)
    ]


def _seen(i: int, face: str = "P001") -> _Evidence:
    return _Evidence([f"f{i}"], {face: ""})


VOICE = Voice("A", frozenset(range(0, 900, 20)), "")


# @verifies REQ-FACT-010
# @verifies REQ-FACT-012
def test_suspect_timing_cannot_seed_or_receive_profile() -> None:
    segments = _segments(5)
    segments[0] = Segment(
        segmentId="s167",
        startMs=0,
        endMs=1000,
        text="Оле вру, что я свободен, а с Аллой продолжаю встречаться.",
    )
    segments[3]["text"] = segments[0]["text"]
    evidence = [_seen(0), _seen(1), _Evidence(), _Evidence(), _Evidence()]
    rows = _summaries(segments, [VOICE] * 5, evidence)
    assert segments[0].items() <= rows[0].items()
    assert "границы расшифровки" in rows[0]["reason"]
    assert "observedFaceId" not in rows[0] and not rows[0]["faceId"]
    assert rows[2]["basis"] == "unknown"
    evidence[2] = _seen(2)
    rows = _summaries(segments, [VOICE] * 5, evidence)
    assert [row["basis"] for row in rows] == [
        "unknown",
        "direct",
        "direct",
        "unknown",
        "profile",
    ]
    assert not rows[3]["faceId"] and rows[4]["faceId"] == "P001"


# @verifies REQ-FACT-011
def test_experimental_tempo_thresholds_for_local_speech() -> None:
    segments = _segments(3)
    for segment, count, duration in zip(
        segments, (11, 12, 12), (500, 1200, 1199), strict=True
    ):
        segment["text"] = "Ё" * count
        segment["endMs"] = segment["startMs"] + duration
    local = Voice("", VOICE.active_ms, "", local_speech=True)
    rows = _summaries(segments, [local] * 3, [_seen(i) for i in range(3)])
    assert [row["basis"] for row in rows] == ["direct", "direct", "unknown"]


# @verifies REQ-FACT-013
def test_suspect_timing_neither_confirms_nor_receives_narration() -> None:
    segments = _segments(3)
    segments[0]["text"] = "Тем временем героиня отправилась на поиски приключений."
    evidence = [_Evidence(["f0"]), _Evidence(["f1"]), _Evidence()]
    rows = _summaries(segments, [VOICE] * 3, evidence)
    assert all(row["status"] == "unknown" for row in rows)
    evidence[2] = _Evidence(["f2"])
    rows = _summaries(segments, [VOICE] * 3, evidence)
    assert [row["status"] for row in rows] == ["unknown", "narrator", "narrator"]


# @verifies REQ-FACT-010
# @verifies REQ-FACT-012
def test_local_speech_binds_only_the_visible_speaker() -> None:
    local = Voice(
        "", VOICE.active_ms, "Неоднозначное сходство голосов.", local_speech=True
    )
    evidence = [_seen(0), _seen(1), _Evidence(), _Evidence(["f3"]), _Evidence(["f4"])]
    rows = _summaries(_segments(5), [local] * 5, evidence)
    assert all(not row["voice"] for row in rows)
    for row in rows[:2]:
        assert row["basis"] == "direct" and row["status"] == "candidate"
        assert row["faceId"] == "P001"
        assert "губ" in row["reason"] and "профилем фильма" in row["reason"]
    # @verifies REQ-FACT-013
    assert all(row["basis"] == "unknown" and not row["faceId"] for row in rows[2:])


# @verifies REQ-FACT-011
# @verifies REQ-FACT-012
def test_local_check_does_not_override_conflicts() -> None:
    local = Voice("", VOICE.active_ms, "", local_speech=True)
    mixed = Voice("", VOICE.active_ms, "Возможно наложение или смена голосов.")
    silent = Voice("", frozenset(), "", local_speech=True)
    evidence = [_seen(i) for i in range(6)]
    evidence[0].competing = True
    evidence[1].moving["P002"] = ""
    evidence[2].unstable = True
    evidence[3].partial.add("P002")
    rows = _summaries(_segments(6), [local] * 4 + [mixed, silent], evidence)
    assert all(row["status"] == "unknown" and not row["faceId"] for row in rows)
    assert rows[4]["reason"] == mixed.reason


# @verifies REQ-FACT-010
# @verifies REQ-FACT-012
def test_independent_observations_only() -> None:
    segments = _segments(4)
    evidence = [_seen(0), _seen(0), _Evidence(), _Evidence(unstable=True)]
    rows = _summaries(segments, [VOICE] * 4, evidence)
    assert [r["basis"] for r in rows] == ["direct", "direct", "unknown", "unknown"]
    assert rows[0]["status"] == "candidate" and rows[0]["faceId"] == "P001"
    evidence[1] = _seen(1)
    assert _summaries(segments, [VOICE] * 4, evidence)[2]["basis"] == "profile"
    segments[1]["startMs"] = 800
    assert _summaries(segments, [VOICE] * 4, evidence)[2]["basis"] == "unknown"
    evidence[1].competing = True
    assert all(
        r["status"] == "unknown" for r in _summaries(segments, [VOICE] * 4, evidence)
    )


# @verifies REQ-FACT-013
def test_narrator_requires_separately_checked_fragments() -> None:
    segments = _segments(5)
    segments[2]["text"] = "Ты где?"
    evidence = [
        _Evidence(["f1"]),
        _Evidence(["f1"]),
        _Evidence(["f3"]),
        _Evidence(),
        _Evidence(["f4"], unstable=True),
    ]
    assert not any(
        r["basis"] == "narrator" for r in _summaries(segments, [VOICE] * 5, evidence)
    )
    evidence[1] = _Evidence(["f2"])
    rows = _summaries(segments, [VOICE] * 5, evidence)
    assert [r["basis"] for r in rows] == [
        "narrator",
        "narrator",
        "unknown",
        "unknown",
        "unknown",
    ]
    evidence[3] = _seen(4)
    assert _summaries(segments, [VOICE] * 5, evidence)[0]["basis"] == "unknown"


# @verifies REQ-CAST-011
# @verifies REQ-FACT-010
def test_mixed_voice_only_supports_manual_pair() -> None:
    segments = _segments(5)
    evidence = [_seen(0), _seen(1), _seen(2, "P002"), _seen(3, "P002"), _Evidence()]
    faces = {
        i: [{"id": next(iter(item.moving))}] for i, item in enumerate(evidence[:4])
    }
    pairs = [{"id": "P002", "targetId": "P001"}]
    rows = _summaries(segments, [VOICE] * 5, evidence)
    assert all(
        r["status"] == "unknown" and not r["faceId"] and not r["name"] for r in rows
    )
    assert support(rows, pairs, faces) == [dict(pairs[0], voiceSupport=True)]
    assert "voiceSupport" not in pairs[0]
    assert support([*rows[:3], dict(rows[3], basis="profile")], pairs, faces) == pairs
    assert support(rows, pairs, {**faces, 8: faces[0] + faces[2]}) == pairs
    evidence[4] = _seen(4, "P003")
    faces[4] = [{"id": "P003"}]
    assert support(_summaries(segments, [VOICE] * 5, evidence), pairs, faces) == pairs
    other = Voice("B", VOICE.active_ms, "")
    evidence[4] = _seen(0)
    assert (
        support(_summaries(segments, [VOICE] * 4 + [other], evidence), pairs, faces)
        == pairs
    )
