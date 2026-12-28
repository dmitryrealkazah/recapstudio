import json
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Segment
from backend.generation import voice_map
from backend.generation.speakers import _Evidence
from backend.generation.speakers_audio import Voice
from backend.generation.voice_map import _summaries, support
from backend.inference.local_api import Target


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


# @verifies REQ-FACT-013
# @verifies REQ-FACT-011
def test_context_cannot_override_dialogue_mixed_voice_or_incomplete_check() -> None:
    segments = _segments(11)
    segments[0]["text"] = "Тем временем в порту стемнело."
    segments[1]["text"] = "На берегу зажглись фонари."
    segments[2]["text"] = "Петя, он ушёл."
    segments[3]["text"] = "Куда он пошёл?"
    segments[4]["text"] = "В порт."
    segments[5]["text"] = "— Он вошёл."
    roles = dict.fromkeys((s["segmentId"] for s in segments), "story")
    roles["S6"] = "reply"
    evidence = [_Evidence([f"f{i}"]) for i in range(11)]
    evidence[7] = _Evidence()
    evidence[8].unstable = True
    evidence[9].partial.add("P002")
    mixed = Voice("", VOICE.active_ms, "Смена голоса.")
    rows = _summaries(segments, [VOICE] * 10 + [mixed], evidence, roles=roles)
    assert [r["basis"] for r in rows] == ["narrator"] * 2 + ["unknown"] * 9
    assert "диалога" in rows[4]["reason"] and "Смена голоса" in rows[-1]["reason"]
    evidence[1] = _Evidence(["f0"])
    assert all(
        r["basis"] == "unknown"
        for r in _summaries(segments, [VOICE] * 10 + [mixed], evidence, roles=roles)
    )


# @verifies REQ-FACT-012
@pytest.mark.parametrize("role", ["speech", "story", "unknown"])
def test_context_does_not_veto_direct_observation(role: str) -> None:
    rows = _summaries(
        _segments(3),
        [VOICE] * 3,
        [_Evidence(["f0"]), _Evidence(["f1"]), _seen(2)],
        roles={"S0": "story", "S1": "story", "S2": role},
    )
    assert [r["basis"] for r in rows] == ["unknown", "unknown", "direct"]
    assert rows[2]["faceId"] == rows[2]["observedFaceId"] == "P001"
    assert rows[2]["contextRole"] == role


# @verifies REQ-FACT-013
def test_competing_faces_do_not_cancel_clean_narration() -> None:
    evidence = [_Evidence([f"f{i}"]) for i in range(10)]
    evidence[4].competing = True
    rows = _summaries(
        _segments(10),
        [VOICE] * 10,
        evidence,
        roles={f"S{i}": "story" for i in range(10)},
    )
    assert rows[4]["basis"] == "unknown" and rows[4]["competing"]
    assert sum(r["basis"] == "narrator" for r in rows) == 9


# @verifies REQ-FACT-012
# @verifies REQ-FACT-010
def test_context_preserves_observations_without_confirming_outliers() -> None:
    segments = _segments(10)
    roles = {s["segmentId"]: "story" for s in segments}
    roles["S9"] = "reply"
    evidence = [_Evidence([f"f{i}"]) for i in range(8)] + [_seen(8), _Evidence()]
    rows = _summaries(segments, [VOICE] * 10, evidence, roles=roles)
    assert [r["basis"] for r in rows] == ["narrator"] * 8 + ["unknown"] * 2
    assert rows[8]["observedFaceId"] == "P001" and not rows[8]["faceId"]
    assert "противоречит" in rows[8]["reason"]
    evidence[7] = _Evidence(["f7"], competing=True)
    rows = _summaries(segments, [VOICE] * 10, evidence, roles=roles)
    assert [r["basis"] for r in rows] == ["narrator"] * 7 + ["unknown"] * 3
    assert rows[7]["competing"] and not rows[7]["faceId"]
    evidence[:7] = [_seen(i) for i in range(7)]
    rows = _summaries(segments, [VOICE] * 10, evidence, roles=roles)
    assert rows[0]["basis"] == "direct" and "противоречит" in rows[0]["reason"]
    assert [r["basis"] for r in rows] == ["direct"] * 7 + [
        "unknown",
        "direct",
        "profile",
    ]
    assert rows[9]["faceId"] == "P001"
    evidence.extend([_seen(10, "P002"), _seen(11, "P002")])
    roles.update(S10="speech", S11="speech")
    rows = _summaries(_segments(12), [VOICE] * 12, evidence, roles=roles)
    assert rows[0]["basis"] == "direct"
    assert rows[9]["basis"] == "unknown"


# @verifies REQ-FACT-013
def test_context_overlap_is_read_only() -> None:
    segments = _segments(19)
    target = Target(
        baseUrl="http://localhost:1234/v1", model="test", reasoning="off", context=12288
    )
    with patch("backend.inference.local_api.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {s["segmentId"]: "story" for s in batch}
                            )
                        },
                    }
                ]
            }
            for batch in (segments[:16], segments[16:])
        ]
        roles = voice_map._context(segments, target, Event(), Mock())
        assert len(roles) == 19
        windows = [
            json.loads(c.args[0]["messages"][1]["content"]) for c in chat.call_args_list
        ]
        assert windows[0]["segments"] == segments[:18]
        assert windows[1]["segments"] == segments[14:]
        assert windows[1]["required"] == ["S16", "S17", "S18"]
        segments[0]["text"] = "Я" * target["context"]
        with pytest.raises(ValueError, match="не помещается"):
            voice_map._context(segments, target, Event(), Mock())
        assert chat.call_count == 2


# @verifies REQ-FACT-013
@pytest.mark.parametrize(
    "content",
    [
        "{}",
        '{"S0":"story","S1":"reply"}',
        '{"S0":"story","S0":"reply"}',
        '{"S0":"narrator"}',
        '{"S0":[]}',
        "not JSON",
    ],
)
def test_reject_invalid_roles(content: str) -> None:
    with pytest.raises(ValueError, match="роли"):
        voice_map._roles(
            {"choices": [{"finish_reason": "stop", "message": {"content": content}}]},
            ["S0"],
        )


# @verifies REQ-FACT-010
# @verifies REQ-FACT-012
def test_repeated_rival_blocks_only_transfer_for_dominant_face() -> None:
    segments = _segments(13)
    evidence = [_seen(i) for i in range(8)] + [
        _seen(8, "P002"),
        _seen(9, "P003"),
        _Evidence(["f10"], partial={"P004"}),
        _Evidence(["f11"], competing=True),
        _Evidence(),
    ]
    rows = _summaries(segments, [VOICE] * 13, evidence)
    assert [r["basis"] for r in rows] == ["direct"] * 8 + ["unknown"] * 4 + ["profile"]
    assert rows[-1]["faceId"] == "P001"
    assert all(not r["faceId"] for r in rows[8:12])
    evidence[7] = _seen(0)
    assert all(
        r["basis"] == "unknown" for r in _summaries(segments, [VOICE] * 13, evidence)
    )
    evidence[7] = _seen(7)
    evidence[9] = _seen(9, "P002")
    rows = _summaries(segments, [VOICE] * 13, evidence)
    assert [r["basis"] for r in rows] == ["direct"] * 8 + ["unknown"] * 5


# @verifies REQ-FACT-010
# @verifies REQ-FACT-012
def test_multiple_repeated_outliers_do_not_erase_local_matches() -> None:
    ids = ["P001"] * 38 + ["P002"] * 2 + ["P003"] * 2
    evidence = [_seen(i, face) for i, face in enumerate(ids)] + [_Evidence()]
    rows = _summaries(_segments(43), [VOICE] * 43, evidence)
    assert [r["basis"] for r in rows] == ["direct"] * 38 + ["unknown"] * 5
    assert [r["faceId"] for r in rows] == ["P001"] * 38 + [""] * 5


# @verifies REQ-FACT-010
def test_dominant_face_blocks_other_voice_even_without_own_transfer() -> None:
    groups = [VOICE] * 3 + [Voice("B", VOICE.active_ms, "")] * 41
    evidence = [_seen(0), _seen(1), _Evidence()]
    evidence.extend(_seen(i) for i in range(3, 41))
    evidence.extend([_seen(41, "P002"), _seen(42, "P002"), _Evidence()])
    rows = _summaries(_segments(44), groups, evidence)
    assert [r["basis"] for r in rows[:3]] == ["direct", "direct", "unknown"]
    assert [r["basis"] for r in rows[3:]] == ["direct"] * 38 + ["unknown"] * 3
    assert not rows[2]["faceId"] and not rows[-1]["faceId"]


# @verifies REQ-FACT-010
def test_repeated_outliers_are_not_a_second_profile() -> None:
    groups = [VOICE] * 3 + [Voice("B", VOICE.active_ms, "")] * 10
    first = [_seen(0), _seen(1), _Evidence(), _seen(3), _seen(4)]
    for rest in (
        [_Evidence([f"f{i}"]) for i in range(5, 13)],
        [_seen(i, "P002") for i in range(5, 13)],
    ):
        rows = _summaries(_segments(13), groups, first + rest)
        assert rows[2]["basis"] == "profile" and rows[2]["faceId"] == "P001"
        assert all(r["basis"] == "unknown" for r in rows[3:5])


# @verifies REQ-FACT-013
# @verifies REQ-CAST-011
@pytest.mark.parametrize("contextual", [False, True])
def test_large_narrative_group_does_not_confirm_faces_or_pairs(
    contextual: bool,
) -> None:
    roles = {f"S{i}": "story" for i in range(67)} if contextual else None
    if roles is not None:
        roles["S66"] = "reply"
    evidence = [_Evidence([f"f{i}"]) for i in range(60)]
    evidence.extend(_seen(i) for i in range(60, 66))
    for split in (False, True):
        if split:
            evidence[-2:] = [_seen(64, "P002"), _seen(65, "P002")]
        rows = _summaries(
            _segments(67), [VOICE] * 67, evidence + [_Evidence()], roles=roles
        )
        assert [r["basis"] for r in rows] == ["narrator"] * 60 + ["unknown"] * 7
        assert all(not r["faceId"] and not r["name"] for r in rows)
        faces = {
            i: [{"id": next(iter(item.moving))}]
            for i, item in enumerate(evidence)
            if item.moving
        }
        pairs = [{"id": "P002", "targetId": "P001"}]
        assert support(rows, pairs, faces) == pairs


# @verifies REQ-FACT-013
def test_compound_addresses_do_not_confirm_or_receive_narration() -> None:
    segments = _segments(4)
    segments[0]["text"] = "Он уходит, Анна Ивановна."
    segments[1]["text"] = "Она вернулась, Иван Петрович."
    segments[2]["text"] = "Она узнала, что он ушёл."
    segments[3]["text"] = "Он ушёл, когда стемнело."
    evidence = [_Evidence([f"f{i}"]) for i in range(4)]
    rows = _summaries(segments[:3], [VOICE] * 3, evidence[:3])
    assert all(r["basis"] == "unknown" for r in rows)
    rows = _summaries(segments, [VOICE] * 4, evidence)
    assert [r["basis"] for r in rows] == ["unknown", "unknown", "narrator", "narrator"]


# @verifies REQ-FACT-013
def test_compound_subjects_but_not_addresses_confirm_narration() -> None:
    segments = _segments(5)
    for segment, text in zip(
        segments,
        [
            "Он уходит, Маша.",
            "Она возвращается, Петя.",
            "Брат и Анна отправились домой.",
            "Её сестра была врачом.",
            "Его брат ушёл, мама.",
        ],
        strict=True,
    ):
        segment["text"] = text
    evidence = [_Evidence([f"f{i}"]) for i in range(5)]
    rows = _summaries(segments[:3], [VOICE] * 3, evidence[:3])
    assert all(r["basis"] == "unknown" for r in rows)
    rows = _summaries(segments, [VOICE] * 5, evidence)
    assert [r["basis"] for r in rows] == [
        "unknown",
        "unknown",
        "narrator",
        "narrator",
        "unknown",
    ]


# @verifies REQ-FACT-010
# @verifies REQ-FACT-012
def test_other_voice_blocks_transfer_only_when_independent() -> None:
    groups = [VOICE] * 3 + [Voice("B", VOICE.active_ms, "")] * 3
    evidence = [_seen(0), _seen(1), _Evidence(), _seen(3), _seen(3), _Evidence()]
    rows = _summaries(_segments(6), groups, evidence)
    assert rows[2]["basis"] == "profile" and rows[5]["basis"] == "unknown"
    evidence[4] = _seen(4)
    rows = _summaries(_segments(6), groups, evidence)
    assert [r["basis"] for r in rows] == ["direct", "direct", "unknown"] * 2
    evidence[4] = _Evidence(["f4"], partial={"P002"})
    assert _summaries(_segments(6), groups, evidence)[3]["basis"] == "direct"


# @verifies REQ-FACT-013
# @verifies REQ-FACT-010
def test_narrative_dominance_rejects_spurious_profile_and_dialogue() -> None:
    segments = _segments(16)
    for segment in segments[:8]:
        segment["text"] = "И Вера уходит домой."
    for i, text in enumerate(
        [
            "Вера, иди сюда.",
            "Он ушёл?",
            "Она ждёт тебя.",
            "— Он идёт.",
            "Он ушёл, знаешь.",
        ],
        start=10,
    ):
        segments[i]["text"] = text
    evidence = [_Evidence([f"f{i}"]) for i in range(15)] + [_Evidence()]
    evidence[8:10] = [_seen(8), _seen(9)]
    rows = _summaries(segments, [VOICE] * 16, evidence)
    assert [r["basis"] for r in rows] == ["narrator"] * 8 + ["unknown"] * 8
    assert all(not r["faceId"] and not r["name"] for r in rows)
    evidence[0] = _Evidence(["f1"])
    rows = _summaries(segments, [VOICE] * 16, evidence)
    assert not any(r["basis"] in ("narrator", "profile") for r in rows)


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
