import json
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.cast import name_model, names, store
from backend.contracts.generation import Segment


# @verifies REQ-CAST-009
@pytest.mark.parametrize(
    "text, expected",
    [
        ("Алла её зовут.", "Алла"),
        ("Его зовут Илья!", "Илья"),
        ("Ее зовут Анна-Мария.", "Анна-Мария"),
        ("Как её зовут", None),
        ("Её зовут Алла?", None),
        ("«Алла её зовут»", None),
        ("Я Алла.", None),
        ("Алла, ты здесь?", None),
        ("Алла её зовут, а я Вера.", None),
    ],
)
def test_only_explicit_third_person(text: str, expected: str | None) -> None:
    assert name_model.mentioned_name(text) == expected
    if expected:
        assert expected in text
        assert not any(
            name_model.literal(text, expected, kind) for kind in ("self", "address")
        )


# @verifies REQ-CAST-010
# @verifies REQ-CAST-011
def test_exclusion_outside_pair_revokes_voice_but_not_visual_match() -> None:
    cast = store._Cast(Path("catalog"), b"")
    cast.groups = {p: store._Group(p) for p in ("P001", "P002", "P003")}
    cast.groups["P001"].name = "Автоматическое"
    pair = {"id": "P001", "targetId": "P002"}
    cast.suggestions = [dict(pair, voiceSupport=True)]
    cast.dialogues = {
        "voiceModel": "tracks",
        "transcriptId": "t",
        "speakers": [{"faceId": "P001", "basis": "profile"}],
    }
    cast.apply({"action": "exclude", "id": "P003", "excluded": True})
    assert cast.dialogues is None and not cast.groups["P001"].name
    assert cast.suggestions == [pair]


# @verifies REQ-CAST-009
def test_dialogue_prompt_separates_hints_from_speakers() -> None:
    dialogue = [
        {
            "segmentId": "s1",
            "voice": "a",
            "faceId": "P001",
            "basis": "profile",
            "name": "Старое",
        },
        {"segmentId": "s2", "voice": "b", "faceId": "P002", "basis": "direct"},
    ]
    with patch.object(name_model, "_reply", return_value={"rows": []}) as reply:
        name_model.verify(
            Mock(), Event(), {"s1": "Я Вера.", "s2": "Привет!"}, [], [], dialogue
        )
    system, content = reply.call_args.args[2:4]
    assert "profile" in system and "адресата" in system and "третье лицо" in system
    data = json.loads(content[0]["text"])
    assert "Старое" not in str(data)
    assert [r["basis"] for r in data["dialogue"]] == ["profile", "direct"]
    assert data["dialogue"][1] == dialogue[1]


# @verifies REQ-CAST-007
@pytest.mark.parametrize("transfer", [0, 1, 2, None])
def test_transfer_cannot_supply_either_role_or_reply(transfer: int | None) -> None:
    segments = [
        Segment(segmentId=str(i), text=text, startMs=t, endMs=t + 1000)
        for i, (t, text) in enumerate(
            [(0, "Я Вера."), (9000, "Вера, ты здесь?"), (10000, "Да.")]
        )
    ]
    speaking = {0: "P001", 1: "P002", 2: "P001"}
    hints = {} if transfer is None else {transfer: speaking.pop(transfer)}
    frames = {"a": (0, {"P001": "a"}), "b": (1, {"P002": "b"}), "c": (2, {"P001": "c"})}
    claims = []
    for i, row in enumerate(
        [
            {"kind": "self", "speaker": "P001", "addressee": "", "frameId": "a"},
            {"kind": "address", "speaker": "P002", "addressee": "P001", "frameId": "c"},
        ]
    ):
        claim = names._evidence(
            dict(row, name="Вера"), segments, i, frames, speaking, hints
        )
        assert claim
        claims.append(claim)
    independent = Mock(return_value=True)
    result = names._resolve({"P001", "P002"}, claims, segments, independent)
    assert result["P001"]["name"] == ("Вера" if transfer is None else "")
    assert independent.called == (transfer is None)
