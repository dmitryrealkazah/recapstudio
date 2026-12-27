import pytest

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.dialogue import Json
from backend.generation.fact_roles import Sources
from backend.generation.facts import _ground, differences, relevant


# @verifies REQ-FACT-001
# @verifies REQ-FACT-006
@pytest.mark.parametrize(
    "name,quote,expected",
    [
        ("", "Меня зовут Алла.", "P001"),
        ("", "Это Алла.", ""),
        ("Ира", "Меня зовут Алла.", ""),
    ],
)
def test_unnamed_group_needs_self_identification_not_a_mention(
    name: str,
    quote: str,
    expected: str,
) -> None:
    first = Segment(segmentId="s1", startMs=0, endMs=10, text=quote)
    second = Segment(segmentId="s2", startMs=12, endMs=20, text="Оля, Алла уехала.")
    speech = Transcript(
        transcriptId="t",
        streamIndex=0,
        segments=[first, second],
        title="",
        revision="r",
        bundleId="b",
    )
    story = Dialogue(transcriptId="t", dialogueId="d", events=[], lines=[])
    voices = {
        "speakers": [
            dict(first, basis="direct", faceId="P001", frameIds=["f0"]),
            dict(second, basis="unknown", faceId="", frameIds=[]),
        ]
    }
    sources = Sources(
        story,
        speech,
        voices,
        {0: [{"id": "P001", "name": name}, {"id": "P002", "name": "Оля"}]},
        None,
    )
    fact: Json = {
        "segmentIds": ["s1", "s2"],
        "eventIds": [],
        "endMs": 20,
        "kind": "fact",
        "knownBy": [],
        "roles": {
            "speaker": "Оля",
            "actor": "Алла",
            "subject": "Оля",
            "addressee": "Оля",
        },
    }
    sources.bind(
        fact,
        {
            "speaker": "s2",
            "subject": "s2",
            "actor": "s2",
            "addressee": "s2",
            "time": "",
            "certainty": "reported",
        },
    )
    assert fact["participants"]["actor"]["characterId"] == expected
    assert fact["participants"]["addressee"]["characterId"] == "P002"
    assert not fact["participants"]["subject"]["characterId"]
    assert not fact["roles"]["speaker"] and not fact["roles"]["subject"]
    assert fact["kind"] != "fact"


# @verifies REQ-FACT-001
@pytest.mark.parametrize("unknown", ["v20", "speaker_09", "SpEaKeR_010"])
def test_known_voice_in_text_cannot_mask_unissued_id_in_role(unknown: str) -> None:
    with pytest.raises(ValueError, match="неизвестная метка голоса"):
        _ground(
            {"text": "Говорит v2.", "roles": {"state": unknown}, "knownBy": []},
            "Жду внуков.",
            set(),
            {"v2", "speaker_01"},
        )


# @verifies REQ-FACT-001
def test_speaker_words_and_longer_tokens_are_not_voice_labels() -> None:
    quote = "speaker loudspeaker_00 speaker_00a speaker_name"
    row = {"text": quote, "roles": {"state": quote}, "knownBy": ["speaker"]}
    _ground(row, quote, set(), set())
    assert row == {"text": quote, "roles": {"state": quote}, "knownBy": ["speaker"]}


# @verifies REQ-FACT-001
def test_revelation_is_available_only_after_last_source() -> None:
    suspicion = {"kind": "suspicion", "startMs": 1, "endMs": 3}
    proof = {"kind": "knowledge", "startMs": 2, "endMs": 9}
    memory = {"facts": [suspicion, proof]}
    assert relevant(memory, 5, 8) == [suspicion]
    assert relevant(memory, 5, 9) == [suspicion, proof]
    assert relevant(memory, 1, 2) == []


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    "actor, action",
    [
        ("", "спросить"),
        ("неизвестный", "спросить"),
        ("Саша", "спросить"),
        ("Александр Петров", "спросить"),
        ("директор", "спросить"),
        ("Мария", "ответить"),
        ("Мария", ""),
    ],
)
def test_inconclusive_comparison(actor: str, action: str) -> None:
    expected = {"action": "спросить", "actor": "Александр", "subject": "Мария"}
    assert differences(expected, {"action": action, "actor": actor}) == []


# @verifies REQ-FACT-002
def test_speaker_can_act_under_a_different_form_of_the_same_name() -> None:
    evidence = {"speaker": "Саша", "actor": "Александр", "action": "звонить"}
    claim = {**evidence, "actor": "Саша"}
    assert differences(evidence, claim) == []
    assert differences(claim, evidence) == []


# @verifies REQ-FACT-002
def test_addressee_mistaken_for_the_subject() -> None:
    evidence = {"subject": "Лена", "addressee": "Катя", "action": "беременность"}
    claim = {"subject": "Катя", "action": "беременность"}
    assert differences(evidence, claim) == [
        {"role": "subject", "expected": "Лена", "actual": "Катя"}
    ]


# @verifies REQ-FACT-002
def test_state_and_swapped_roles_are_compared_independently() -> None:
    expected = {
        "actor": "Пётр",
        "subject": "Иван",
        "action": "Обсудить",
        "state": "знает",
    }
    claim = {
        "actor": "Иван",
        "subject": "Петр",
        "action": "обсудить",
        "state": "не знает",
    }
    assert differences(expected, claim) == [
        {"role": "actor", "expected": "Пётр", "actual": "Иван"},
        {"role": "subject", "expected": "Иван", "actual": "Петр"},
        {"role": "state", "expected": "знает", "actual": "не знает"},
    ]
    assert differences(expected, {**expected, "state": "осведомлён"}) == []
