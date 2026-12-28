import pytest

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.dialogue import Json
from backend.generation.fact_roles import Sources
from backend.generation.facts import _ground, differences, relevant
from backend.generation.relations import check_relation, matches_relation, relation_fact


def _relation(text: str, *, duplicate: bool = False, direct: bool = True) -> Json:
    seg = Segment(segmentId="s", startMs=20, endMs=45, text=text)
    speech = Transcript(
        transcriptId="t",
        streamIndex=0,
        segments=[seg],
        title="",
        revision="r",
        bundleId="b",
    )
    story = Dialogue(transcriptId="t", dialogueId="d", events=[], lines=[])
    people = [
        {"id": "P1", "name": "Игорь"},
        {"id": "P2", "name": "Виктор"},
        {"id": "P3", "name": "Лена"},
    ]
    if duplicate:
        people.append({"id": "P4", "name": "Лена"})
    voices = {"speakers": [dict(seg, basis="direct", faceId="P1", frameIds=["f0"])]}
    sources = Sources(story, speech, voices if direct else None, {0: people}, None)
    return relation_fact(sources, "s") or {}


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    "text",
    [
        "Виктор — отец Лены?",
        "Я не знаю, что Виктор — отец Лены.",
        "Ольга сказала: «Я знаю, что Виктор — отец Лены».",
        "Лена — мать Лены.",
        "Я знаю, что он — отец Лены.",
    ],
)
def test_ambiguous_relationship_is_only_a_quote(text: str) -> None:
    fact = _relation(text)
    assert fact["text"] == text and fact["kind"] == "uncertain"
    assert not fact["knowledge"] and "relation" not in fact


# @verifies REQ-FACT-001
def test_kinship_does_not_identify_a_face_or_a_namesake() -> None:
    assert "relation" not in _relation("Я отец Лены.", direct=False)
    assert "relation" not in _relation("Я отец Лены.", duplicate=True)
    assert not _relation("Мой отец болен.")
    quote = "Я узнал, что Лена — сестра Виктора."
    fact = _relation(quote, direct=False)
    assert fact["relation"] == {
        "fromId": "P3",
        "toId": "P2",
        "predicate": "сестра",
        "negated": False,
        "holderId": "",
        "status": "knowledge",
    }
    assert not fact["knowledge"] and fact["kind"] == "uncertain"
    check_relation(fact, quote)
    fact["relation"]["holderId"] = "P2"
    with pytest.raises(ValueError):
        check_relation(fact, quote)


# @verifies REQ-FACT-001
@pytest.mark.parametrize("field", ["toId", "characterId", "quote", "segmentId"])
def test_relation_target_needs_its_original_phrase_binding(field: str) -> None:
    text = "Я отец Лены."
    fact = _relation(text)
    assert fact["relationTarget"] == {
        "characterId": "P3",
        "basis": "phrase",
        "segmentId": "s",
        "quote": "Лены",
    }
    check_relation(fact, text)
    target = fact["relation"] if field == "toId" else fact["relationTarget"]
    target[field] = "P2" if field != "quote" else "Елены"
    with pytest.raises(ValueError):
        check_relation(fact, text)


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    ("state", "change", "kind"),
    [
        ("знаю", "узнал", "knowledge"),
        ("подозреваю", "заподозрил", "suspicion"),
    ],
)
def test_state_does_not_prove_a_transition(state: str, change: str, kind: str) -> None:
    text = f"Игорь {change}, что Виктор — отец Лены."
    row: Json = {
        "claim": text,
        "text": text,
        "kind": kind,
        "roles": {"actor": "Игорь", "speaker": "", "addressee": ""},
    }
    assert not matches_relation(row, _relation(f"Я {state}, что Виктор — отец Лены."))
    assert matches_relation(row, _relation(f"Я {change}, что Виктор — отец Лены."))


# @verifies REQ-FACT-002
@pytest.mark.parametrize("source", ["", "всё ещё ", "по-прежнему "])
@pytest.mark.parametrize("continuation", ["", "всё ещё ", "по-прежнему "])
def test_continued_belief_requires_explicit_evidence(
    source: str, continuation: str
) -> None:
    fact = _relation(f"Я {source}верю, что Виктор — отец Лены.")
    text = f"Игорь {continuation}верит, что Виктор — отец Лены."
    claim: Json = {
        "claim": text,
        "text": text,
        "kind": "belief",
        "roles": {"actor": "Игорь", "speaker": "", "addressee": ""},
    }
    assert matches_relation(claim, fact) == (not continuation or bool(source))


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    "claim",
    [
        "Игорь знает, что Лена — отец Виктора.",
        "Игорь знает, что Виктор не отец Лены.",
        "Игорь знает, что Виктор — брат Лены.",
        "Ольга знает, что Виктор — отец Лены.",
        "Игорь подозревает, что Виктор — отец Лены.",
    ],
)
def test_comparison_does_not_confirm_changed_relation_or_holder(claim: str) -> None:
    fact = _relation("Я узнал, что Виктор — отец Лены.")
    row: Json = {
        "claim": claim,
        "text": claim,
        "kind": "knowledge",
        "roles": {"actor": "Игорь", "speaker": "", "addressee": ""},
    }
    assert not matches_relation(row, fact)
    row["claim"] = "Игорь знает, что Виктор — отец Лены."
    assert not matches_relation(row, fact)
    row["text"] = row["claim"]
    assert matches_relation(row, fact)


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
