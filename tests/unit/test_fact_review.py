from unittest.mock import Mock

import pytest

from backend.generation.dialogue import Json
from backend.generation.fact_review import _compare, _extract, _match, _sentences
from backend.inference.server import ContextOverflow


# @verifies REQ-FACT-007
def test_incomplete_or_duplicate_extraction_is_rejected() -> None:
    sentences = _sentences(
        {
            "recap": [
                {"sceneIds": [1], "text": "«Кто там?» Дверь закрыта…"},
                {"sceneIds": [2], "text": "Эпилог"},
            ]
        }
    )
    assert [(s["paragraph"], s["sentence"], s["text"]) for s in sentences] == [
        (1, 1, "«Кто там?»"),
        (1, 2, "Дверь закрыта…"),
        (2, 1, "Эпилог"),
    ]
    audit = Mock()
    for numbers in ([1, 2], [1, 3], [1, 2, 2, 3], [True, 2, 3]):
        audit.ask.return_value = [
            {
                "n": n,
                "scene": 0,
                "kind": "fact",
                "claim": "Факт",
                "roles": {
                    "speaker": "",
                    "addressee": "",
                    "actor": "",
                    "subject": "",
                    "action": "",
                    "state": "",
                },
            }
            for n in numbers
        ]
        with pytest.raises(ValueError):
            _extract(audit, sentences, "", {1: "Дом", 2: "Эпилог"})


# @verifies REQ-FACT-007
def test_unproven_evidence_and_bad_references() -> None:
    claim = {"kind": "fact", "roles": {"actor": "Анна"}}
    fact: Json = {"kind": "uncertain", "roles": {"actor": "Ольга"}}
    row: Json = {
        "n": 1,
        "status": "confirmed",
        "refs": [1],
    }
    assert _match(claim, row, [fact])["status"] == "uncertain"
    for refs in ([], [True], [0], [2], [1, 1]):
        with pytest.raises(ValueError):
            _match(claim, {**row, "refs": refs}, [fact])


# @verifies REQ-FACT-007
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("disputed", [False, True])
def test_role_conflict_does_not_depend_on_context(split: bool, disputed: bool) -> None:
    roles = {"speaker": "Иван", "addressee": "Анна", "action": "сказать"}
    claim = {"claim": "Иван сказал Анне.", "kind": "fact", "roles": roles}
    pool: list[Json] = [
        {
            "id": "a",
            "text": "Анна сказала Ивану.",
            "kind": "fact",
            "roles": {**roles, "speaker": "Анна", "addressee": "Иван"},
            "knownBy": [],
            "startMs": 1,
            "endMs": 2,
        },
        {
            "id": "b",
            "text": "Иван сказал Анне." if disputed else "Был разговор.",
            "kind": "fact" if disputed else "uncertain",
            "roles": roles,
            "knownBy": [],
            "startMs": 1,
            "endMs": 2,
        },
    ]

    def ask(_: str, data: Json, schema: Json) -> list[Json]:
        evidence = data["facts"]
        if split and len(evidence) > 1:
            raise ContextOverflow("Малый бюджет")
        return [
            {
                "n": 1,
                "refs": [s["n"] for s in evidence],
                "status": "confirmed" if disputed else "uncertain",
            }
        ]

    (match,) = _compare(Mock(ask=ask), [claim], pool, "")
    assert match["status"] == ("uncertain" if disputed else "conflict")
    assert match["correction"] == ("" if disputed else "Анна сказала Ивану.")
    assert match["sources"] == pool
    assert match["covered"] == ([] if disputed else pool[:1])


# @verifies REQ-FACT-007
@pytest.mark.parametrize("kind", ["belief", "plan", "motive", "suspicion", "knowledge"])
def test_non_factual_source_only_supports_a_matching_claim(kind: str) -> None:
    statement: Json = {
        "kind": kind,
        "roles": {},
        "text": "Алла намеревалась всё рассказать.",
    }
    row: Json = {"n": 1, "status": "confirmed", "refs": [1]}
    claim: Json = {"kind": "fact", "claim": "Алла всё рассказала.", "roles": {}}
    assert _match({**claim, "kind": kind}, row, [statement])["status"] == "confirmed"
    for status in ("confirmed", "conflict"):
        match = _match(claim, {**row, "status": status}, [statement])
        assert match["status"] == "uncertain"
        assert match["correction"] == ""
        assert not match["covered"]


# @verifies REQ-FACT-007
def test_direct_conflict_uses_only_an_established_source() -> None:
    claim: Json = {"kind": "fact", "claim": "Угрожал отец.", "roles": {}}
    fact: Json = {"kind": "fact", "roles": {}, "text": "Угрожала Алла."}
    row: Json = {"n": 1, "status": "conflict", "refs": [1]}
    match = _match(claim, row, [fact])
    assert match["status"] == "conflict"
    assert "Прямое расхождение" in match["reason"]
    assert match["correction"] == fact["text"]
    same = _match({**claim, "claim": fact["text"]}, row, [fact])
    assert same["status"] == "uncertain" and same["correction"] == ""
    with pytest.raises(ValueError):
        _match(
            claim,
            {
                **row,
                "reason": "116: угрожал отец, не Алла",
                "correction": "Угрожала Алла.",
            },
            [fact],
        )
    mixed = _match(claim, {**row, "refs": [1, 2]}, [fact, {**fact, "kind": "belief"}])
    assert mixed["status"] == "uncertain"
    assert mixed["correction"] == ""
