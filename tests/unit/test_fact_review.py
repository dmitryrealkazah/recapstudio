from unittest.mock import Mock

import pytest

from backend.generation.dialogue import Json
from backend.generation.fact_review import _compare, _extract, _match, _sentences
from backend.generation.facts import differences
from backend.inference.server import ContextOverflow


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    ("word", "basis", "claim_text", "expected"),
    [
        ("Анну", "phrase", "ПЕТР предупредил Анну о визите!", "confirmed"),
        ("Анну", "phrase", "Пётр предупредил Анну о визите?", "uncertain"),
        ("Анну", "phrase", "Пётр не предупредил Анну о визите", "uncertain"),
        ("Анну", "profile", "Пётр предупредил Анну о визите", "uncertain"),
        ("Аню", "phrase", "Пётр предупредил Анну о визите", "uncertain"),
        ("Аллу", "phrase", "Пётр предупредил Анну о визите", "uncertain"),
        ("Анну", "phrase", "О визите Пётр предупредил Анну", "uncertain"),
    ],
)
def test_recipient_case_is_only_for_literal_established_message(
    word: str, basis: str, claim_text: str, expected: str
) -> None:
    roles = {
        "speaker": "Пётр",
        "addressee": "Анна",
        "action": "предупредить",
        "subject": "визит",
    }
    fact = {
        "text": "Пётр предупредил Анну о визите.",
        "kind": "fact",
        "certainty": "confirmed",
        "roles": roles,
        "participants": {
            "addressee": {"basis": basis, "characterId": "p1", "quote": "Анну"}
        },
    }
    claim = {"claim": claim_text, "kind": "fact", "roles": {**roles, "addressee": word}}
    result = _match(claim, {"n": 1, "refs": [1], "status": "confirmed"}, [fact])
    assert result["status"] == expected and not result["correction"]


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "text", ["Максим узнал об обмане.", "Максим узнал, что его обманули."]
)
def test_reported_discovery_needs_knowledge_not_suspicion(text: str) -> None:
    roles = {
        "actor": "Максим",
        "speaker": "",
        "addressee": "",
        "action": "узнать",
        "subject": "обман",
        "state": "",
    }
    audit = Mock()
    audit.ask.return_value = [
        {"n": 1, "scene": 1, "kind": "fact", "claim": text[:-1], "roles": roles}
    ]
    sentences = _sentences({"recap": [{"sceneIds": [1], "text": text}]})
    (claim,) = _extract(audit, sentences, "")
    assert claim["kind"] == "knowledge" and claim["claim"] == text[:-1]
    source = {"text": text, "roles": roles, "knownBy": ["Максим"], "kind": "suspicion"}
    vote = {"n": 1, "refs": [1], "status": "confirmed"}
    assert _match(claim, vote, [source])["status"] == "uncertain"
    assert (
        _match(claim, vote, [{**source, "kind": "knowledge"}])["status"] == "confirmed"
    )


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
            _extract(audit, sentences, "")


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
    # Совпадения kind и вердикта модели без содержания мало.
    assert _match({**claim, "kind": kind}, row, [statement])["status"] == "uncertain"
    roles = {"actor": "Алла", "action": "рассказать"}
    matching = {**claim, "kind": kind, "roles": roles, "claim": statement["text"]}
    source = {**statement, "roles": roles, "knownBy": ["Алла"]}
    assert _match(matching, row, [source])["status"] == "confirmed"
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
    assert match["status"] == "uncertain"
    assert match["correction"] == ""
    same = _match({**claim, "claim": fact["text"]}, row, [fact])
    assert same["status"] == "confirmed" and same["correction"] == ""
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


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    "change",
    [
        {"actor": ""},
        {"actor": "Саша"},
        {"actor": "Александр Петров"},
        {"actor": "Лев"},
        {"action": "попросить"},
        {"subject": "отъезд", "addressee": "Лев"},
    ],
)
def test_role_difference_is_not_proof(change: Json) -> None:
    roles = {
        "actor": "Александр",
        "action": "предупредить",
        "subject": "визит",
        "addressee": "Ира",
    }
    source = {
        "kind": "fact",
        "text": "Александр предупредил Иру о визите.",
        "roles": roles,
    }
    claim = {"kind": "fact", "claim": "Предупредил.", "roles": {**roles, **change}}
    for vote in ("confirmed", "conflict"):
        result = _match(claim, {"n": 1, "refs": [1], "status": vote}, [source])
        assert result["status"] == "uncertain" and not result["correction"]


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    ("roles", "change", "text", "claim"),
    [
        (
            {"actor": "Лев", "action": "уехать"},
            {"action": "не уехать"},
            "Лев уехал.",
            "Лев не уехал.",
        ),
        (
            {"subject": "Лев", "state": "жив"},
            {"state": "не жив"},
            "Лев жив.",
            "Лев не жив.",
        ),
        (
            {"subject": "Алла", "addressee": "Оля", "state": "больна"},
            {"addressee": "", "subject": "Оля"},
            "Оля, Алла больна.",
            "Оля больна.",
        ),
    ],
)
def test_opposition_requires_established_source(
    roles: Json, change: Json, text: str, claim: str
) -> None:
    source = {"kind": "fact", "text": text, "roles": roles}
    row = {"kind": "fact", "claim": claim, "roles": {**roles, **change}}
    vote = {"n": 1, "refs": [1], "status": "confirmed"}
    assert _match(row, vote, [source])["status"] == "conflict"
    result = _match(row, vote, [{**source, "certainty": "uncertain"}])
    assert result["status"] == "uncertain" and not result["correction"]


# @verifies REQ-FACT-002
def test_two_names_bound_to_one_id_cannot_be_swapped() -> None:
    source: Json = {
        "kind": "fact",
        "text": "Саша предупредил Александра.",
        "roles": {"actor": "Саша", "addressee": "Александр", "action": "предупредить"},
        "participants": {
            role: {"basis": "phrase", "characterId": "p1"}
            for role in ("actor", "addressee")
        },
    }
    claim = {
        "kind": "fact",
        "claim": "Александр предупредил Сашу.",
        "roles": {**source["roles"], "actor": "Александр", "addressee": "Саша"},
    }
    assert (
        _match(claim, {"n": 1, "refs": [1], "status": "conflict"}, [source])["status"]
        == "uncertain"
    )


# @verifies REQ-FACT-007
def test_mention_does_not_promote_uncertain_evidence() -> None:
    roles = {"action": "найти", "subject": "ключ", "actor": "Анна"}
    maybe = {
        "kind": "uncertain",
        "certainty": "uncertain",
        "text": "Возможно, ключ нашла Анна.",
        "roles": roles,
    }
    claim = {"kind": "fact", "claim": "Анна нашла ключ.", "roles": roles}
    match = _match(claim, {"n": 1, "refs": [], "status": "uncertain"}, [maybe])
    assert match["sources"] == match["covered"] == [maybe]
    assert match["status"] == "uncertain" and match["correction"] == ""


# @verifies REQ-FACT-002
def test_earlier_episode_cannot_reverse_current_direction() -> None:
    roles = {"action": "угрожать", "actor": "Иван", "addressee": "Пётр"}
    earlier = {
        "kind": "fact",
        "sceneIds": [1],
        "text": "Пётр угрожал Ивану.",
        "roles": {**roles, "actor": "Пётр", "addressee": "Иван"},
    }
    claim = {
        "kind": "fact",
        "sceneIds": [2],
        "claim": "Иван угрожал Петру.",
        "roles": roles,
    }
    result = _match(claim, {"n": 1, "refs": [1], "status": "conflict"}, [earlier])
    assert result["status"] == "uncertain" and not result["correction"]
    current = {**earlier, "sceneIds": [2]}
    found = _match(
        claim, {"n": 1, "refs": [], "status": "uncertain"}, [earlier, current]
    )
    assert found["status"] == "conflict" and found["sources"] == [current]


# @verifies REQ-FACT-002
@pytest.mark.parametrize("recipient", ["Алле", "Алла"])
def test_dative_cross_match_needs_both_directions_and_distinct_ids(
    recipient: str,
) -> None:
    roles = {"action": "угрожать", "actor": "Алла", "addressee": "Оле"}
    source: Json = {"kind": "fact", "text": "Алла угрожала Оле.", "roles": roles}
    reverse = {**roles, "actor": "Оля", "addressee": recipient}
    claim = {"kind": "fact", "claim": "Оля угрожала Алле.", "roles": reverse}
    vote = {"n": 1, "status": "uncertain", "refs": []}
    match = _match(claim, vote, [source])
    assert match["status"] == "conflict" and match["correction"] == source["text"]
    assert "Оле" in match["reason"] and recipient in match["reason"]
    other = {**claim, "roles": {**reverse, "actor": "Ольга"}}
    assert _match(other, {**vote, "refs": [1]}, [source])["status"] == "uncertain"
    source["participants"] = {
        role: {"basis": "phrase", "characterId": "p1"}
        for role in ("actor", "addressee")
    }
    assert _match(claim, vote, [source])["status"] == "uncertain"


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    ("statement", "action"),
    [
        ("Оля не угрожала Алле.", "не угрожать"),
        ("Оля угрожала Алле через год.", "угрожать"),
        ("Вчера Оля угрожала Алле.", "угрожать"),
        ("Оля угрожала Алле увольнением.", "угрожать"),
    ],
)
def test_reverse_direction_requires_same_circumstances(
    statement: str, action: str
) -> None:
    source: Json = {
        "kind": "fact",
        "text": "Алла угрожала Оле.",
        "roles": {"actor": "Алла", "action": "угрожать", "addressee": "Оле"},
    }
    claim: Json = {
        "kind": "fact",
        "claim": statement,
        "roles": {"actor": "Оля", "action": action, "addressee": "Алле"},
    }
    if action.startswith("не "):
        assert not differences(source["roles"], claim["roles"])
    for vote in (
        {"n": 1, "refs": [], "status": "uncertain"},
        {"n": 1, "refs": [1], "status": "conflict"},
    ):
        result = _match(claim, vote, [source])
        assert result["status"] == "uncertain" and not result["correction"]


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    ("route", "text", "expected"),
    [
        ("из Сочи в Баку", "Анна переехала из Баку в Сочи.", "uncertain"),
        ("из Сочи в Баку", "В Баку Анна переехала из Сочи.", "confirmed"),
        (
            "из города Сочи в город Баку",
            "Анна переехала из города Баку в город Сочи.",
            "uncertain",
        ),
        (
            "из города Сочи в город Баку",
            "В город Баку Анна переехала из города Сочи.",
            "confirmed",
        ),
    ],
)
def test_prepositional_groups_move_as_units(
    route: str, text: str, expected: str
) -> None:
    roles = {"actor": "Анна", "action": "переехать"}
    source = {"kind": "fact", "text": f"Анна переехала {route}.", "roles": roles}
    claim = {"kind": "fact", "claim": text, "roles": roles}
    result = _match(claim, {"n": 1, "refs": [1], "status": "confirmed"}, [source])
    assert result["status"] == expected and not result["correction"]


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    ("route", "expected"),
    [
        ("из города Баку в город Сочи", "uncertain"),
        ("из города Сочи в город Баку", "conflict"),
    ],
)
def test_negation_requires_the_same_route(route: str, expected: str) -> None:
    source = {
        "kind": "fact",
        "text": "Анна переехала из города Сочи в город Баку.",
        "roles": {"actor": "Анна", "action": "переехать"},
    }
    claim = {
        "kind": "fact",
        "claim": f"Анна не переехала {route}.",
        "roles": {"actor": "Анна", "action": "не переехать"},
    }
    result = _match(claim, {"n": 1, "refs": [1], "status": "confirmed"}, [source])
    assert result["status"] == expected
    assert result["correction"] == (source["text"] if expected == "conflict" else "")


# @verifies REQ-FACT-007
def test_a_short_mention_does_not_cover_two_distinct_details() -> None:
    pool = [
        {
            "kind": "uncertain",
            "important": True,
            "roles": {},
            "text": f"Возможно, Анна ушла {place}.",
        }
        for place in ("домой", "на работу")
    ]
    vote = {"n": 1, "refs": [1], "status": "confirmed"}
    claim = {"kind": "fact", "claim": "Анна ушла.", "roles": {}}
    result = _match(claim, vote, pool)
    assert result["status"] == "uncertain" and result["sources"] == pool
    assert not result["covered"]
    specific = _match({**claim, "claim": "Анна ушла домой."}, vote, pool)
    assert specific["covered"] == [pool[0]]


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    "text",
    [
        "Анна не узнала, что её сестра стала директором школы.",
        "Ирина выяснила, что её сестра стала директором школы.",
        "Ирина закрыла все окна в доме.",
    ],
)
def test_unrelated_or_negated_quote_is_not_covered(text: str) -> None:
    source = {"kind": "uncertain", "text": text, "roles": {}}
    statement = (
        "Анна закрыла все окна в доме."
        if "окна" in text
        else "Анна узнала, что её сестра стала директором школы."
    )
    claim = {"kind": "knowledge", "claim": statement, "roles": {}}
    result = _match(claim, {"n": 1, "refs": [1], "status": "confirmed"}, [source])
    assert result["status"] == "uncertain" and not result["covered"]


# @verifies REQ-FACT-002
def test_literal_fact_with_repeated_actor_in_subject() -> None:
    text = "Анна родила здорового мальчика."
    roles = {
        "actor": "Анна",
        "action": "родить",
        "subject": "Анна",
        "state": "родила здорового мальчика",
    }
    fact: Json = {
        "kind": "fact",
        "certainty": "confirmed",
        "text": text,
        "roles": roles,
        "participants": {
            "actor": {"basis": "phrase", "characterId": "p1"},
            "subject": {"basis": "phrase", "characterId": "p1"},
        },
    }
    claim = {
        "kind": "fact",
        "claim": text,
        "roles": {**roles, "subject": "мальчик", "state": ""},
    }
    vote = {"n": 1, "refs": [], "status": "uncertain"}
    assert _match(claim, vote, [fact])["status"] == "confirmed"
    other = {**claim, "roles": {**roles, "actor": "Ира"}}
    assert _match(other, vote, [fact])["status"] == "uncertain"
    fact["participants"]["actor"]["basis"] = "profile"
    assert _match(claim, vote, [fact])["status"] == "uncertain"


# @verifies REQ-FACT-002
@pytest.mark.parametrize("refs", [[], [1], [2], [1, 2]])
def test_mutual_threats_do_not_depend_on_reference_choice(refs: list[int]) -> None:
    roles = {"action": "угрожать", "actor": "Иван", "addressee": "Пётр"}
    direct: Json = {
        "kind": "fact",
        "sceneIds": [1],
        "text": "Иван угрожал Петру.",
        "roles": roles,
    }
    reverse = {
        **direct,
        "text": "Пётр угрожал Ивану.",
        "roles": {**roles, "actor": "Пётр", "addressee": "Иван"},
    }
    claim = {
        "kind": "fact",
        "sceneIds": [1],
        "claim": "Петру угрожал Иван.",
        "roles": roles,
    }
    result = _match(
        claim,
        {"n": 1, "refs": refs, "status": "conflict" if refs else "uncertain"},
        [direct, reverse],
    )
    assert result["status"] == "uncertain" and result["correction"] == ""
    assert direct in result["sources"] and reverse in result["sources"]


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    ("evidence", "statement", "action"),
    [
        (
            "Анна предупредила о визите.",
            "Анна предупредила об отъезде.",
            "предупредить",
        ),
        ("Анна ушла вчера.", "Анна ушла сегодня.", "уйти"),
        ("Анна ушла.", "Анна ушла из-за угроз.", "уйти"),
        ("Анна закрыла дверь.", "Анна закрыла дверь и окно.", "закрыть"),
        ("Анна не ушла.", "Анна не ушла.", "уйти"),
    ],
)
def test_unparsed_details_or_negation_are_not_proved(
    evidence: str, statement: str, action: str
) -> None:
    roles = {"actor": "Анна", "action": action}
    fact = {"text": evidence, "kind": "fact", "roles": roles}
    claim = {"claim": statement, "kind": "fact", "roles": roles}
    match = _match(claim, {"n": 1, "status": "confirmed", "refs": [1]}, [fact])
    assert match["status"] == "uncertain" and not match["correction"]


# @verifies REQ-FACT-002
def test_profile_is_not_proof_even_for_literal_claim() -> None:
    roles = {"speaker": "Анна", "action": "сказать"}
    fact = {
        "kind": "fact",
        "text": "Анна сказала.",
        "roles": roles,
        "participants": {"speaker": {"basis": "profile", "characterId": "p1"}},
    }
    claim = {"kind": "fact", "claim": fact["text"], "roles": roles}
    match = _match(claim, {"n": 1, "status": "confirmed", "refs": [1]}, [fact])
    assert match["status"] == "uncertain" and not match["correction"]


# @verifies REQ-FACT-002
def test_duplicate_roles_cannot_replace_the_topic_of_warning() -> None:
    roles = {"speaker": "Анна", "addressee": "Пётр", "action": "предупредить"}
    fact = {"kind": "fact", "text": "Анна предупредила Петра о визите.", "roles": roles}
    claim = {
        "kind": "fact",
        "claim": "Анна предупредила Петра об отъезде.",
        "roles": {**roles, "actor": "Анна", "subject": "Пётр"},
    }
    row = {"n": 1, "status": "confirmed", "refs": [1]}
    assert _match(claim, row, [fact])["status"] == "uncertain"
    reverse = {
        **claim,
        "claim": "Пётр предупредил Анну об отъезде.",
        "roles": {
            **roles,
            "actor": "Пётр",
            "speaker": "Пётр",
            "addressee": "Анна",
            "subject": "Анна",
        },
    }
    assert _match(reverse, row, [fact])["status"] == "uncertain"
    assert (
        _match({**claim, "claim": "О визите Анна предупредила Петра."}, row, [fact])[
            "status"
        ]
        == "confirmed"
    )
