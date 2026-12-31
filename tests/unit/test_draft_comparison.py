from unittest.mock import Mock

import pytest

from backend.generation.claim_comparison import ROLES
from backend.generation.dialogue import Json
from backend.generation.draft_comparison import compare
from backend.generation.fact_review import _extract


def _claim(text: str, kind: str = "fact", **roles: str) -> Json:
    return {
        "text": text,
        "claim": text,
        "roles": {**dict.fromkeys(ROLES, ""), **roles},
        "kind": kind,
        "ambiguous": False,
        "fragmentProblem": "",
        "sceneIds": [1],
    }


def _source(text: str, kind: str = "fact", **roles: str) -> Json:
    return {**_claim(text, kind, **roles), "id": "f", "certainty": "confirmed"}


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    ("source", "claim", "expected"),
    [
        (
            _source(
                "Ира сообщила Анне о письме.",
                speaker="Ира",
                addressee="Анна",
                action="сообщить",
                subject="письмо",
            ),
            _claim(
                "Ира сказала Анне о письме.",
                speaker="Ира",
                addressee="Анне",
                action="сказать",
                subject="письмо",
            ),
            "confirmed",
        ),
        (
            _source(
                "Ира сообщила о письме.",
                speaker="Ира",
                action="сообщить",
                subject="письмо",
            ),
            _claim(
                "Ира сообщила Анне о письме.",
                speaker="Ира",
                addressee="Анне",
                action="сообщить",
                subject="письмо",
            ),
            "uncertain",
        ),
        (
            _source(
                "Ира сообщила Анне о письме.",
                speaker="Ира",
                addressee="Анне",
                action="сообщить",
                subject="письмо",
            ),
            _claim(
                "Анна сообщила Ире о письме.",
                speaker="Анна",
                addressee="Ире",
                action="сообщить",
                subject="письмо",
            ),
            "conflict",
        ),
        (
            _source(
                "Ира открыла дверь.", actor="Ира", action="открыть", subject="дверь"
            ),
            _claim(
                "Ира не открыла дверь.",
                actor="Ира",
                action="не открыть",
                subject="дверь",
            ),
            "conflict",
        ),
        (
            _source(
                "Ира собиралась открыть дверь.",
                "plan",
                actor="Ира",
                action="открыть",
                subject="дверь",
            ),
            _claim(
                "Ира открыла дверь.", actor="Ира", action="открыть", subject="дверь"
            ),
            "uncertain",
        ),
        (
            _source(
                "Ира подозревала обман.",
                "suspicion",
                actor="Ира",
                action="подозревать",
                subject="обман",
            ),
            _claim(
                "Ира точно знала об обмане.",
                "knowledge",
                actor="Ира",
                action="знать",
                subject="обман",
            ),
            "uncertain",
        ),
    ],
)
def test_roles_and_status(source: Json, claim: Json, expected: str) -> None:
    result = compare(claim, [source])
    assert result["status"] == expected
    assert result["coveredIds"] == (["f"] if expected == "confirmed" else [])
    assert source["text"] == result["sources"][0]["text"]


# @verifies REQ-FACT-007
def test_one_recipient_is_not_both_or_another_episode() -> None:
    one = _source(
        "Ира сообщила Анне о письме.",
        speaker="Ира",
        addressee="Анне",
        action="сообщить",
        subject="письмо",
    )
    two = {
        **_source(
            "Ира сообщила Оле о письме.",
            speaker="Ира",
            addressee="Оле",
            action="сообщить",
            subject="письмо",
        ),
        "id": "g",
    }
    assert compare(one, [one, two])["coveredIds"] == ["f"]
    assert not compare(one, [{**one, "sceneIds": [2]}])["coveredIds"]
    assert not compare(one, [one, {**one, "id": "repeat"}])["coveredIds"]
    assert not compare(
        _claim("Ира сообщила.", speaker="Ира", action="сообщить"), [one, two]
    )["coveredIds"]
    action = {**_source("Открывает дверь.", actor="p1"), "category": "action"}
    result = compare(
        _claim(
            "Олег открывает дверь.", actor="Олег", subject="дверь", action="открыть"
        ),
        [action],
    )
    assert result["status"] == "uncertain" and not result["coveredIds"]


# @verifies REQ-FACT-002
def test_negation_stays_with_object_and_conflicting_sources_survive() -> None:
    action = {**_source("Достаёт не письмо, а ключ."), "category": "action"}
    changed = _claim("Достаёт не ключ, а письмо.", action="достать", subject="письмо")
    result = compare(changed, [action])
    assert result["status"] == "uncertain" and not result["coveredIds"]
    opened = _source(
        "Ира открыла дверь.", actor="Ира", action="открыть", subject="дверь"
    )
    denied = {
        **_source(
            "Ира не открыла дверь.", actor="Ира", action="не открыть", subject="дверь"
        ),
        "id": "g",
    }
    for pair in ([opened, denied], [denied, opened]):
        result = compare(opened, pair)
        assert result["status"] == "uncertain" and not result["coveredIds"]
        assert result["sources"] == pair and "противоречат" in result["reason"]


# @verifies REQ-FACT-002
@pytest.mark.parametrize("category", ["action", "fact"])
def test_modifiers_must_follow_their_objects(category: str) -> None:
    roles = {"action": "достать", "subject": "ключ и конверт"}
    source = _source("Достаёт красный ключ и синий конверт.", **roles)
    if category == "action":
        source["category"] = "action"
    assert compare(_claim("Вынул красный ключ и синий конверт.", **roles), [source])[
        "coveredIds"
    ] == ["f"]
    result = compare(_claim("Достаёт синий ключ и красный конверт.", **roles), [source])
    assert result["status"] == "uncertain" and not result["coveredIds"]


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    ("sentence", "pieces"),
    [
        ("Ира открыла дверь и вошла?", ["Ира открыла дверь", "вошла?"]),
        ("Возможно, Ира открыла дверь.", ["Возможно", "Ира открыла дверь"]),
        ("По слухам, Ира открыла дверь.", ["По слухам", "Ира открыла дверь"]),
        (
            "Олег отрицает, что Ира открыла дверь.",
            ["Олег отрицает, что", "Ира открыла дверь"],
        ),
        (
            "Олег утверждает: Ира открыла дверь.",
            ["Олег утверждает", "Ира открыла дверь"],
        ),
        (
            "Не исключено, что Ира открыла дверь.",
            ["Не исключено, что", "Ира открыла дверь"],
        ),
    ],
)
def test_split_does_not_remove_sentence_scope(sentence: str, pieces: list[str]) -> None:
    source = _source(
        "Ира открыла дверь.", actor="Ира", subject="дверь", action="открыть"
    )
    audit = Mock()
    audit.ask.return_value = [
        {"n": 1, "claim": p, "kind": "fact", "roles": source["roles"]} for p in pieces
    ]
    claims = _extract(
        audit,
        [{"text": sentence, "paragraph": 1, "sentence": 1, "sceneIds": [1]}],
        "",
        blind=True,
    )
    for claim in claims:
        result = compare(claim, [source])
        assert result["status"] == "uncertain" and not result["coveredIds"]


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    ("first", "action", "subject", "safe"),
    [
        ("По слухам, Олег ушёл", "уйти", "", False),
        ("По слухам Олег закрыл окно", "закрыть", "окно", False),
        ("Со слов свидетеля, Олег закрыл окно", "закрыть", "окно", False),
        ("Судя по всему Олег закрыл окно", "закрыть", "окно", False),
        ("Олег, как сообщают, закрыл окно", "закрыть", "окно", False),
        ("Сосед заявил, что Олег закрыл окно", "закрыть", "окно", False),
        ("Олег якобы закрыл окно", "закрыть", "окно", False),
        ("Олег сообщил об уходе", "сообщить", "об уходе", False),
        ("По слухам, Олег берёт ключ", "взять", "ключ", False),
        ("Олег берёт ключ", "положить", "ключ", False),
        ("Олег вдруг ключ", "искать", "ключ", False),
        ("Олег закрыл окно", "закрыть", "окно", True),
    ],
)
def test_coordination_does_not_cancel_introductory_scope(
    first: str, action: str, subject: str, safe: bool
) -> None:
    source = _source(
        "Ира открыла дверь.", actor="Ира", action="открыть", subject="дверь"
    )
    audit = Mock()
    audit.ask.return_value = [
        {
            "n": 1,
            "claim": first,
            "kind": "fact",
            "roles": _claim(first, actor="Олег", action=action, subject=subject)[
                "roles"
            ],
        },
        {"n": 1, "claim": source["text"], "kind": "fact", "roles": source["roles"]},
    ]
    claims = _extract(
        audit,
        [
            {
                "text": first + " и " + source["text"],
                "paragraph": 1,
                "sentence": 1,
                "sceneIds": [1],
            }
        ],
        "",
        blind=True,
    )
    result = compare(claims[1], [source])
    assert result["status"] == ("confirmed" if safe else "uncertain")
    assert result["coveredIds"] == (["f"] if safe else [])


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    ("form", "action"),
    [
        ("берёт", "взять"),
        ("кладёт", "положить"),
        ("прячет", "спрятать"),
        ("вынимает", "достать"),
        ("вынимает", "вынуть"),
        ("извлекает", "извлечь"),
        ("подкладывает", "подложить"),
    ],
)
def test_coordinated_actions_with_different_verb_stems(form: str, action: str) -> None:
    sources = [
        _source(f"Олег {form} ключ", actor="Олег", action=action, subject="ключ"),
        {
            **_source(
                "Ира открывает дверь.", actor="Ира", action="открыть", subject="дверь"
            ),
            "id": "g",
        },
    ]
    audit = Mock()
    audit.ask.return_value = [
        {"n": 1, "claim": s["text"], "kind": "fact", "roles": s["roles"]}
        for s in sources
    ]
    claims = _extract(
        audit,
        [
            {
                "text": " и ".join(s["text"] for s in sources),
                "paragraph": 1,
                "sentence": 1,
                "sceneIds": [1],
            }
        ],
        "",
        blind=True,
    )
    for claim, source in zip(claims, sources, strict=True):
        assert not claim["fragmentProblem"]
        result = compare(claim, sources)
        assert result["status"] == "confirmed"
        assert result["coveredIds"] == [source["id"]]


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    "body",
    [
        "мой ключ пропал",
        "наш поезд опоздал",
        "твоя сумка здесь",
        "ваше письмо найдено",
        "письмо от моей сестры",
        "встреча с моими коллегами",
        "на твоём месте пусто",
        "ключ у вашего друга",
        "они ждут нашего решения",
        "свою книгу забыл",
        "нам пора",
        "ко мне пришли",
        "за тобою следят",
        "с вами спорили",
        "им помогли",
        "с ней встречались",
        "вещь у них",
        "она ушла",
        "про себя забыли",
        "его машина пропала",
        "письмо для тебя",
        "чья-то записка пропала",
        "вашими вещами интересовались",
        "к нашей двери подошли",
        "меня ищут",
    ],
)
def test_first_person_report_rejects_unresolved_pronouns(body: str) -> None:
    source = {
        **_source(
            f"Я подозреваю, что {body}.",
            "suspicion",
            speaker="я",
            actor="я",
            action="подозревать",
        ),
        "directName": "нина",
        "certainty": "uncertain",
    }
    claim = _claim(
        f"Нина подозревает, что {body}.",
        "suspicion",
        actor="Нина",
        subject=body,
        action="подозревать",
    )
    result = compare(claim, [source])
    assert result["status"] == "uncertain" and not result["coveredIds"]


# @verifies REQ-FACT-002
def test_relation_is_directed_and_suspicion_does_not_transfer() -> None:
    source = {
        **_source("Я подозреваю, что Олег — отец Иры.", "suspicion"),
        "holderName": "Анна",
        "relation": {
            "fromId": "p1",
            "toId": "p2",
            "predicate": "отец",
            "negated": False,
            "status": "suspicion",
            "holderId": "p3",
        },
    }
    valid = _claim("Анна подозревает, что Олег — отец Иры.", "suspicion", actor="Анна")
    assert compare(valid, [source])["coveredIds"] == ["f"]
    for changed in (
        _claim("Анна знает, что Олег — отец Иры.", "knowledge", actor="Анна"),
        _claim("Ира подозревает, что Олег — отец Иры.", "suspicion", actor="Ира"),
        _claim("Анна подозревает, что Ира — отец Олега.", "suspicion", actor="Анна"),
        _claim("Анна подозревает, что Олег — не отец Иры.", "suspicion", actor="Анна"),
    ):
        result = compare(changed, [source])
        assert result["status"] == "uncertain" and not result["coveredIds"]
