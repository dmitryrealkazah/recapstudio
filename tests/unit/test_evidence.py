from threading import Event
from unittest.mock import Mock

import pytest

from backend.generation.dialogue import Json, _Budget
from backend.generation.evidence import (
    ROLES,
    checked_reading,
    compare_roles,
    has_mention,
)
from backend.generation.recheck import _DETAIL, _ask
from backend.inference.server import ContextOverflow


# @verifies REQ-FACT-002
@pytest.mark.parametrize("role", ["actor", "subject", "speaker", "addressee", "state"])
def test_unilateral_role_does_not_confirm_claim(role: str) -> None:
    unknown = {**dict.fromkeys(ROLES, ""), "action": "ответить", "status": "confirmed"}
    named = {**unknown, role: "Ира" if role != "state" else "выполнено"}
    assert compare_roles(unknown, named, "confirmed", []) == ("uncertain", [])
    assert compare_roles(named, unknown, "confirmed", []) == ("uncertain", [])
    assert compare_roles(named, named, "confirmed", []) == ("confirmed", [])


# @verifies REQ-FACT-002
@pytest.mark.parametrize("stage", ["primary", "claim", "selection"])
def test_target_swap_never_upgrades_uncertainty(stage: str) -> None:
    primary = {
        **dict.fromkeys(ROLES, ""),
        "action": "ответить",
        "status": "confirmed",
        "speaker": "Лиза",
        "addressee": "Юра",
    }
    claim = {**primary, "speaker": "Юра", "addressee": ""}
    if stage != "selection":
        (primary if stage == "primary" else claim)["status"] = "uncertain"
    status, _ = compare_roles(
        primary,
        claim,
        "uncertain" if stage == "selection" else "confirmed",
        [],
        "speaker",
    )
    assert status == "uncertain"


# @verifies REQ-FACT-003
def test_group_does_not_gain_an_unmentioned_participant() -> None:
    lines = ["Идём с Варей и Сашей.", "После репетиции их ждёт тренер."]
    assert has_mention("Варя и Саша", lines)
    assert not has_mention("Варя и брат", lines)


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    "name,surname", [("Иван", "Иванов"), ("Пётр", "Петров"), ("Сергей", "Сергеев")]
)
def test_surname_is_not_inflection_of_first_name(name: str, surname: str) -> None:
    assert not has_mention(name, [f"{surname} задал вопрос."])
    assert not has_mention(surname, [f"{name} задал вопрос."])
    assert has_mention(surname, [f"Спросили {surname}а."])


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    "left,right", [("нет", ""), ("", "нет"), ("нет", "да"), ("нет", "нет")]
)
def test_negative_action_does_not_identify_speaker(left: str, right: str) -> None:
    primary = {
        **dict.fromkeys(ROLES, ""),
        "speaker": "Инна",
        "addressee": "Пётр",
        "action": "спросить",
        "status": "confirmed",
        "state": left,
    }
    claim = {**primary, "speaker": "Пётр", "addressee": "Инна", "state": right}
    for role in ("open", "speaker"):
        assert compare_roles(primary, claim, "conflict", ["speaker"], role) == (
            "uncertain",
            [],
        )


# @verifies REQ-FACT-002
def test_speaker_in_the_reply_is_not_the_speaker_in_the_question() -> None:
    primary = {
        **dict.fromkeys(ROLES, ""),
        "speaker": "Илья",
        "addressee": "Вика",
        "action": "спросить",
        "status": "confirmed",
    }
    reply = {**primary, "speaker": "Вика", "action": "ответить", "addressee": "Илья"}
    assert compare_roles(primary, reply, "conflict", ["speaker"], "speaker") == (
        "uncertain",
        [],
    )


# @verifies REQ-FACT-005
def test_builtin_budget_charges_1024px_for_crops() -> None:
    server = Mock()
    frames: list[Json] = [
        {"frameId": f"f{i}", "timeMs": i * 40, "png": "png"} for i in range(3)
    ]
    # Три изображения по 512 px поместились бы с таким вопросом, по 1024 — нет.
    data: Json = {"question": "x" * 6300, "frames": frames, "speech": [], "crops": True}
    with pytest.raises(ContextOverflow):
        _ask(server, Event(), _Budget(), _DETAIL, iter([data]), frames)
    server.chat.assert_not_called()


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    "changes",
    [
        {"subject": ""},
        {"action": "звонить"},
        {"subject": "Елена"},
        {"status": "uncertain"},
    ],
)
def test_missing_or_unproven_difference_is_not_a_correction(
    changes: dict[str, str],
) -> None:
    primary = {
        **dict.fromkeys(ROLES, ""),
        "subject": "Лена",
        "actor": "Катя",
        "action": "знать",
        "status": "confirmed",
    }
    claim = {**primary, "subject": "Катя", **changes}
    assert compare_roles(primary, claim, "conflict", [])[0] == "uncertain"


# @verifies REQ-FACT-002
def test_alias_cannot_be_confirmed_as_a_different_person() -> None:
    primary = {
        **dict.fromkeys(ROLES, ""),
        "subject": "Лена",
        "action": "знать",
        "status": "confirmed",
    }
    claim = {**primary, "subject": "Елена"}
    assert compare_roles(primary, claim, "confirmed", []) == (
        "uncertain",
        [{"role": "subject", "expected": "Лена", "actual": "Елена"}],
    )


# @verifies REQ-FACT-002
def test_mixed_roles_are_visible_without_upgrading_uncertainty() -> None:
    primary = {
        **dict.fromkeys(ROLES, ""),
        "actor": "Ольга",
        "subject": "Лена",
        "action": "знать",
        "status": "confirmed",
    }
    claim = {**primary, "subject": "Ольга"}
    assert compare_roles(primary, claim, "uncertain", []) == (
        "uncertain",
        [{"role": "subject", "expected": "Лена", "actual": "Ольга"}],
    )
    assert compare_roles(primary, {**claim, "subject": ""}, "confirmed", []) == (
        "uncertain",
        [],
    )


# @verifies REQ-FACT-005
@pytest.mark.parametrize(
    "status,reading,confirmed",
    [
        ("read", "42", True),
        ("read", "47", False),
        ("unavailable", "42", False),
        ("uncertain", "42", False),
    ],
)
def test_only_independently_matched_text(
    status: str, reading: str, confirmed: bool
) -> None:
    result = checked_reading(
        {"reading": reading, "status": "confirmed", "frameIds": ["f3"]},
        {"ocrStatus": status, "ocrText": "42"},
    )
    assert (result["status"] == "confirmed") == confirmed
    assert bool(result["fact"]) == confirmed
    assert "47" not in result["answer"]
