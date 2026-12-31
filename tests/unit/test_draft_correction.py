from copy import deepcopy

import pytest

from backend.generation.dialogue import Json
from backend.generation.draft_correction import check_confirmation, check_review, locate


def _saved() -> Json:
    left = "Ира вышла,"
    right = "а тревога усилилась."
    sentence = f"{left} {right}"
    claims = [
        {"text": left, "start": 0, "end": len(left)},
        {
            "text": right,
            "start": len(left) + 1,
            "end": len(sentence),
            "sourceId": "fact",
            "segmentIds": ["s"],
        },
    ]
    row = {
        "paragraph": 1,
        "sentence": 1,
        "claim": "тревога усилилась",
        "claimId": "id",
        "text": sentence,
        "status": "conflict",
        "addition": False,
        "ambiguous": False,
        "factIds": ["fact"],
        "segmentIds": ["s"],
        "actionFrames": [],
    }
    return {
        "draft": {
            "answer": {
                "claimsVersion": 1,
                "recap": [
                    {"text": sentence, "sceneIds": [1], "claims": claims},
                    {
                        "text": "Стемнело.",
                        "sceneIds": [2],
                        "claims": [{"text": "Стемнело."}],
                    },
                ],
            }
        },
        "row": row,
        "rows": [row],
        "verification": {
            "row": deepcopy(row),
            "shownIds": ["s", "context"],
            "targetSegmentIds": ["s"],
            "frames": [],
            "primary": {"certainty": "clear", "segmentIds": ["s"]},
            "judgement": {"verdict": "conflict", "segmentIds": ["s"]},
        },
    }


# @verifies REQ-FACT-004
def test_link_and_context_are_not_proof() -> None:
    saved = _saved()
    _, a, b = locate(saved)
    assert saved["row"]["text"][a:b] == "тревога усилилась"
    for field, update in (
        ("primary", {"certainty": "uncertain"}),
        ("judgement", {"verdict": "uncertain"}),
        ("primary", {"segmentIds": ["context"]}),
        ("judgement", {"segmentIds": []}),
        ("row", {"claimId": "wrong"}),
    ):
        changed = deepcopy(saved)
        changed["verification"][field].update(update)
        with pytest.raises(ValueError):
            locate(changed)
    saved["draft"]["answer"]["recap"][0]["claims"][1]["sourceId"] = "other"
    with pytest.raises(ValueError):
        locate(saved)


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    "text", ["Она вернулась.", "Анна увидела его.", "Потом они ушли."]
)
def test_no_guessing_pronoun_in_adjacent_paragraph(text: str) -> None:
    saved = _saved()
    following = saved["draft"]["answer"]["recap"][1]
    following.update(text=text, claims=[{"text": text}])
    with pytest.raises(ValueError, match="зависит"):
        locate(saved)


def test_ambiguous_boundary_and_repeated_fragment() -> None:
    saved = _saved()
    point = saved["draft"]["answer"]["recap"][0]
    point["claims"] = [{"text": point["text"], "start": 0, "end": len(point["text"])}]
    with pytest.raises(ValueError, match="Граница"):
        locate(saved)
    saved["row"]["claim"] = point["text"]
    with pytest.raises(ValueError, match="самостоятельной"):
        locate(saved)
    saved["row"]["claim"] = "тревога усилилась"
    point["text"] = saved["row"]["text"] = "Тревога усилилась, а тревога усилилась."
    with pytest.raises(ValueError, match="Неоднозначное"):
        locate(saved)


def _candidate(*paragraphs: str) -> Json:
    return {"recap": [{"text": text, "sceneIds": [1]} for text in paragraphs]}


def test_no_regression_on_reverse_check() -> None:
    saved = _saved()
    edit = {"replacement": "тревога миновала"}
    row = {
        **saved["row"],
        "status": "confirmed",
        "coveredIds": ["fact"],
        "claim": edit["replacement"],
        "text": "Ира вышла, а тревога миновала.",
    }
    candidate = _candidate(row["text"])
    check_review(saved, [row], edit, candidate)
    for bad in (
        [{**row, "status": "conflict"}],
        [{**row, "coveredIds": ["other"]}],
        [
            row,
            {
                "paragraph": 0,
                "sentence": 0,
                "text": "",
                "status": "missing",
                "factIds": ["other"],
            },
        ],
    ):
        with pytest.raises(ValueError):
            check_review(saved, bad, edit, candidate)


# @verifies REQ-FACT-007
@pytest.mark.parametrize("omitted", [True, False])
@pytest.mark.parametrize("actor", ["Женщина", ""])
def test_shared_actor_cannot_change_or_disappear(omitted: bool, actor: str) -> None:
    saved = _saved()
    original = saved["row"]
    original.update(
        claim="Мужчина берёт ключ", clauseSubject="" if omitted else "Мужчина"
    )
    second = {
        **original,
        "claimId": "second",
        "claim": "открывает ящик ключом",
        "clauseSubject": "",
        "status": "confirmed",
        "coveredIds": ["box"],
        "factIds": ["box"],
    }
    saved["rows"].append(second)
    text = (actor + " подкладывает ключ").strip()
    correction = {
        **original,
        "status": "confirmed",
        "claim": text,
        "coveredIds": ["fact"],
        "clauseSubject": "" if omitted else actor,
    }
    edit = {"replacement": text}
    correction["text"] = f"{text}, и {second['claim']}."
    with pytest.raises(ValueError, match="общий исполнитель"):
        check_review(
            saved,
            [correction, {**second, "text": correction["text"]}],
            edit,
            _candidate(correction["text"]),
        )
    # У исполнителя второй части есть собственное явное подлежащее.
    second.update(claim="Сторож открывает ящик ключом", clauseSubject="Сторож")
    correction["text"] = f"{text}, и {second['claim']}."
    assert (
        check_review(
            saved,
            [correction, {**second, "text": correction["text"]}],
            edit,
            _candidate(correction["text"]),
        )
        == correction
    )


# @verifies REQ-FACT-007
@pytest.mark.parametrize("next_paragraph", [False, True])
def test_implicit_actor_after_sentence_or_paragraph_break(next_paragraph: bool) -> None:
    saved = _saved()
    original = saved["row"]
    original.update(
        text="Мужчина берёт ключ.", claim="Мужчина берёт ключ", clauseSubject="Мужчина"
    )
    second = {
        **original,
        "claimId": "second",
        "claim": "Открывает ящик ключом",
        "text": "Открывает ящик ключом.",
        "clauseSubject": "",
        "status": "confirmed",
        "coveredIds": ["box"],
        "factIds": ["box"],
        "paragraph": 2 if next_paragraph else 1,
        "sentence": 1 if next_paragraph else 2,
    }
    saved["rows"].append(second)
    text = "Женщина подкладывает ключ"
    correction = {
        **original,
        "status": "confirmed",
        "claim": text,
        "text": text + ".",
        "coveredIds": ["fact"],
        "clauseSubject": "Женщина",
    }
    paragraphs = [correction["text"], second["text"]]
    candidate = (
        _candidate(*paragraphs) if next_paragraph else _candidate(" ".join(paragraphs))
    )
    with pytest.raises(ValueError, match="общий исполнитель"):
        check_review(saved, [correction, second], {"replacement": text}, candidate)
    with pytest.raises(ValueError, match="Текст строки сверки"):
        check_review(
            saved,
            [correction, {**second, "text": correction["text"]}],
            {"replacement": text},
            candidate,
        )


# @verifies REQ-FACT-004
def test_each_check_has_support_but_not_the_same_one() -> None:
    saved = _saved()
    previous = saved["verification"]
    previous["targetSegmentIds"] = previous["row"]["segmentIds"] = ["s", "context"]
    confirmation = deepcopy(previous)
    confirmation["judgement"].update(verdict="confirmed", segmentIds=["context"])
    confirmation["primary"]["segmentIds"] = ["context"]
    with pytest.raises(ValueError, match="общей опоры"):
        check_confirmation(saved, confirmation["row"], confirmation)
    confirmation["primary"].update(certainty="uncertain", segmentIds=["s"])
    confirmation["judgement"]["segmentIds"] = ["s"]
    with pytest.raises(ValueError, match="Первоисточник"):
        check_confirmation(saved, confirmation["row"], confirmation)
