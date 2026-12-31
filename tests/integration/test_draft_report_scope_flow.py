import json
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation.dialogue import Json
from backend.generation.draft_review import generate
from backend.generation.fact_draft import generate_draft
from backend.generation.facts import generate_facts
from backend.inference.server import ServerError
from tests.integration.test_fact_draft_flow import VERSION, _answer, _request, passage
from tests.integration.test_fact_review_flow import _ROLES, _TARGET, _reply
from tests.integration.test_fact_roles_flow import _claim
from tests.integration.test_facts_flow import _reply as fact_reply
from tests.integration.test_facts_flow import _sources


def _row(text: str, kind: str = "suspicion", **roles: str) -> Json:
    return {
        "n": 1,
        "claim": text,
        "kind": kind,
        "roles": {**dict.fromkeys(_ROLES, ""), **roles},
    }


# @verifies REQ-FACT-007
# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    ("name", "verb", "pronoun"),
    [("Иван", "заподозрил", "него"), ("Лена", "заподозрила", "неё")],
)
def test_report_scope(name: str, verb: str, pronoun: str) -> None:
    story, speech = _sources(1)
    quote = "Я подозреваю, что письмо не от меня."
    segment = speech["segments"][0]
    segment["text"] = quote
    speaker = dict(
        segment,
        basis="direct",
        status="candidate",
        faceId="p1",
        frameIds=["f0"],
        voice="v",
        name=name,
    )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = fact_reply(
            _claim("s0", quote, kind="suspicion", action="подозревать")
        )
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            {"speakers": [speaker]},
            faces={0: [{"id": "p1", "name": name}]},
            frame_time=lambda key: int(key[1:]) * 40,
            memory_id=VERSION,
        )
    body = f"письмо не от {pronoun}"
    sentence = f"{name} {verb}, что {body}."

    def write(request: Json) -> Json:
        stage, data = _request(request)
        if stage in ("plan", "recap"):
            return _reply(passage(data, sentence))
        return _reply(_answer(stage, data))

    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=write)),
    ):
        draft = generate_draft(
            story,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            goal={"includeIds": ["fact1"]},
        )

    def review(text: str, *rows: Json) -> list[Json]:
        draft["recap"][0]["text"] = text

        def read(request: Json) -> Json:
            system, user = request["messages"]
            assert "не отделяй носителя" in system["content"]
            assert "Два независимых действия" in system["content"]
            assert json.loads(user["content"]) == {
                "sentences": [{"n": 1, "paragraph": 1, "text": text}]
            }
            return _reply({"rows": rows})

        with patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=read)),
        ):
            return list(
                generate(story, speech, draft, memory, _TARGET, Event(), Mock())["rows"]
            )

    roles = {"actor": name, "action": "заподозрить", "subject": body}
    complete = _row(sentence, **roles)
    (row,) = review(sentence, complete)
    assert row["status"] == "uncertain" and row["coveredIds"] == ["fact1"]
    assert "fragmentProblem" not in row

    # Вопрос входит в проверяемые токены: повторная потеря «?» отклоняет ответ.
    with pytest.raises(ServerError, match="неверный ответ модели"):
        review(sentence[:-1] + "?", complete)

    quoted = f"{name}: «{verb.capitalize()}, что {body}»."
    for original in (
        quoted,
        f"{name} «{verb}, что {body}».",
        f"{name}: {verb.capitalize()}, что {body}.",
    ):
        for answer in (_row(original, **roles), complete):
            rows = review(original, answer)
            assert not rows[0]["coveredIds"], (original, answer["claim"])
            assert rows[-1]["status"] == "missing"

    first, second, missing = review(
        sentence,
        _row(f"{name} {verb},", actor=name, action="заподозрить"),
        _row(f"что {body}.", subject="письмо", state=f"не от {pronoun}"),
    )
    assert all(r["fragmentProblem"] and not r["coveredIds"] for r in (first, second))
    assert missing["status"] == "missing"

    first, second, missing = review(
        "Открыл дверь и взял ключ.",
        _row("Открыл дверь", "fact", action="открыть", subject="дверь"),
        _row("взял ключ.", "fact", action="взять", subject="ключ"),
    )
    assert all("fragmentProblem" not in r for r in (first, second))

    for changed in (
        _row(sentence[:-1] + "?", **roles),
        _row(sentence.replace(verb, "уже " + verb), **roles),
        _row(sentence.replace(verb, "знал"), **roles),
        _row(
            sentence.replace(verb, "знал"),
            "knowledge",
            actor=name,
            action="знать",
            subject=body,
        ),
        _row(sentence.replace(name, "Саша"), **roles),
        _row(
            sentence.replace("не ", ""), **{**roles, "subject": body.replace("не ", "")}
        ),
        _row(
            sentence.replace("письмо", "кольцо"),
            **{**roles, "subject": body.replace("письмо", "кольцо")},
        ),
        *(
            _row(sentence, **{**roles, key: value})
            for key, value in {
                "actor": "Саша",
                "speaker": "Саша",
                "action": "подозревать",
                "subject": "письмо",
                "state": "не от него",
                "addressee": "Саше",
            }.items()
        ),
    ):
        mention, missing = review(changed["claim"], changed)
        assert not mention["coveredIds"] and missing["status"] == "missing"

    fact = memory["facts"][0]
    fact["participants"]["speaker"]["basis"] = "unknown"
    assert not review(sentence, complete)[0]["coveredIds"]
    fact["participants"]["speaker"]["basis"] = "direct"
    fact["knowledge"][0]["sinceMs"] += 1
    assert not review(sentence, complete)[0]["coveredIds"]
