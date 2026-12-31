import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import Files, publish_new
from backend.generation.dialogue import Json
from backend.ipc import insight_commands, recheck_commands
from backend.project import Draft, create_project
from tests.integration.test_fact_draft_flow import _answer, _request, passage
from tests.integration.test_fact_review_flow import _ROLES, _TARGET, _reply
from tests.integration.test_fact_roles_flow import _claim
from tests.integration.test_facts_flow import _reply as fact_reply
from tests.integration.test_facts_flow import _sources


# @verifies REQ-FACT-004
# @verifies REQ-FACT-007
def test_correct_only_after_blind_review_and_explicit_accept(tmp_path: Path) -> None:
    story, speech = _sources(1)
    original = "Тревога усилилась."
    fixed = "Тревога миновала."
    speech["segments"][0]["text"] = fixed
    story["events"][0]["text"] = fixed
    choice = Mock(
        project=create_project(tmp_path, Draft("Тест", 5)),
        film="film",
        narrative=None,
        question=None,
    )
    choice.scenes.source.key = "source"
    choice.scenes.source.dialogue_id = "d"
    choice.scenes.analysis_id = None
    inputs = recheck_commands.Inputs(story, speech, None, None, None)
    choice.inputs.return_value = inputs

    def run(fields: Json, stop: Event | None = None) -> Json:
        payload = fields.copy()
        choice.insight = insight_commands.request(payload, "generateInsight")
        assert not payload
        return dict(
            recheck_commands.run(choice, "job", stop or Event(), Mock(), publish_new)
        )

    def read(key: str) -> Json:
        return next(insight_commands.records(choice, key))

    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = fact_reply(
            _claim("s0", fixed, kind="fact", certainty="confirmed", action="миновала")
        )
        memory = run({"kind": "facts"})["insightId"]

    def write(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "recap":
            return _reply(passage(data, original))
        return _reply(_answer(stage, data))

    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=write)),
    ):
        draft = run(
            {
                "kind": "draft",
                "memoryId": memory,
                "draftGoal": {"includeIds": ["fact1"]},
            }
        )["insightId"]
    options = {"memoryId": memory, "draftId": draft}
    calls = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        calls.append(stage)
        if stage == "recap":
            assert (
                data["fragment"] == original[:-1] and data["speech"][0]["text"] == fixed
            )
            return _reply({"text": replacement})
        if stage == "recheck":
            refs = {"segmentIds": ["s0"], "frameIds": []}
            if "review" not in data:
                assert original not in str(data) and "prior" not in data
                return _reply(
                    {
                        **refs,
                        "explanation": fixed,
                        "certainty": "clear",
                        "basis": "Фраза",
                        "alternative": "Нет",
                    }
                )
            retry = "prior" in data
            assert data["review"]["text"] == (fixed if retry else original)
            return _reply(
                {
                    **refs,
                    "verdict": verdict if retry else "conflict",
                    "comparison": "Точная передача" if retry else "Обратный смысл",
                    "limitation": "Только речь",
                    "quoteId": "",
                }
            )
        text = data["sentences"][0]["text"]
        assert data == {"sentences": [{"n": 1, "paragraph": 1, "text": text}]}
        return _reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "kind": "fact",
                        "claim": text,
                        "roles": {
                            **dict.fromkeys(_ROLES, ""),
                            "action": text.split()[-1][:-1],
                        },
                    }
                ]
            }
        )

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        report = run({**options, "kind": "draftReview", "target": _TARGET})["insightId"]
        row, missing = read(report)["answer"]["rows"]
        assert row["status"] == "uncertain" and missing["status"] == "missing"
        options.update(reportId=report, claimId=row["claimId"])
        verification = run(
            {**options, "kind": "draftVerification", "visual": False, "target": _TARGET}
        )["insightId"]
        options.update(verificationId=verification)
        request = {**options, "kind": "draftProposal", "target": _TARGET}
        replacement = "Тревога растёт."
        assert run(request)["event"] == "failed"
        replacement = fixed
        for verdict in ("conflict", "uncertain"):
            assert run(request)["event"] == "failed"
        verdict = "confirmed"
        calls.clear()
        proposal = run(request)["insightId"]
        assert calls == ["recap", "audit", "recheck", "recheck"]
        assert len(list(insight_commands.records(choice, None))) == 5

    # @verifies REQ-GEN-015
    # @verifies REQ-FACT-008
    with patch("backend.generation.dialogue.connect") as offline:
        edit = read(proposal)["answer"]
        assert edit["edit"]["before"] == original and edit["edit"]["after"] == fixed
        assert [r["status"] for r in edit["review"]["rows"]] == ["confirmed"]
        assert edit["confirmation"]["row"] == edit["review"]["rows"][0]
        assert edit["confirmation"]["judgement"]["verdict"] == "confirmed"
        accept = {**options, "kind": "draft", "proposalId": proposal}
        with pytest.raises(ValueError):
            run(accept)
        accept["accept"] = True
        with pytest.raises(ValueError, match="Лишние параметры"):
            recheck_commands.selection(
                choice.project,
                {
                    **accept,
                    "dialogueId": "d",
                    "transcriptId": "t",
                    "mode": "dialogue",
                    "replacement": "Текст клиента.",
                },
                "generateInsight",
            )
        for field in (
            "draftId",
            "verificationId",
            "reportId",
            "claimId",
            "memoryId",
            "proposalId",
        ):
            assert run({**accept, field: "another"})["event"] == "failed"
        stop = Event()
        stop.set()
        assert run(accept, stop)["event"] == "stopped"
        choice.inputs.side_effect = [inputs, None]
        assert run(accept)["event"] == "failed"
        choice.inputs.side_effect = None
        assert len(list(insight_commands.records(choice, None))) == 5
        key = run(accept)["insightId"]
        assert key != draft
        result = read(key)
        assert result["summary"]["proposalId"] == proposal
        assert result["answer"]["recap"][0]["text"] == fixed
        assert read(draft)["answer"]["recap"][0]["text"] == original
        assert read(proposal)["answer"] == edit
        assert run({**accept, "draftId": key})["event"] == "failed"
        offline.assert_not_called()
    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        copy_report = run(
            {
                "kind": "draftReview",
                "draftId": key,
                "memoryId": memory,
                "target": _TARGET,
            }
        )["insightId"]
    with patch("backend.generation.dialogue.connect") as offline:
        assert read(copy_report)["summary"]["draftId"] == key
        assert read(copy_report)["answer"]["rows"][0]["status"] == "confirmed"
        forged = read(proposal)
        saved = insight_commands.dependencies(choice, forged["summary"], inputs)
        changed = deepcopy(forged)
        answer = changed["answer"]
        answer["review"]["rows"][0]["text"] = original
        answer["confirmation"]["row"]["text"] = original
        changed["binding"] = insight_commands.binding(inputs, saved, changed)
        Files(choice.project).put(
            insight_commands.prefix(choice, False) + proposal,
            json.dumps(changed).encode(),
        )
        count = len(list(insight_commands.records(choice, None)))
        with pytest.raises(ValueError, match="Текст строки сверки"):
            read(proposal)
        assert run(accept)["event"] == "failed"
        assert len(list(insight_commands.records(choice, None))) == count
        forged["answer"]["confirmation"]["judgement"]["verdict"] = "uncertain"
        forged["binding"] = insight_commands.binding(inputs, saved, forged)
        Files(choice.project).put(
            insight_commands.prefix(choice, False) + proposal,
            json.dumps(forged).encode(),
        )
        with pytest.raises(ValueError, match="Первоисточник"):
            read(proposal)
        assert run(accept)["event"] == "failed"
        forged["answer"]["edit"]["replacement"] = original
        Files(choice.project).put(
            insight_commands.prefix(choice, False) + proposal,
            json.dumps(forged).encode(),
        )
        with pytest.raises(ValueError, match="содержание проверки"):
            read(key)
        assert run(accept)["event"] == "failed"
        assert read(draft)["answer"]["recap"][0]["text"] == original
        offline.assert_not_called()
