from contextlib import nullcontext
from pathlib import Path
from threading import Event
from typing import cast
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import publish_new
from backend.generation.dialogue import Json
from backend.ipc import insight_commands, recheck_commands, scene_commands
from backend.project import Draft, create_project
from tests.integration.test_draft_review_flow import GOAL, assert_model_choice, extract
from tests.integration.test_draft_selection_flow import analysis, respond
from tests.integration.test_fact_review_flow import _TARGET
from tests.integration.test_facts_flow import _fact
from tests.integration.test_facts_flow import _reply as facts_reply
from tests.integration.test_story_selection_flow import _episode


# @verifies REQ-FACT-008
# @verifies REQ-FACT-004
def test_draft_report_is_bound_to_its_own_inputs(tmp_path: Path) -> None:
    story, speech, _ = _episode()
    choice = Mock(
        project=create_project(tmp_path, Draft("Тест", 5)),
        film="film",
        narrative=None,
        question=None,
    )
    choice.scenes.source.key = "source"
    choice.scenes.source.dialogue_id = "d"
    choice.scenes.analysis_id = "edit"
    edits = analysis()
    choice.scenes.check.return_value = (story, edits)
    inputs = recheck_commands.Inputs(
        story, speech, cast(scene_commands.Analysis, edits), None, None
    )
    choice.inputs.return_value = inputs

    def run(fields: Json, stop: Event | None = None) -> Json:
        payload = fields.copy()
        choice.insight = insight_commands.request(payload, "generateInsight")
        assert not payload
        return dict(
            recheck_commands.run(choice, "job", stop or Event(), Mock(), publish_new)
        )

    with (
        patch("backend.generation.facts.connect") as conn,
        patch("backend.project.admission.admit") as admit,
    ):
        admit.return_value.pts = [0, 100, 120, 140, 160]
        admit.return_value.film.source.time_base = 0.001
        admit.return_value.film.source.fps = 25
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _fact()
        )
        memory = run({"kind": "facts"})["insightId"]
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        drafts = [
            run({"kind": "draft", "memoryId": memory, "draftGoal": GOAL})["insightId"]
            for _ in range(2)
        ]
    for key in drafts:
        assert_model_choice(next(insight_commands.records(choice, key))["answer"])
    options = {
        "kind": "draftReview",
        "draftId": drafts[0],
        "memoryId": memory,
        "target": _TARGET,
    }
    with pytest.raises(ValueError):
        run({**options, "narrativeId": "wrong"})
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=extract)),
    ):
        identity = run(options)["insightId"]
        stop = Event()
        stop.set()
        assert run(options, stop)["event"] == "stopped"
        choice.inputs.side_effect = [inputs, None]
        assert run(options)["event"] == "failed"
        choice.inputs.side_effect = None
    with patch("backend.generation.dialogue.connect") as connect:
        report = next(insight_commands.records(choice, identity))
        assert report["summary"]["draftAnalysisId"] == "edit"
        check = {
            **options,
            "kind": "draftVerification",
            "reportId": identity,
            "claimId": report["answer"]["rows"][1]["claimId"],
            "visual": False,
        }
        assert run({**check, "draftId": drafts[1]})["event"] == "failed"
        assert run({**check, "memoryId": "wrong"})["event"] == "failed"
        saved = run(check)
        assert saved["event"] == "insightReady"
        verified = next(insight_commands.records(choice, saved["insightId"]))
        assert verified["answer"]["judgement"]["verdict"] == "uncertain"
        assert not verified["answer"]["proposal"]
        assert len(list(insight_commands.records(choice, None))) == 5
        assert next(insight_commands.records(choice, identity)) == report
        connect.assert_not_called()
        choice.scenes.analysis_id = "other"
        assert not list(insight_commands.records(choice, identity))
        choice.scenes.analysis_id = "edit"
        edits["scenes"][0]["title"] = "Другая редакция"
        with pytest.raises(ValueError):
            next(insight_commands.records(choice, identity))
