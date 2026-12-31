import json
import re
from contextlib import nullcontext
from copy import deepcopy
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation import draft_correction, draft_review
from backend.generation.claim_recheck import verify
from backend.generation.dialogue import Json
from backend.generation.fact_draft import generate_draft
from tests.integration.test_draft_review_flow import GOAL, assert_model_choice
from tests.integration.test_draft_selection_flow import analysis, respond
from tests.integration.test_fact_draft_flow import VERSION, _request
from tests.integration.test_fact_review_flow import _ROLES, _TARGET, _reply
from tests.integration.test_story_selection_flow import _episode


def _read(data: Json) -> Json:
    assert set(data) == {"sentences"}
    rows = []
    for sentence in data["sentences"]:
        assert set(sentence) == {"text", "paragraph", "n"}
        for part in re.split(", и ", sentence["text"]):
            roles = dict.fromkeys(_ROLES, "")
            if part.startswith(("Берёт", "Подкладывает", "открывает", "Достаёт")):
                action, subject = part.rstrip(".").split(" ", 1)
                roles.update(action=action, subject=subject)
            rows.append(
                {"claim": part, "kind": "fact", "roles": roles, "n": sentence["n"]}
            )
    return _reply({"rows": rows})


# @verifies REQ-FACT-004
# @verifies REQ-FACT-007
def test_action_has_its_own_frame_and_only_one_clause_changes() -> None:
    story, speech, memory = _episode()
    edits = analysis()
    untouched = deepcopy(edits)
    suffix = "и открывает ящик ключом. Достаёт письмо."

    def write(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "recap" and data["selectedActionIds"]:
            return _reply(
                {
                    "parts": [
                        {"sourceId": "action:v1", "text": "Берёт ключ,"},
                        {"sourceId": "action:v3", "text": "и открывает ящик ключом."},
                        {"sourceId": "action:v4", "text": "Достаёт письмо."},
                    ]
                }
            )
        return respond(body)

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
            goal=GOAL,
            analysis=edits,
        )
    assert_model_choice(draft)
    last = draft["recap"][1]["claims"][-1]
    assert last["sourceId"] == "action:v4" and last["frameIds"] == ["f4"]
    original = deepcopy(draft)
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=lambda b: _read(_request(b)[1]))),
    ):
        rows = draft_review.generate(
            story, speech, draft, memory, _TARGET, Event(), Mock()
        )["rows"]
    row = rows[1]
    assert row["status"] == "uncertain" and row["factIds"] == ["action:v1"]
    frame = {"frameId": "f1", "timeMs": 100, "png": "AA=="}
    refs = {"segmentIds": [], "frameIds": ["f1"]}
    with (
        patch("backend.generation.claim_recheck.claim_frame", return_value=frame),
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(
                Mock(
                    chat=Mock(
                        side_effect=[
                            _reply(
                                {
                                    **refs,
                                    "explanation": "Подкладывает ключ",
                                    "basis": "Кадр",
                                    "alternative": "Меняет ключ",
                                    "certainty": "clear",
                                }
                            ),
                            _reply(
                                {
                                    **refs,
                                    "comparison": "Не берёт",
                                    "verdict": "conflict",
                                    "limitation": "Один кадр",
                                    "quoteId": "",
                                }
                            ),
                        ]
                    )
                )
            ),
        ),
    ):
        check = verify(
            Mock(),
            story,
            speech,
            draft,
            draft,
            memory,
            rows,
            row,
            True,
            _TARGET,
            Event(),
            Mock(),
        )
    saved = {
        "draft": {"answer": draft, "summary": {"draftGoal": GOAL}},
        "row": row,
        "rows": rows,
        "verification": check,
        "verificationTarget": _TARGET,
        "verificationVisual": True,
        "memory": memory,
    }

    def rewrite(body: Json) -> Json:
        if body["response_format"]["json_schema"]["name"] == "recheck":
            parts = body["messages"][1]["content"]
            payload = json.loads(parts[0]["text"])
            assert payload["actionFrameIds"] == ["f1"]
            assert parts[-1]["image_url"]["url"].endswith(frame["png"])
            if "review" not in payload:
                assert "prior" not in payload and "Подкладывает" not in str(payload)
                return _reply(check["primary"])
            assert payload["review"]["claim"] == "Подкладывает ключ"
            assert payload["prior"] == check["primary"]
            same = payload["prior"]["explanation"] == "Подкладывает ключ"
            return _reply(
                {
                    **refs,
                    "verdict": "confirmed" if same else "conflict",
                    "comparison": "Виден тот же жест"
                    if same
                    else "Вынимает, а не подкладывает",
                    "limitation": "Один кадр",
                    "quoteId": "",
                }
            )
        stage, data = _request(body)
        if stage == "recap":
            assert data["fragment"] == "Берёт ключ" and not data["speech"]
            assert data["actionFrames"] == [{"frameId": "f1", "timeMs": 100}]
            assert "ящик" not in str(data)
            return _reply({"text": "Подкладывает ключ"})
        return _read(data)

    with (
        patch("backend.generation.claim_recheck.claim_frame", return_value=frame),
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=rewrite)),
        ),
    ):
        proposal = draft_correction.generate(
            Mock(), story, speech, edits, saved, _TARGET, Event(), Mock()
        )
        check["primary"]["explanation"] = "Вынимает ключ"
        check["judgement"]["comparison"] = "Не берёт, а вынимает"
        with pytest.raises(ValueError, match="Первоисточник"):
            draft_correction.generate(
                Mock(), story, speech, edits, saved, _TARGET, Event(), Mock()
            )
    assert proposal["confirmation"]["judgement"]["verdict"] == "confirmed"
    edit = proposal["edit"]
    assert edit["after"] == "Подкладывает ключ, " + suffix
    result, _ = draft_correction.replace(
        saved, edit["replacement"], story, speech, edits, Event()
    )
    assert result["recap"][::2] == draft["recap"][::2]
    assert result["plan"] == draft["plan"] and result["scenes"] == draft["scenes"]
    delta = len("Подкладывает") - len("Берёт")
    for left, right in zip(
        draft["recap"][1]["claims"][1:], result["recap"][1]["claims"][1:], strict=True
    ):
        assert right == {
            **left,
            "start": left["start"] + delta,
            "end": left["end"] + delta,
        }
    assert edits == untouched and draft == original
    with pytest.raises(ValueError, match="бюджет"):
        draft_correction.replace(saved, "слово " * 120, story, speech, edits, Event())
    changed = deepcopy(edits)
    changed["scenes"][0]["title"] = "Новая правка"
    with pytest.raises(ValueError):
        draft_correction.replace(
            saved, edit["replacement"], story, speech, changed, Event()
        )
    check["judgement"]["frameIds"] = []
    with pytest.raises(ValueError, match="опоры"):
        draft_correction.locate(saved)
