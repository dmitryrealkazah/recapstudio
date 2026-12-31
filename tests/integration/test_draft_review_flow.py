import json
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import Files, publish_new
from backend.generation.claim_recheck import _conversation, verify
from backend.generation.dialogue import Json
from backend.generation.draft_review import generate
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.generation.fact_roles import Sources
from backend.generation.facts import generate_facts
from backend.generation.story_memory import assemble
from backend.inference.server import ServerError
from backend.ipc import insight_commands, recheck_commands
from backend.project import Draft, create_project
from tests.integration.test_draft_selection_flow import (
    _separate_threads,
    _series,
    respond,
)
from tests.integration.test_fact_draft_flow import VERSION, _answer, _request, passage
from tests.integration.test_fact_review_flow import _ROLES, _TARGET, _reply
from tests.integration.test_fact_roles_flow import _claim
from tests.integration.test_facts_flow import _reply as fact_reply
from tests.integration.test_facts_flow import _sources
from tests.integration.test_story_selection_flow import _episode

GOAL = {
    "minutes": 2,
    "wordsPerMinute": 60,
    "excludeIds": ["action:v2"],
}


def assert_model_choice(draft: Json) -> None:
    # Не задаём ручной выбор: проверке нужен общий пункт с разными опорами.
    selection = draft["selection"]
    assert not selection["includeIds"]
    assert "action:v4" in selection["requiredIds"]
    assert "action:v4" in selection["mandatoryIds"]
    assert "action:v4" in draft["plan"][1]["selectedActionIds"]


# @verifies REQ-FACT-002
# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    ("name", "quote", "verb", "body"),
    [
        (
            "Лена",
            "Но вот подозреваю, что письмо не от меня.",
            "подозревала",
            "письмо не от неё",
        ),
        ("Михаил", "Я подозреваю, что ключ у меня.", "подозревал", "ключ у него"),
        ("Нина", "Подозреваю, что поезд ушёл.", "подозревает", "поезд ушёл"),
    ],
)
def test_direct_suspicion_covers_only_the_attributed_statement(
    name: str, quote: str, verb: str, body: str
) -> None:
    story, speech = _sources(1)
    segment = speech["segments"][0]
    segment["text"] = quote
    hints = {
        "speakers": [
            dict(
                segment,
                basis="direct",
                status="candidate",
                faceId="p1",
                frameIds=["f0"],
                voice="v",
                name=name,
            )
        ]
    }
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
            hints,
            faces={0: [{"id": "p1", "name": name}]},
            frame_time=lambda key: int(key[1:]) * 40,
            memory_id=VERSION,
        )
    text = f"{name} {verb}, что {body}."

    def write(request: Json) -> Json:
        stage, data = _request(request)
        if stage in ("plan", "recap"):
            return _reply(passage(data, text))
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

    def review(actor: str, kind: str, subject: str) -> list[Json]:
        action = "подозревать" if kind == "suspicion" else "знать"
        sentence = (
            f"{actor} {verb if kind == 'suspicion' else 'точно знает'}, что {subject}."
        )
        draft["recap"][0]["text"] = sentence

        def read(request: Json) -> Json:
            data = json.loads(request["messages"][1]["content"])
            assert data == {"sentences": [{"n": 1, "paragraph": 1, "text": sentence}]}
            roles = {
                **dict.fromkeys(_ROLES, ""),
                "actor": actor,
                "action": action,
                "subject": subject,
            }
            return _reply(
                {"rows": [{"n": 1, "claim": sentence, "kind": kind, "roles": roles}]}
            )

        with patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=read)),
        ):
            return list(
                generate(story, speech, draft, memory, _TARGET, Event(), Mock())["rows"]
            )

    (row,) = review(name, "suspicion", body)
    assert row["status"] == "uncertain" and row["coveredIds"] == ["fact1"]
    for changed in (
        ("Ира", "suspicion", body),
        (name, "knowledge", body),
        (name, "suspicion", "другая вещь"),
        (name, "suspicion", body.replace("не ", "") if "не " in body else "не " + body),
    ):
        mention, missing = review(*changed)
        assert not mention["coveredIds"] and missing["status"] == "missing"
    memory["story"]["characters"].append({"id": "p2", "name": name})
    assert not review(name, "suspicion", body)[0]["coveredIds"]
    memory["story"]["characters"].pop()
    speaker = memory["facts"][0]["participants"]["speaker"]
    speaker["basis"] = "unknown"
    assert not review(name, "suspicion", body)[0]["coveredIds"]
    speaker["basis"] = "direct"
    memory["facts"][0]["knowledge"][0]["sinceMs"] += 1
    assert not review(name, "suspicion", body)[0]["coveredIds"]


def extract(body: Json) -> Json:
    data = json.loads(body["messages"][1]["content"])
    assert set(data) == {"sentences"}
    rows = []
    for s in data["sentences"]:
        assert set(s) == {"n", "text", "paragraph"}
        roles = dict.fromkeys(_ROLES, "")
        if "письмо" in s["text"]:
            roles.update(subject="письмо", action="достать")
        rows.append({"n": s["n"], "claim": s["text"], "kind": "fact", "roles": roles})
    return _reply({"rows": rows})


# @verifies REQ-FACT-007
# @verifies REQ-FACT-008
def test_text_alone_then_plan_in_both_directions() -> None:
    story, speech, memory = _episode()
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        draft = generate_draft(
            story, speech, memory, {}, Event(), Mock(), VERSION, goal=GOAL
        )
    assert_model_choice(draft)
    action = draft["recap"][1]
    assert action["claims"][0]["sourceId"] == "action:v1"
    assert action["text"] == "Достаёт письмо."
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=extract)),
    ):

        def review() -> list[Json]:
            return list(
                generate(story, speech, draft, memory, _TARGET, Event(), Mock())["rows"]
            )

        rows = review()
        assert rows[1]["coveredIds"] == ["action:v4"]
        assert rows[2]["coveredIds"] == ["s1"]
        assert {r["factIds"][0] for r in rows if r["status"] == "missing"} == {
            "action:v1",
            "action:v3",
            "fact1",
        }
        action["text"] = "Извлёк письмо."
        assert review()[1]["coveredIds"] == ["action:v4"]
        action["text"] = "Наступила ночь."
        draft["recap"][2]["text"] = "Вопрос остаётся открытым."
        rows = review()
        assert rows[1]["addition"]
        assert {r["factIds"][0] for r in rows if r["status"] == "missing"} == {
            "action:v1",
            "action:v3",
            "action:v4",
            "fact1",
            "s1",
        }


# @verifies REQ-FACT-003
# @verifies REQ-FACT-004
@pytest.mark.parametrize("with_speech", [False, True])
def test_independent_action_reconstruction_can_disagree_with_memory(
    with_speech: bool,
) -> None:
    story, speech, memory = _episode()
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        draft = generate_draft(
            story, speech, memory, {}, Event(), Mock(), VERSION, goal=GOAL
        )
    assert_model_choice(draft)
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=extract)),
    ):
        rows = generate(story, speech, draft, memory, _TARGET, Event(), Mock())["rows"]
    row = rows[1]
    assert row["status"] == "confirmed"
    if with_speech:
        row["segmentIds"] = ["s0"]

    def chat(body: Json) -> Json:
        parts = body["messages"][1]["content"]
        data = json.loads(parts[0]["text"])
        refs = {"frameIds": ["f4"], "segmentIds": row["segmentIds"]}
        assert data["actionFrameIds"] == ["f4"]
        assert data["targetSegmentIds"] == row["segmentIds"]
        if "review" not in data:
            assert "Достаёт письмо" not in parts[0]["text"]
            assert "review" not in data and "roles" not in data
            assert data["frames"] == [{"frameId": "f4", "timeMs": 160}]
            return _reply(
                {
                    **refs,
                    "explanation": "Это ключ",
                    "basis": "Видны зубцы",
                    "alternative": "Брелок",
                    "certainty": "clear",
                }
            )
        return _reply(
            {
                **refs,
                "comparison": "Не письмо",
                "limitation": "Один кадр",
                "verdict": "conflict",
                "quoteId": "",
            }
        )

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        patch(
            "backend.generation.claim_recheck.claim_frame",
            return_value={"frameId": "f4", "timeMs": 160, "png": "AA=="},
        ),
    ):
        answer = verify(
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
    assert answer["row"]["status"] == "confirmed"
    assert answer["judgement"]["verdict"] == "conflict"
    assert answer["judgement"]["comparison"] == "Не письмо"
    assert answer["primary"]["explanation"] == "Это ключ"
    assert not answer["proposal"]


# @verifies REQ-FACT-002
# @verifies REQ-FACT-003
def test_valid_links_do_not_prove_knowledge_or_a_later_action() -> None:
    story, speech, memory = _episode()

    def write(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "recap" and data["selectedFactIds"]:
            return _reply(
                {
                    "parts": [
                        passage(data, text)["parts"][0]
                        for text in ("Он точно знал о письме.", "Извлёк письмо.")
                    ]
                }
            )
        return respond(body)

    def read(body: Json) -> Json:
        data = json.loads(body["messages"][1]["content"])
        rows = []
        for s in data["sentences"]:
            roles = dict.fromkeys(_ROLES, "")
            knowledge = "знал" in s["text"]
            roles.update(subject="письмо", action="знать" if knowledge else "достать")
            rows.append(
                {
                    "n": s["n"],
                    "claim": s["text"],
                    "kind": "knowledge" if knowledge else "fact",
                    "roles": roles,
                }
            )
        return _reply({"rows": rows})

    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=write)),
    ):
        draft = generate_draft(
            story, speech, memory, {}, Event(), Mock(), VERSION, goal=GOAL
        )
    assert_model_choice(draft)
    validate_draft(draft, VERSION, memory, story, speech, Event(), goal=GOAL)
    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=read))
    ):
        rows = generate(story, speech, draft, memory, _TARGET, Event(), Mock())["rows"]
    assert rows[0]["status"] == "uncertain" and rows[0]["segmentIds"] == ["s0"]
    assert rows[1]["status"] == "uncertain" and not rows[1]["actionFrames"]
    assert rows[2]["coveredIds"] == ["action:v4"]

    def incomplete(body: Json) -> Json:
        result = read(body)
        message = result["choices"][0]["message"]
        data = json.loads(message["content"])
        for row in data["rows"]:
            row["claim"] = row["claim"].replace("точно ", "")
        message["content"] = json.dumps(data)
        return result

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=incomplete)),
        ),
        pytest.raises(ServerError),
    ):
        generate(story, speech, draft, memory, _TARGET, Event(), Mock())


# @verifies REQ-FACT-003
# @verifies REQ-FACT-008
@pytest.mark.parametrize("release", ["early", "late", "shared"])
def test_draft_owner_and_release_blocks_are_independent(
    release: str, tmp_path: Path
) -> None:
    story, speech, memory, edits = _series(3)
    card = edits["scenes"][0]
    edits["scenes"] = [
        {**card, "blocks": card["blocks"][:1]},
        {**card, "blocks": card["blocks"][1:]},
    ]
    fact = memory["facts"][0]
    if release == "early":
        story["events"][1]["frames"] = [{"frameId": "f4", "timeMs": 400}]
        story["events"][2]["frames"] = [{"frameId": "f5", "timeMs": 500}]
        edits["scenes"][1]["blocks"].pop()
        edits["scenes"].append({**card, "blocks": card["blocks"][2:]})
        fact = memory["facts"][2]
        fact["kind"] = "suspicion"
    elif release == "shared":
        fact.update(
            segmentIds=["s0", "s1"], eventIds=["e1", "e2"], endMs=180, revealedMs=180
        )
    else:
        # Эпизод e1 уже закончился, вторая фраза вообще без события.
        story["events"].pop()
        edits["scenes"][1]["blocks"].pop()
        fact.update(segmentIds=["s0", "s2"], endMs=280, revealedMs=280)
    memory = assemble(
        VERSION, story, speech, [fact], Sources(story, speech, None, {}, None), {}
    )

    def write(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "threads":
            return _reply(_separate_threads(data))
        return _reply(_answer(stage, data))

    choice = Mock(
        project=create_project(tmp_path, Draft("Тест", 5)),
        film="film",
        narrative=None,
        question=None,
    )
    choice.scenes.source.key = "source"
    choice.scenes.source.dialogue_id = "d"
    choice.scenes.analysis_id = edits["analysisId"]
    choice.scenes.check.return_value = (story, edits)
    choice.inputs.return_value = Mock(
        story=story, speech=speech, analysis=edits, narrative=None
    )
    record: Json = {
        "summary": {"kind": "facts", "insightId": VERSION},
        "answer": memory,
    }
    record["storyBinding"] = insight_commands.story_binding(choice, {}, record)
    Files(choice.project).put(
        insight_commands.prefix(choice, False) + VERSION, json.dumps(record).encode()
    )

    def publish(fields: Json, chat: object) -> Json:
        choice.insight = insight_commands.request(
            {**fields, "memoryId": VERSION}, "generateInsight"
        )
        with patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ):
            event = recheck_commands.run(choice, "job", Event(), Mock(), publish_new)
        assert event["event"] == "insightReady"
        with patch("backend.generation.dialogue.connect") as offline:
            result = next(insight_commands.records(choice, event["insightId"]))
            offline.assert_not_called()
        return result

    saved = publish({"kind": "draft"}, write)
    draft = saved["answer"]
    validate_draft(draft, VERSION, memory, story, speech, Event(), edits)
    point = draft["recap"][0]
    assert point["sceneIds"] == {"shared": [1, 2], "early": [3], "late": [1]}[release]
    physical = [n for n, s in enumerate(draft["scenes"], 1) for _ in s["blocks"]]
    assert {physical[i - 1] for i in point["blockIds"]} != set(point["sceneIds"])
    report = publish(
        {
            "kind": "draftReview",
            "draftId": saved["summary"]["insightId"],
            "target": _TARGET,
        },
        extract,
    )
    rows = report["answer"]["rows"]
    assert rows[0]["sceneIds"] == point["sceneIds"]
    assert rows[0]["segmentIds"] == fact["segmentIds"]
    for row in rows:
        data, _, limit = _conversation(
            story, speech, draft, draft, memory, row, 10000, Event()
        )
        assert data["targetSegmentIds"] == fact["segmentIds"] and not limit
        if release == "early":
            assert not row["eventIds"] and row["sceneIds"] == [3]
        if release == "shared":
            assert all(s["segmentId"] != "s2" for s in data["speech"])
