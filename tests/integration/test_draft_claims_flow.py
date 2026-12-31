import json
from base64 import b64decode
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.generation import draft_claims, recheck_frames
from backend.generation.dialogue import Json, _Budget
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.generation.fact_roles import Sources
from backend.generation.narrative import draft_passage
from backend.generation.story_memory import assemble
from backend.inference.server import Cancelled, ContextOverflow, ServerError
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg
from tests.integration.test_draft_selection_flow import _series, respond
from tests.integration.test_fact_draft_flow import VERSION, _answer, _request
from tests.integration.test_fact_review_flow import _reply
from tests.integration.test_facts_flow import _sources
from tests.integration.test_story_selection_flow import _episode


# @verifies REQ-FACT-001
# @verifies REQ-PLT-006
def test_question_speaker_is_available_only_with_its_frame() -> None:
    story, speech = _sources(1)
    segment = speech["segments"][0]
    segment["text"] = "Кто отправитель?"
    story["events"][0]["frames"] = [{"frameId": "f4", "timeMs": 160}]
    voices = {
        "speakers": [
            dict(
                segment,
                basis="direct",
                faceId="p1",
                frameIds=["f3"],
                reason="Артикуляция",
            )
        ]
    }
    faces = {3: [{"id": "p1", "name": "Ира"}]}
    links = Sources(story, speech, voices, faces, lambda key: int(key[1:]) * 40)
    memory = assemble(VERSION, story, speech, [], links, faces)
    sources = draft_claims.Sources(memory)
    point: Json = {
        "selectedQuestionIds": ["s0"],
        "selectedActionIds": [],
        "selectedFactIds": [],
    }
    part = {"sourceId": "s0", "text": "Возник вопрос об отправителе."}
    for through in (80, 120, 160):
        point["throughMs"] = through
        options = sources.at(point, {"e1"} if through >= 160 else set())
        answer = draft_claims.assemble([part], options, None)
        claim = answer["claims"][0]
        assert claim["eventIds"] == (["e1"] if through >= 160 else [])
        assert claim["segmentIds"] == ["s0"]
        if through == 80:
            assert (
                not claim["frames"]
                and "p1" not in str(claim)
                and "f3" not in str(claim)
            )
            assert claim["status"]["speaker"]["basis"] == "unknown"
        else:
            assert claim["frames"] == [{"frameId": "f3", "timeMs": 120}]
            assert claim["status"]["speaker"] == links.speaker("s0")
        draft_claims.validate(answer, options, None)
        altered = deepcopy(answer)
        altered["claims"][0]["status"]["speaker"]["characterId"] = "foreign"
        with pytest.raises(ValueError):
            draft_claims.validate(altered, options, None)


# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Олег", "Антон"),
        ("", ""),
        ("Я", "я"),
        ("МЕНЯ", "меня"),
        ("Тобою", "тобою"),
        ("Он", "ОН"),
        ("Нём", "нём"),
        ("ЕЁ", "её"),
        ("Нами", "нами"),
        ("Вам", "вам"),
        ("Их", "их"),
    ],
)
def test_pronoun_needs_same_actor_without_catalogue(left: str, right: str) -> None:
    _, _, memory, _ = _series(2)
    for f, name in zip(memory["facts"], [left, right], strict=True):
        f["roles"]["actor"] = name
        assert not f["participants"]["actor"]["characterId"]
    options = draft_claims.Sources(memory).at(
        {
            "selectedQuestionIds": [],
            "selectedActionIds": [],
            "selectedFactIds": ["fact1", "fact2"],
            "throughMs": 180,
        },
        {"e1", "e2"},
    )
    parts = [
        {"sourceId": "fact1", "text": "Олег взял письмо,"},
        {"sourceId": "fact2", "text": "а он спрятал его."},
    ]
    with pytest.raises(ValueError, match="местоимением"):
        draft_claims.assemble(parts, options, None)
    if left == "Олег":
        options["fact2"]["status"]["roles"]["actor"] = left
        assert (
            draft_claims.assemble(parts, options, None)["claims"][1]["sourceId"]
            == "fact2"
        )


# @verifies REQ-GEN-011
# @verifies REQ-FACT-008
@pytest.mark.parametrize("case", ["unknown", "inside", "reject"])
def test_rewrite_ambiguous_pronoun_with_same_supports(case: str) -> None:
    _, _, memory, _ = _series(2)
    inside = case == "inside"
    quote = "Он снова пришёл в библиотеку."
    memory["facts"][0]["text"] = "Олег ушёл."
    memory["facts"][1]["text"] = quote
    memory["facts"][0]["roles"].update(actor="Олег", action="ушёл")
    memory["facts"][1]["roles"].update(actor="Антон" if inside else "", action="пришёл")
    options = draft_claims.Sources(memory).at(
        {
            "selectedQuestionIds": [],
            "selectedActionIds": [],
            "selectedFactIds": ["fact1", "fact2"],
            "throughMs": 180,
        },
        {"e1", "e2"},
    )
    first = {"sourceId": "fact1", "text": "Олег ушёл."}
    previous = draft_claims.assemble([first], options, None)["claims"][0]
    if not inside:
        del options["fact1"]
    data: Json = {
        "memoryId": "memory-test",
        "selectedFactIds": list(options),
        "supports": [draft_claims.support(row) for row in options.values()],
        "plan": quote,
        "speech": [{"segmentId": "s1", "text": quote}],
        "facts": memory["facts"] if inside else memory["facts"][1:],
        "names": [],
        "previous": None if inside else first["text"],
    }
    fixed = (
        "Антон снова пришёл в библиотеку."
        if inside
        else "Снова состоялся визит в библиотеку."
    )
    requests: list[Json] = []

    def chat(body: Json) -> Json:
        _, payload = _request(body)
        assert payload == {**data, "previous": None if requests else data["previous"]}
        system = body["messages"][0]["content"]
        assert ("Не начинай ни одну часть" in system) == bool(requests)
        requests.append(body)
        text = "А затем он снова пришёл в библиотеку." if inside else quote
        if len(requests) > 1 and case != "reject":
            text = fixed
        parts = [first] if inside else []
        return _reply({"parts": [*parts, {"sourceId": "fact2", "text": text}]})

    def run(limits: _Budget) -> Json:
        return draft_passage(
            Mock(chat=chat),
            Event(),
            "recap",
            limits,
            data,
            options,
            None if inside else previous,
        )

    if case == "reject":
        with pytest.raises(ServerError) as error:
            run(_Budget())
        assert isinstance(error.value.__cause__, draft_claims.AmbiguousPronoun)
        assert len(requests) == 3
        last = requests[-1]
        size = sum(len(m["content"].encode()) for m in last["messages"])
        size += len(json.dumps(last["response_format"]).encode()) + 512
        limits = Mock(target=None)
        limits.input_budget.return_value = size - 1
        with pytest.raises(ContextOverflow):
            run(limits)
        assert len(requests) == 3
        return
    result = run(_Budget())
    assert len(requests) == 2
    assert result["claims"][-1]["text"] == fixed
    assert [draft_claims.support(c) for c in result["claims"]] == data["supports"]
    draft_claims.validate(result, options, None if inside else previous)


# @verifies REQ-PLT-002
def test_legacy_recap_retry_keeps_text_contract() -> None:
    server = Mock()
    server.chat.side_effect = [
        _reply({"text": "Без точки"}),
        _reply({"text": "Стемнело."}),
    ]
    result = draft_passage(
        server, Event(), "recap", _Budget(), {"memoryId": "memory-test"}
    )
    assert result == {"text": "Стемнело."}
    assert server.chat.call_count == 2
    for call in server.chat.call_args_list:
        assert "Не начинай ни одну часть" not in call.args[0]["messages"][0]["content"]


# @verifies REQ-PLT-006
@pytest.mark.parametrize(
    ("report", "wrong", "right"),
    [
        ("rumor", "Олега обвинили в краже.", "По слухам, Олег украл письмо."),
        ("accusation", "По слухам, Олег украл письмо.", "Олега обвинили в краже."),
    ],
)
def test_rumor_and_accusation_are_not_interchangeable(
    report: str, wrong: str, right: str
) -> None:
    _, _, memory, _ = _series(1)
    memory["facts"][0]["report"] = report
    options = draft_claims.Sources(memory).at(
        {
            "selectedQuestionIds": [],
            "selectedActionIds": [],
            "selectedFactIds": ["fact1"],
            "throughMs": 80,
        },
        {"e1"},
    )
    with pytest.raises(ValueError, match="статус"):
        draft_claims.assemble([{"sourceId": "fact1", "text": wrong}], options, None)
    assert (
        draft_claims.assemble([{"sourceId": "fact1", "text": right}], options, None)[
            "text"
        ]
        == right
    )


# @verifies REQ-GEN-008
# @verifies REQ-FACT-008
@pytest.mark.parametrize("case", ["exact", "first", "last", "cancel", "sentences"])
def test_recap_reserves_the_next_paragraph_without_cutting_claims(case: str) -> None:
    story, speech, memory, edits = _series(2)
    card = edits["scenes"][0]
    edits["scenes"] = [{**card, "blocks": [block]} for block in card["blocks"]]
    goal = {"minutes": 1, "wordsPerMinute": 8}
    stop = Event()
    attempts = []
    first = "Пассажир долго ждал свой поезд на платформе."

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "boundaries":
            return _reply({"ends": {f"s{s[0]}": 1 for s in data["scenes"]}})
        if stage != "recap":
            return _reply(_answer(stage, data))
        sid = data["supports"][0]["sourceId"]
        attempts.append(sid)
        if sid == "fact1":
            assert data["targetWords"] == 4
            if case == "sentences":
                return _reply(
                    {
                        "parts": [
                            {"sourceId": sid, "text": t}
                            for t in (
                                "Стемнело.",
                                "Пассажир ждал.",
                                "Поезд задержался.",
                                "Рассвело.",
                            )
                        ]
                    }
                )
            if len(attempts) > 1:
                assert "не более 7 слов" in body["messages"][0]["content"]
                if case == "cancel":
                    stop.set()
            text = "Вчера " + first if case == "first" or len(attempts) == 1 else first
        else:
            assert data["targetWords"] == 1
            text = "Поезд прибыл." if case == "last" else "Рассвело."
        return _reply({"parts": [{"sourceId": sid, "text": text}]})

    def run() -> Json:
        return generate_draft(
            story, speech, memory, {}, stop, Mock(), VERSION, analysis=edits, goal=goal
        )

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        if case == "cancel":
            with pytest.raises(Cancelled):
                run()
            assert attempts == ["fact1"] * 2
            return
        if case != "exact":
            message = "неверный ответ" if case == "sentences" else "бюджет слов"
            with pytest.raises(ServerError, match=message):
                run()
            assert attempts == (
                ["fact1"] * 2 + ["fact2"] * 3 if case == "last" else ["fact1"] * 3
            )
            return
        answer = run()
    assert attempts == ["fact1", "fact1", "fact2"]
    assert [p["text"] for p in answer["recap"]] == [first, "Рассвело."]
    validate_draft(answer, VERSION, memory, story, speech, Event(), edits, goal)
    last = answer["recap"][-1]
    last["text"] = "Поезд прибыл."
    last["claims"][0].update(text=last["text"], end=len(last["text"]))
    with pytest.raises(ValueError, match="превышает бюджет слов"):
        validate_draft(answer, VERSION, memory, story, speech, Event(), edits, goal)


# @verifies REQ-PLT-002
# @verifies REQ-FACT-008
def test_two_sources_in_one_sentence_and_old_draft() -> None:
    story, speech, memory = _episode()

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "recap" and "action:v4" in data["actionIds"]:
            schema = body["response_format"]["json_schema"]["schema"]
            part = schema["properties"]["parts"]["items"]
            assert part["required"] == ["text", "sourceId"]
            assert part["properties"]["sourceId"]["enum"] == [
                s["sourceId"] for s in data["supports"]
            ]
            return _reply(
                {
                    "parts": [
                        {"sourceId": "action:v3", "text": "Ящик открыли ключом 🗝,"},
                        {"sourceId": "action:v4", "text": "а затем достали письмо."},
                    ]
                }
            )
        return respond(body)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        answer = generate_draft(
            story,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            goal={"theme": "Письмо"},
        )
    assert answer["claimsVersion"] == 1
    point = next(p for p in answer["recap"] if "action:v4" in p["actionIds"])
    first, second = point["claims"]
    assert first["frameIds"] == ["f3"] and second["frameIds"] == ["f4"]
    assert first["segmentIds"] == second["segmentIds"] == []
    assert point["text"][second["start"] : second["end"]] == "а затем достали письмо."
    assert first["end"] + 1 == second["start"]
    options = draft_claims.Sources(memory).at(point, {"v1", "v2", "v3", "v4"})
    with pytest.raises(ValueError, match="последовательность"):
        draft_claims.assemble(
            [{"sourceId": c["sourceId"], "text": c["text"]} for c in (second, first)],
            options,
            None,
        )
    question = answer["recap"][-1]["claims"][0]
    assert question["status"]["kind"] == "question"
    assert question["status"]["speaker"]["basis"] == "unknown"
    assert question["segmentIds"] == ["s1"] and not question["frames"]
    edits: list[Json] = [
        {"start": True},
        {"frameIds": ["f3"]},
        {"sourceId": "action:v1"},
        {"status": {"kind": "mixed"}},
        {"text": "Нет письма."},
        {"frames": []},
    ]
    for edit in edits:
        original = deepcopy(second)
        second.update(edit)
        with pytest.raises(ValueError):
            validate_draft(answer, VERSION, memory, story, speech, Event())
        second.update(original)
    del point["claims"]
    with pytest.raises(ValueError):
        validate_draft(answer, VERSION, memory, story, speech, Event())
    del answer["claimsVersion"]
    with pytest.raises(ValueError):
        validate_draft(answer, VERSION, memory, story, speech, Event())
    for row in answer["recap"]:
        row.pop("claims", None)
    validate_draft(answer, VERSION, memory, story, speech, Event())
    assert all("claims" not in p for p in answer["recap"])


# @verifies REQ-PLT-006
@pytest.mark.parametrize(
    "bad",
    [
        {"segmentIds": ["s0"]},
        {"frameIds": ["f2"]},
        {"sourceId": "foreign"},
        {"segmentIds": [], "frameIds": ["f1"]},
        {"sourceId": None},
        {"start": 0},
    ],
)
def test_model_cannot_override_visual_source(bad: Json) -> None:
    episode = _episode()
    attempts = 0

    def chat(body: Json) -> Json:
        nonlocal attempts
        stage, data = _request(body)
        if stage == "recap" and data["actionIds"]:
            attempts += 1
            assert "Не начинай ни одну часть" not in body["messages"][0]["content"]
            return _reply(
                {"parts": [{"sourceId": "action:v1", "text": "Подложили ключ.", **bad}]}
            )
        return respond(body)

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        pytest.raises(ServerError),
    ):
        generate_draft(*episode, {}, Event(), Mock(), VERSION, goal={"theme": "Письмо"})
    assert attempts == 3


# @verifies REQ-FACT-001
# @verifies REQ-PLT-006
def test_rumor_before_confirmation_and_changed_polarity() -> None:
    story, speech, base, _ = _series(2)
    for segment, f, phrase in zip(
        speech["segments"],
        base["facts"],
        ["По слухам, поезд не пришёл.", "Поезд не пришёл."],
        strict=True,
    ):
        segment["text"] = phrase
        f.update(text=phrase, kind="fact", certainty="confirmed")
        f["roles"]["action"] = "не пришёл"
    memory = assemble(
        VERSION,
        story,
        speech,
        base["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(
            Mock(chat=lambda body: _reply(_answer(*_request(body))))
        ),
    ):
        answer = generate_draft(
            story,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            goal={"includeIds": ["fact1", "fact2"]},
        )
    early, late = (p["claims"][0] for p in answer["recap"])
    assert early["status"]["report"] == "rumor"
    assert early["status"]["certainty"] == "reported"
    assert late["status"]["certainty"] == "confirmed"
    for point, text in zip(
        answer["recap"], ("Поезд не пришёл.", "Поезд пришёл."), strict=True
    ):
        row = point["claims"][0]
        options = draft_claims.Sources(memory).at(point, set(row["eventIds"]))
        with pytest.raises(ValueError):
            draft_claims.assemble(
                [{"sourceId": row["sourceId"], "text": text}],
                options,
                None,
            )


# @verifies REQ-FACT-008
def test_single_frame_pts_and_cancellation() -> None:
    stop = Event()
    video = Mock(pts=[30, 75, 120])
    video.film.source.time_base = 0.001
    ref = {"frameId": "f1", "timeMs": 45}
    project = Mock()
    with (
        patch.object(recheck_frames, "admit", return_value=video),
        patch.object(recheck_frames, "_check_film"),
        patch.object(
            recheck_frames, "decode", return_value=(p for p in [(1, b"abc")])
        ) as decode,
    ):
        with pytest.raises(ValueError):
            recheck_frames.claim_frame(project, {**ref, "timeMs": 75}, stop)
        decode.assert_not_called()
        assert recheck_frames.claim_frame(project, ref, stop) == {
            **ref,
            "original": True,
            "png": "YWJj",
        }
        assert decode.call_args.args[1] == [1]
        stop.set()
        with pytest.raises(Cancelled):
            recheck_frames.claim_frame(project, ref, stop)
        decode.assert_called_once()


# @verifies REQ-FACT-008
def test_claim_preview_matches_only_requested_pts(tmp_path: Path) -> None:
    film = tmp_path / "source.mkv"
    ffmpeg(
        "-itsoffset",
        "1.2",
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=3,drawbox=x=0:y=0:w=320:h=180:color=red:t=fill:enable='eq(n,40)'",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Кадр вопроса", 5, film))
    frame = recheck_frames.claim_frame(
        project, {"frameId": "f40", "timeMs": 1600}, Event()
    )
    pixels = cv2.imdecode(
        np.frombuffer(b64decode(frame["png"]), np.uint8), cv2.IMREAD_COLOR
    )
    assert pixels is not None
    blue, _, red = pixels[90, 160]
    assert red > 230 and blue < 20
