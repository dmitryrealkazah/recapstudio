"""Память на синтетической дорожке, без запуска моделей."""

import json
import os
from copy import deepcopy
from pathlib import Path
from threading import Event
from typing import Literal
from unittest.mock import Mock, patch

import pytest

from backend.cast import store
from backend.contracts.generation import SpeechSource
from backend.generation.dialogue import Json
from backend.generation.fact_roles import FrameGrid
from backend.generation.facts import generate_facts, relevant
from backend.inference.server import ServerError
from backend.ipc import insight_commands, recheck_commands
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg
from tests.integration.test_facts_flow import _fact, _reply, _sources


def _claim(
    key: str,
    text: str,
    *,
    kind: str = "belief",
    certainty: str = "reported",
    time: str = "",
    **roles: str,
) -> Json:
    return _fact(
        text=text,
        segmentIds=[key],
        kind=kind,
        roles={**dict.fromkeys(_fact()["roles"], ""), **roles},
        evidence={
            "speaker": key,
            "actor": key if roles.get("actor") else "",
            "subject": key if roles.get("subject") else "",
            "addressee": key if roles.get("addressee") else "",
            "time": time,
            "certainty": certainty,
        },
    )


# @verifies REQ-FACT-001
# @verifies REQ-FACT-006
def test_catalogue_and_unreferenced_phrase(tmp_path: Path) -> None:
    film = tmp_path / "Эпизод.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=4",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story, speech = _sources(2)
    story.update({"mode": "characters", "streamIndex": 0, "voiceModel": "community"})
    first, second = speech["segments"]
    first["text"] = "Оля, Алла беременна."
    second["text"] = "Вчера Алла угрожала мне."
    faces = [
        {
            "frame": i,
            "faceId": f"f{i}:{n}",
            "groupId": f"P00{n}",
            "timeMs": i * 40,
            "box": [0.2 * n, 0.2, 0.15, 0.3],
            "quality": 0.8,
            "jpeg": "YWJj",
        }
        for i, n in ((0, 1), (1, 2), (1, 3), (3, 1))
    ]
    store.save(project, store.film_key(project), faces, Event(), os.replace)
    version = store.cast_id(project)
    assert version
    store.automate(
        project,
        version,
        os.replace,
        names={},
        dialogues={
            "voiceModel": "community",
            "transcriptId": "t",
            "streamIndex": 0,
            "speakers": [
                dict(
                    seg,
                    basis="direct",
                    status="candidate",
                    faceId="P001",
                    frameIds=[frame],
                    reason="Совпадает артикуляция",
                    name="Чужое имя",
                )
                for seg, frame in zip(speech["segments"], ["f0", "f3"], strict=True)
            ],
        },
    )
    for gid, name in (("P001", "Секрет"), ("P002", "Оля"), ("P003", "Алла")):
        store.edit(
            project,
            {
                "castId": store.cast_id(project),
                "action": "rename",
                "id": gid,
                "name": name,
            },
        )
    (story["castId"], _), voices = store.story_sources(project, speech)
    assert voices
    story["events"][0]["speakers"] = [voices.sources["s0"]]
    story["events"][0]["frames"] = [{"frameId": "f1", "timeMs": 40}]
    inputs = recheck_commands.Inputs(story, speech, None, None, None)
    initial = deepcopy(inputs)
    choice = Mock(project=project)
    options = {"kind": "facts", "target": None}
    pregnancy = _claim(
        "s0", first["text"], addressee="Оля", subject="Алла", state="беременна"
    )
    threat = _claim(
        "s1",
        second["text"],
        actor="Алла",
        subject="мне",
        action="угрожать",
        time="Вчера",
    )
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.return_value = _reply(pregnancy, threat)
        memory = insight_commands.generate(choice, inputs, options, {}, Event(), Mock())
        payload = chat.call_args.args[0]["messages"][1]["content"]
        assert "Версия хронологии" not in payload and "Секрет" not in payload
        assert json.loads(payload)["speech"][1]["basis"] == "direct"
        assert inputs == initial and "Секрет" not in str(memory)
        a, b = memory["facts"]
        assert {k: p["characterId"] for k, p in a["participants"].items()} == {
            "speaker": "P001",
            "addressee": "P002",
            "subject": "P003",
            "actor": "",
        }
        assert a["roles"]["state"] == "беременна" and a["eventTime"] is None
        assert a["eventIds"] == ["e1"]
        assert {f["frameId"]: f["timeMs"] for f in a["frames"]} == {"f0": 0, "f1": 40}
        assert b["eventIds"] == [] and b["frames"] == [
            {"frameId": "f3", "timeMs": 120, "segmentIds": ["s1"], "eventIds": []}
        ]
        assert b["participants"]["speaker"]["characterId"] == "P001"
        assert b["participants"]["actor"]["characterId"] == "P003"
        assert b["participants"]["subject"]["characterId"] == "P001"
        assert (
            b["eventTime"] == {"segmentId": "s1", "text": "Вчера"}
            and b["revealedMs"] == 180
        )
        assert b["certainty"] == "reported"
        store.edit(
            project,
            {
                "castId": story["castId"],
                "action": "rename",
                "id": "P003",
                "name": "Другая",
            },
        )
        with pytest.raises(ValueError, match="Каталог"):
            insight_commands.generate(choice, inputs, options, {}, Event(), Mock())
        chat.assert_called_once()


# @verifies REQ-FACT-003
# @verifies REQ-FACT-001
@pytest.mark.parametrize("state", ["", "отец"])
def test_distinct_knowledge_and_unnamed_participants(state: str) -> None:
    story, speech = _sources(3)
    rows: list[Json] = []
    for i, text in enumerate(("Я подозреваю, что ты отец.", "Ты отец?", "Да, я отец.")):
        seg = speech["segments"][i]
        seg["text"] = text
        rows.append(
            dict(
                seg,
                basis="direct",
                faceId="P002" if i == 2 else "P001",
                voice="",
                status="candidate",
                name="",
                frameIds=[f"f{i}"],
            )
        )
    hints = {"speakers": rows}
    faces = {i: [{"id": r["faceId"], "name": ""}] for i, r in enumerate(rows)}
    suspicion = _claim(
        "s0",
        rows[0]["text"],
        kind="suspicion",
        actor="Я",
        subject="ты",
        action="подозревать",
        state=state,
    )
    suspicion["knownBy"] = ["Я"]
    question = _claim(
        "s1",
        rows[1]["text"],
        kind="uncertain",
        subject="Ты",
        addressee="Ты",
        state="отец",
    )
    question["segmentIds"].append("s2")
    admission = _claim(
        "s2",
        rows[2]["text"],
        kind="knowledge",
        certainty="admission",
        speaker="я",
        subject="я",
        state="отец",
    )
    admission["knownBy"] = ["я"]
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = _reply(
            suspicion, question, admission
        )
        memory = generate_facts(
            story, speech, None, Event(), Mock(), hints, faces=faces
        )
    a, b, c = memory["facts"]
    assert relevant(memory, 1, 279) == [a]
    assert a["knowledge"] == [
        {"kind": "suspicion", "person": "Я", "characterId": "P001", "sinceMs": 80}
    ]
    assert not a["participants"]["subject"]["characterId"]
    assert a["kind"] == "suspicion" and a["roles"]["subject"] == "ты"
    assert a["participants"]["actor"]["characterId"] == "P001"
    assert b["participants"]["addressee"]["characterId"] == "P002"
    assert b["participants"]["subject"]["replyId"] == "s2"
    assert c["certainty"] == "admission" and c["kind"] == "knowledge"
    assert c["roles"]["speaker"] == "я"
    assert c["participants"]["speaker"]["characterId"] == "P002"
    assert c["knowledge"] == [
        {"kind": "knowledge", "person": "я", "characterId": "P002", "sinceMs": 280}
    ]
    assert c["eventTime"] is None


# @verifies REQ-FACT-006
# @verifies REQ-FACT-008
def test_profile_is_not_a_visible_actor_or_a_selected_variant() -> None:
    story, speech = _sources(1)
    seg = speech["segments"][0]
    seg["text"] = "Оля, Алла ушла."
    event = story["events"][0]
    event["speakers"] = [
        SpeechSource(
            **seg,
            basis="profile",
            faceId="P001",
            frameIds=["f2"],
            name="Скрыто",
            reason="Голос вне кадра",
        )
    ]
    event["characters"] = [{"id": "P002", "name": "Оля"}]
    faces = {
        1: [{"id": "P001", "name": "Скрыто"}],
        2: [
            {"id": "P002", "name": "Оля"},
            {"id": "P003", "name": "Алла"},
            {"id": "P004", "name": "Алла"},
        ],
    }
    selected = {
        "speakers": [
            dict(
                seg,
                voice="v1",
                basis="unknown",
                faceId="",
                frameIds=[],
                status="unknown",
            )
        ]
    }
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.return_value = _reply(
            _claim("s0", seg["text"], speaker="Оля", actor="Алла", action="уйти")
        )
        row = generate_facts(story, speech, None, Event(), Mock(), faces=faces)[
            "facts"
        ][0]
        assert row["participants"]["speaker"]["basis"] == "profile"
        assert not row["roles"]["speaker"] and "Скрыто" not in str(row)
        assert not row["participants"]["actor"]["characterId"]
        alternative = generate_facts(
            story, speech, None, Event(), Mock(), selected, faces=faces
        )["facts"][0]
        assert not alternative["participants"]["speaker"]["characterId"]
        assert not alternative["frames"]
        for bad in (
            {"text": "Иное"},
            {"endMs": 81},
            {"faceId": "P404"},
            {"frameIds": ["f3"]},
            {"frameIds": ["f2", "f2"]},
            {"segmentId": "other"},
            {
                "basis": "direct",
                "status": "candidate",
                "faceId": "P001",
                "frameIds": ["f2"],
            },
            {
                "basis": "profile",
                "status": "candidate",
                "faceId": "P001",
                "voice": "v1",
            },
        ):
            broken = {"speakers": [{**selected["speakers"][0], **bad}]}
            with pytest.raises(ValueError):
                generate_facts(
                    story, speech, None, Event(), Mock(), broken, faces=faces
                )
        assert chat.call_count == 2


# @verifies REQ-FACT-008
def test_invalid_event_references_fail_before_inference() -> None:
    story, speech = _sources(1)
    event = story["events"][0]
    with patch("backend.generation.facts.connect") as conn:
        for ids in (["foreign"], ["s0", "s0"]):
            event["segmentIds"] = ids
            with pytest.raises(ValueError):
                generate_facts(story, speech, None, Event(), Mock())
        event["segmentIds"] = ["s0"]
        event["frames"] = [{"frameId": "f1", "timeMs": 42}]
        with pytest.raises(ValueError, match="Время кадра"):
            generate_facts(
                story, speech, None, Event(), Mock(), frame_time=lambda _: 40
            )
        story["events"].append(event)
        with pytest.raises(ValueError, match="повторная"):
            generate_facts(story, speech, None, Event(), Mock())
        conn.assert_not_called()


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    "bad,reason",
    [
        ({"speaker": ""}, "ссылка роли в evidence отсутствует в segmentIds"),
        ({"subject": "s1"}, "ссылка роли в evidence отсутствует в segmentIds"),
        ({"actor": "P001"}, "ссылка роли в evidence отсутствует в segmentIds"),
        ({"time": "вчера"}, "нет дословной цитаты времени в segmentIds"),
        ({"time": "кажет"}, "нет дословной цитаты времени в segmentIds"),
        ({"time": "чужой текст модели"}, "нет дословной цитаты времени в segmentIds"),
    ],
)
def test_role_needs_an_issued_source(bad: Json, reason: str) -> None:
    story, speech = _sources(2)
    speech["segments"][1]["text"] = "Вчера."
    claim = _claim("s0", "Ира", addressee="Ира", action="звать")
    claim["evidence"].update(bad)
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = _reply(claim)
        with pytest.raises(ServerError) as error:
            generate_facts(story, speech, None, Event(), Mock())
    assert (
        str(error.value)
        == f"Неверный ответ модели при извлечении фактов, фразы 1–1: {reason}."
    )


# @verifies REQ-FACT-001
# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "split,quote", [(True, "Всю мою жизнь"), (False, "всю мою жизнь")]
)
def test_event_time_keeps_original_case_and_own_source(split: bool, quote: str) -> None:
    story, speech = _sources(2 if split else 1)
    first = speech["segments"][0]
    first["segmentId"] = "s529"
    first["text"] = "Всю мою жизнь"
    story["events"][0]["segmentIds"] = ["s529"]
    if split:
        speech["segments"][1]["segmentId"] = "s530"
        speech["segments"][1]["text"] = "Мне считал за идиота"
    before = deepcopy(speech)
    speaker = speech["segments"][-1]
    claim = _claim(speaker["segmentId"], speaker["text"], action="считать", time=quote)
    claim["segmentIds"] = [s["segmentId"] for s in speech["segments"]]
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.return_value = _reply(claim)
        (row,) = generate_facts(story, speech, None, Event(), Mock())["facts"]
        chat.assert_called_once()
    assert speech == before
    assert row["eventTime"] == {"segmentId": "s529", "text": "Всю мою жизнь"}
    assert row["participants"]["speaker"]["segmentId"] == speaker["segmentId"]
    assert row["revealedMs"] == speaker["endMs"]


# @verifies REQ-FACT-001
def test_ambiguous_time_requires_clarification_not_an_arbitrary_source() -> None:
    story, speech = _sources(2)
    speech["segments"][0]["text"] = "Вчера он уехал."
    speech["segments"][1]["text"] = "И я вчера уехал."
    claim = _claim("s1", "Я уехал.", action="уехать", time="вчера")
    claim["segmentIds"] = ["s0", "s1"]
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(claim),
            _reply({**claim, "evidence": {**claim["evidence"], "time": ""}}),
        ]
        (row,) = generate_facts(story, speech, None, Event(), Mock())["facts"]
        assert row["eventTime"] is None
        retry = chat.call_args.args[0]["messages"][0]["content"]
        assert (
            'evidence.time=""' in retry
            and "обрывок" in retry
            and '{"facts":[]}' in retry
        )


# @verifies REQ-FACT-001
def test_repeated_time_on_one_fragment_has_safe_diagnostic() -> None:
    story, speech = _sources(1)
    speech["segments"][0]["text"] = "Вчера, вчера."
    claim = _claim("s0", "Вчера.", kind="uncertain", time="Вчера")
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.return_value = _reply(claim)
        with pytest.raises(
            ServerError, match="неоднозначная цитата времени в segmentIds"
        ):
            generate_facts(story, speech, None, Event(), Mock())
        chat.side_effect = [_reply(claim), _reply()]
        assert generate_facts(story, speech, None, Event(), Mock()) == {"facts": []}


def _saved(quote: str, *rows: Json) -> list[Json]:
    story, speech = _sources(1)
    seg = speech["segments"][0]
    seg["text"] = quote
    hints = {
        "speakers": [
            dict(seg, basis="direct", faceId="P001", frameIds=["f0"], voice="v1")
        ]
    }
    faces = {
        0: [
            {"id": "P001", "name": ""},
            {"id": "P002", "name": "Оля"},
            {"id": "P003", "name": "Алла"},
        ]
    }
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = _reply(*rows)
        memory = generate_facts(
            story, speech, None, Event(), Mock(), hints, faces=faces
        )
    saved: list[Json] = json.loads(json.dumps(memory))["facts"]
    return saved


# @verifies REQ-FACT-001
# @verifies REQ-FACT-006
def test_full_voice_map_is_private_and_suspicion_survives_a_label() -> None:
    story, speech = _sources(2)
    first, second = speech["segments"]
    first["text"] = "Но вот подозреваю, что ребенок не от меня"
    second["text"] = "Он понял, что ошибся."
    label = "SPEAKER_05"
    hints = {
        "speakers": [
            dict(
                first,
                voice=label,
                basis="direct",
                status="candidate",
                name="Секрет",
                faceId="P001",
                frameIds=["f0"],
                reason="Совпадает артикуляция",
            ),
            dict(
                second,
                voice="SPEAKER_07",
                basis="narrator",
                status="narrator",
                faceId="",
                frameIds=[],
                name="",
            ),
        ]
    }
    faces = {0: [{"id": "P001", "name": "Секрет"}]}
    claim = _claim(
        "s0",
        f"{label} подозревает, что ребёнок не от него",
        kind="suspicion",
        speaker=label,
        actor=label,
        subject="ребенок",
        action=f"не быть ребёнком {label}",
    )
    claim["knownBy"] = [label]
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.return_value = _reply(claim)
        memory = generate_facts(
            story, speech, None, Event(), Mock(), hints, faces=faces
        )
        chat.assert_called_once()
        payload = json.loads(chat.call_args.args[0]["messages"][1]["content"])
        assert payload["speech"] == [
            {**first, "basis": "direct", "narrator": False},
            {**second, "basis": "narrator", "narrator": True},
        ]
        assert "Секрет" not in str(memory) and label not in str(memory)
        (row,) = memory["facts"]
        assert row["text"] == first["text"]
        assert row["kind"] == "suspicion" and row["certainty"] == "uncertain"
        assert row["roles"]["action"] == "подозревать"
        assert row["participants"]["actor"]["characterId"] == "P001"
        assert row["participants"]["actor"]["segmentId"] == "s0"
        assert row["knowledge"] == [
            {
                "kind": "suspicion",
                "person": "говорящий",
                "characterId": "P001",
                "sinceMs": 80,
            }
        ]
        assert row["knownBy"] == ["говорящий"] and not relevant(memory, 1, 79)
        chat.return_value = _reply({**claim, "knownBy": ["SPEAKER_07"]})
        with pytest.raises(ServerError, match="неизвестная метка голоса"):
            generate_facts(story, speech, None, Event(), Mock(), hints, faces=faces)


# @verifies REQ-FACT-001
# @verifies REQ-FACT-006
def test_suspicion_uses_only_direct_quote_after_invented_names() -> None:
    quote = "Но вот подозреваю, что ребенок не от меня"
    first = _claim(
        "s0",
        "Собеседник подозревает, что ребёнок Аллы не от него",
        kind="suspicion",
        speaker="Собеседник (s0)",
        actor="я",
        subject="ребенок",
        action="быть",
        state="не от меня",
    )
    first["knownBy"] = ["я"]
    first["evidence"].update(actor="", subject="")
    second = _claim(
        "s0",
        "Максим подозревает, что ребёнок не от него",
        kind="suspicion",
        speaker="Максим",
        actor="Максим",
        subject="ребёнок",
        action="подозревать",
    )
    second["knownBy"] = ["Максим"]
    for row in _saved(quote, first, second):
        assert row["text"] == quote and row["kind"] == "suspicion"
        assert row["certainty"] == "uncertain" and not row["important"]
        assert row["roles"] == {
            "speaker": "говорящий",
            "actor": "говорящий",
            "subject": "",
            "addressee": "",
            "state": "",
            "action": "подозревать",
        }
        assert row["participants"]["actor"]["characterId"] == "P001"
        assert row["knownBy"] == ["говорящий"]
        assert row["knowledge"] == [
            {
                "kind": "suspicion",
                "person": "говорящий",
                "characterId": "P001",
                "sinceMs": 80,
            }
        ]
        assert (
            not row["eventTime"] and "Максим" not in str(row) and "Аллы" not in str(row)
        )


# @verifies REQ-FACT-003
@pytest.mark.parametrize("invented", ["text", "actor", "conflict"])
def test_only_suspicion_survives_bad_name_or_conflicting_roles(invented: str) -> None:
    quote = "Я подозреваю, что вчера Оля потеряла ключ."
    claim = _claim(
        "s0",
        "Пётр подозревает Олю." if invented == "text" else quote,
        kind="suspicion",
        certainty="confirmed",
        time="вчера",
        speaker="Оля" if invented == "conflict" else "",
        actor="Пётр" if invented == "actor" else "Оля",
        subject="Оля",
        action="потерять",
        state="вчера",
    )
    claim["knownBy"] = ["Оля"]
    (row,) = _saved(quote, claim)
    assert row["text"] == quote and row["eventTime"] is None and not row["important"]
    assert row["knowledge"] == [
        {"kind": "suspicion", "person": "Я", "characterId": "P001", "sinceMs": 80}
    ]
    assert row["roles"]["actor"] == "Я" and row["roles"]["action"] == "подозревать"
    assert not row["roles"]["subject"] and not row["roles"]["state"]
    assert "P002" not in str(row) and "Пётр" not in str(row)


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "quote,kind",
    [
        ("Я знаю, что дверь закрыта.", "knowledge"),
        ("Я подозреваю, что дверь закрыта.", "knowledge"),
        ("Я подозреваю, что дверь закрыта.", "fact"),
        ("Я не подозреваю, что дверь закрыта.", "suspicion"),
        ("Я подозреваю, что дверь закрыта?", "suspicion"),
        ("«Подозреваю, что дверь закрыта».", "suspicion"),
        ("Он сказал, что я подозреваю, что дверь закрыта.", "suspicion"),
    ],
)
def test_foreign_name_does_not_authorise_other_statements(
    quote: str, kind: str
) -> None:
    claim = _claim(
        "s0", "Пётр проверил дверь.", kind=kind, actor="Пётр", action="проверить"
    )
    (row,) = _saved(quote, claim)
    assert row["kind"] == "uncertain" and row["text"] == quote
    assert (
        not row["knowledge"] and not row["knownBy"] and not any(row["roles"].values())
    )


# @verifies REQ-FACT-006
def test_untrusted_suspicion_needs_one_direct_source_and_valid_references() -> None:
    story, speech = _sources(2)
    first, second = speech["segments"]
    first["text"] = "Подозреваю, что поезд ушёл."
    second["text"] = "Я подозреваю, что поезд ушёл."
    story["events"][0]["segmentIds"] = ["s0", "s1"]
    story["events"][0]["speakers"] = [
        SpeechSource(
            **first, basis="profile", faceId="P001", name="", reason="", frameIds=[]
        ),
        SpeechSource(
            **second, basis="direct", faceId="P002", name="", reason="", frameIds=["f0"]
        ),
    ]
    faces = {0: [{"id": "P001", "name": ""}, {"id": "P002", "name": ""}]}
    profile = _claim(
        "s0", "Михаил подозревает.", kind="suspicion", action="подозревать"
    )
    direct = _claim("s1", "Михаил подозревает.", kind="suspicion", action="подозревать")
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.return_value = _reply(profile, {**direct, "segmentIds": ["s0", "s1"]})
        for row in generate_facts(story, speech, None, Event(), Mock(), faces=faces)[
            "facts"
        ]:
            assert row["kind"] == "uncertain" and not row["knowledge"]
    for bad in ({"actor": "foreign"}, {"time": "завтра"}):
        with pytest.raises(ServerError):
            _saved(
                first["text"], {**profile, "evidence": {**profile["evidence"], **bad}}
            )


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "verb,action", [("знаю", "знать"), ("понял", "понять"), ("узнала", "узнать")]
)
def test_direct_learning_is_not_confirmation(verb: str, action: str) -> None:
    quote = f"Я {verb}, что письмо потеряно."
    labelled = _claim(
        "s0",
        f"v1 {verb}, что письмо потеряно.",
        kind="knowledge",
        certainty="confirmed",
        speaker="v1",
        actor="v1",
        action="со слов v1",
    )
    plain = _claim("s0", quote, kind="knowledge", action=action)
    for row in _saved(quote, labelled, plain):
        assert row["text"] == quote and row["certainty"] == "reported"
        assert row["roles"]["action"] == action and row["knownBy"] == ["Я"]
        assert row["knowledge"] == [
            {"kind": "knowledge", "person": "Я", "characterId": "P001", "sinceMs": 80}
        ]


# @verifies REQ-FACT-001
def test_direct_speech_does_not_authorise_a_foreign_name_or_label() -> None:
    quote = "Подозреваю, что письмо потеряно."
    claim = _claim(
        "s0",
        "v1 подозревает, что Аркадий потерял письмо.",
        kind="suspicion",
        actor="v1",
        action="подозревать",
    )
    mixed = {**claim, "text": "v1 подозревает потерю письма.", "knownBy": ["Аркадий"]}
    for row in _saved(quote, claim, mixed):
        assert "Аркадий" not in str(row) and "v1" not in str(row)
        assert row["kind"] == "uncertain" and not row["knowledge"]
    with pytest.raises(ServerError, match="метка лица"):
        _saved(quote, {**claim, "knownBy": ["P002"]})


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "quote",
    [
        "Не подозреваю, что он виноват.",
        "Подозреваю ли я, что он виноват?",
        "Она сказала: «Подозреваю, что он виноват».",
        "Он сказал, что я подозреваю, что он виноват.",
    ],
)
def test_suspicion_requires_an_affirmative_statement(quote: str) -> None:
    claim = _claim(
        "s0", "v1 подозревает его.", kind="suspicion", actor="v1", action="подозревать"
    )
    (row,) = _saved(quote, claim)
    assert row["kind"] == "uncertain" and not row["knowledge"]
    assert not row["participants"]["actor"]["characterId"]


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "quote",
    [
        "Я не знаю, что он сделал.",
        "Я знаю, что он сделал?",
        "Я знаю ли, что он сделал?",
        "Он сказал, что я знаю, что он сделал.",
        "«Я знаю, что он сделал».",
        "Она говорит: я знаю, что он сделал.",
    ],
)
def test_unsafe_first_person_cannot_supply_a_knower(quote: str) -> None:
    labelled = _claim("s0", "v1 знает ответ.", kind="knowledge", action="знать")
    plain = _claim("s0", quote, kind="knowledge", actor="я", action="знать")
    plain["knownBy"] = ["я"]
    for row in _saved(quote, labelled, plain):
        assert not row["knowledge"] and not row["knownBy"]
        assert not row["participants"]["actor"]["characterId"]


# @verifies REQ-FACT-006
def test_profile_cannot_supply_first_person_identity() -> None:
    story, speech = _sources(1)
    seg = speech["segments"][0]
    seg["text"] = "Я подозреваю, что это ошибка."
    story["events"][0]["speakers"] = [
        SpeechSource(
            **seg,
            basis="profile",
            faceId="P001",
            frameIds=[],
            name="",
            reason="По голосу",
        )
    ]
    claim = _claim("s0", seg["text"], kind="suspicion", actor="Я", action="подозревать")
    claim["knownBy"] = ["Я"]
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = _reply(claim)
        (row,) = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            faces={0: [{"id": "P001", "name": ""}]},
        )["facts"]
    assert row["participants"]["speaker"]["basis"] == "profile"
    assert not row["knowledge"] and not row["participants"]["actor"]["characterId"]


# @verifies REQ-FACT-003
# @verifies REQ-FACT-006
@pytest.mark.parametrize(
    "report,basis,identified",
    [
        ("Теперь я знаю, что ты ушёл.", "direct", True),
        ("Я узнал, что ты ушёл.", "direct", True),
        ("Я узнал, что ты ушёл.", "profile", False),
        ("Я не знаю, что ты сделал.", "direct", False),
        ("Я узнал, что ты ушёл?", "direct", False),
        ("Он сказал: «Я узнал, что ты ушёл».", "direct", False),
    ],
)
def test_each_first_person_belongs_to_its_own_phrase(
    report: str, basis: Literal["direct", "profile"], identified: bool
) -> None:
    story, speech = _sources(2)
    first, second = speech["segments"]
    first["text"], second["text"] = "Я ушёл.", report
    event = story["events"][0]
    event["segmentIds"] = ["s0", "s1"]
    event["speakers"] = [
        SpeechSource(
            **first, basis="direct", faceId="P001", name="", reason="", frameIds=["f0"]
        ),
        SpeechSource(
            **second,
            basis=basis,
            faceId="P002",
            name="",
            reason="",
            frameIds=["f1"] if basis == "direct" else [],
        ),
    ]
    faces = {0: [{"id": "P001", "name": ""}], 1: [{"id": "P002", "name": ""}]}
    claim = _claim("s1", report, kind="knowledge", actor="Я", action="уйти")
    claim["segmentIds"] = ["s0", "s1"]
    claim["evidence"]["actor"] = "s0"
    claim["knownBy"] = ["я"]
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = _reply(claim)
        (row,) = generate_facts(story, speech, None, Event(), Mock(), faces=faces)[
            "facts"
        ]
    assert row["roles"]["actor"] == "Я" and row["roles"]["action"] == "уйти"
    assert row["participants"]["actor"]["characterId"] == "P001"
    assert row["participants"]["actor"]["segmentId"] == "s0"
    if identified:
        assert row["kind"] == "knowledge"
        assert row["knowledge"] == [
            {"characterId": "P002", "person": "я", "kind": "knowledge", "sinceMs": 180}
        ]
    else:
        assert not row["knowledge"]


# @verifies REQ-FACT-006
@pytest.mark.parametrize(
    "role,value,text",
    [
        ("actor", "я", "Он понял, что я угрожал отцу."),
        ("subject", "я", "Я отец."),
        ("subject", "отец", "Я отец."),
    ],
)
def test_profile_remains_only_a_speaker_hint(role: str, value: str, text: str) -> None:
    story, speech = _sources(1)
    seg = speech["segments"][0]
    seg["text"] = text
    story["events"][0]["speakers"] = [
        SpeechSource(
            **seg, basis="profile", faceId="P001", name="", reason="", frameIds=[]
        )
    ]
    claim = _claim(
        "s0",
        text,
        kind="knowledge",
        action="угрожать" if role == "actor" else "быть",
        **{role: value},
    )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = _reply(claim)
        (row,) = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            faces={0: [{"id": "P001", "name": ""}]},
        )["facts"]
    assert row["participants"]["speaker"]["basis"] == "profile"
    assert row["participants"]["speaker"]["characterId"] == "P001"
    assert row["participants"][role]["basis"] == "unknown"
    assert not row["participants"][role]["characterId"] and not row["knowledge"]


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "source,embedded,actor,expected",
    [
        ("Алла угрожала отцу.", "Алла угрожала отцу", "Алла", "P003"),
        ("Алла позвонила отцу.", "Алла угрожала отцу", "Алла", ""),
        ("Алла угрожала отцу.", "Алла позвонила отцу", "Алла", ""),
        ("Я угрожал отцу.", "я угрожал отцу", "Я", ""),
    ],
)
def test_embedded_actor_needs_the_same_named_action(
    source: str, embedded: str, actor: str, expected: str
) -> None:
    story, speech = _sources(2)
    first, second = speech["segments"]
    first["text"] = source
    second["text"] = f"Он понял, что {embedded}."
    hints = {
        "speakers": [
            dict(
                seg,
                basis="direct",
                faceId=f"P00{i + 1}",
                frameIds=[f"f{i}"],
                voice=f"v{i + 1}",
            )
            for i, seg in enumerate(speech["segments"])
        ]
    }
    faces = {
        0: [{"id": "P001", "name": ""}, {"id": "P003", "name": "Алла"}],
        1: [{"id": "P002", "name": ""}],
    }
    claim = _claim(
        "s1", second["text"], kind="knowledge", actor=actor, action="угрожать"
    )
    claim["segmentIds"] = ["s0", "s1"]
    claim["evidence"]["actor"] = "s0"
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = _reply(claim)
        (row,) = generate_facts(
            story, speech, None, Event(), Mock(), hints, faces=faces
        )["facts"]
    assert row["kind"] == "knowledge" and not row["knowledge"] and not row["knownBy"]
    person = row["participants"]["actor"]
    assert person["characterId"] == expected
    if expected:
        assert person["segmentId"] == "s0" and person["basis"] == "phrase"
        assert row["roles"]["actor"] == actor and row["roles"]["action"] == "угрожать"
    else:
        assert not row["roles"]["actor"]


# @verifies REQ-FACT-003
def test_unknown_knower_does_not_erase_embedded_actor() -> None:
    quote = "Он понял, что Алла угрожала отцу."
    claim = _claim("s0", quote, kind="knowledge", actor="Алла", action="угрожать")
    (row,) = _saved(quote, claim)
    assert row["kind"] == "knowledge" and not row["knowledge"]
    assert row["roles"]["actor"] == "Алла" and row["roles"]["action"] == "угрожать"
    assert row["participants"]["actor"]["characterId"] == "P003"


# @verifies REQ-FACT-003
def test_narration_does_not_assign_learning_to_a_neighbour() -> None:
    story, speech = _sources(2)
    first, second = speech["segments"]
    first["text"] = "Это Борис."
    second["text"] = "Он понял, что ошибся."
    hints = {
        "speakers": [
            dict(first, basis="direct", voice="v1", faceId="P001", frameIds=["f0"]),
            dict(second, basis="narrator", voice="v2", faceId="", frameIds=[]),
        ]
    }
    claim = _claim(
        "s1",
        "Борис понял, что ошибся.",
        kind="knowledge",
        actor="Борис",
        action="понять",
    )
    claim["segmentIds"] = ["s0", "s1"]
    claim["evidence"]["actor"] = "s0"
    claim["knownBy"] = ["Борис"]
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = _reply(claim)
        (row,) = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            hints,
            faces={0: [{"id": "P001", "name": "Борис"}]},
        )["facts"]
    assert row["text"] == second["text"] and row["kind"] == "knowledge"
    assert row["roles"]["action"] == "понять" and not row["roles"]["actor"]
    assert not row["participants"]["actor"]["characterId"]
    assert "Борис" not in str(row) and not row["knowledge"] and not row["knownBy"]


# @verifies REQ-FACT-003
@pytest.mark.parametrize("form", ["знаю", "знал", "знала"])
def test_short_predicate_preserves_knowledge(form: str) -> None:
    quote = f"Я {form}, что отец болен."
    claim = _claim(
        "s0",
        quote,
        kind="knowledge",
        actor="Я",
        action="знать",
        subject="отец",
        state="болен",
    )
    claim["knownBy"] = ["Я"]
    (row,) = _saved(quote, claim)
    assert row["kind"] == "knowledge" and row["roles"]["actor"] == "Я"
    assert row["participants"]["actor"]["characterId"] == "P001"
    assert row["knowledge"] == [
        {"person": "Я", "kind": "knowledge", "characterId": "P001", "sinceMs": 80}
    ]


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "quote",
    [
        "Я знаком с врачом, который сказал, что отец болен.",
        "Я слышал, что отец знает ответ.",
    ],
)
def test_short_prefix_or_embedded_predicate_does_not_prove_knowledge(
    quote: str,
) -> None:
    claim = _claim("s0", quote, kind="knowledge", actor="Я", action="знать")
    claim["knownBy"] = ["Я"]
    (row,) = _saved(quote, claim)
    assert row["kind"] == "uncertain" and not row["knowledge"]
    assert not row["roles"]["actor"] and not row["participants"]["actor"]["characterId"]


# @verifies REQ-FACT-003
def test_unnamed_relative_not_replaced_by_reporter() -> None:
    quote = "Я узнал, что отец угрожал мне."
    wrong = _claim(
        "s0",
        "Я угрожал отцу.",
        kind="fact",
        certainty="confirmed",
        actor="Я",
        action="угрожать",
    )
    wrong["knownBy"] = ["я"]
    correct = _claim("s0", quote, kind="knowledge", actor="отец", action="угрожать")
    correct["knownBy"] = ["я"]
    rejected, accepted = _saved(quote, wrong, correct)
    assert (
        not rejected["roles"]["actor"]
        and not rejected["participants"]["actor"]["characterId"]
    )
    assert rejected["text"] == quote and rejected["certainty"] == "uncertain"
    assert (
        accepted["roles"]["actor"] == "отец"
        and not accepted["participants"]["actor"]["characterId"]
    )
    assert accepted["knowledge"][0]["characterId"] == "P001"


# @verifies REQ-FACT-001
# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "quote,role,wrong,claim,predicate,missing",
    [
        (
            "Оля, Алла беременна.",
            "subject",
            "Оля",
            "Оля беременна.",
            {"state": "беременна"},
            True,
        ),
        (
            "Я узнал, что Алла угрожала отцу.",
            "actor",
            "Я",
            "Я угрожал отцу.",
            {"action": "угрожать"},
            False,
        ),
        (
            "Я сообщил Оле, что Алла беременна.",
            "subject",
            "Оле",
            "Оле сообщили о её беременности.",
            {"state": "беременна"},
            False,
        ),
        (
            "Я ушёл и Алла угрожала отцу.",
            "actor",
            "Я",
            "Я угрожал отцу.",
            {"action": "угрожать"},
            False,
        ),
    ],
)
def test_reporter_or_recipient_cannot_replace_the_person_in_the_claim(
    quote: str,
    role: str,
    wrong: str,
    claim: str,
    predicate: dict[str, str],
    missing: bool,
) -> None:
    bad = _claim(
        "s0", claim, kind="fact", certainty="confirmed", **{role: wrong}, **predicate
    )
    if missing:
        bad["evidence"][role] = ""
    good = _claim(
        "s0", quote, kind="fact", certainty="confirmed", **{role: "Алла"}, **predicate
    )
    rejected, accepted = _saved(quote, bad, good)
    assert (
        rejected["roles"][role] == ""
        and not rejected["participants"][role]["characterId"]
    )
    assert (
        rejected["text"] == quote
        and rejected["kind"] == rejected["certainty"] == "uncertain"
    )
    assert accepted["kind"] == "fact" and accepted["certainty"] == "confirmed"
    assert (
        accepted["roles"][role] == "Алла"
        and accepted["participants"][role]["characterId"] == "P003"
    )
    assert accepted["participants"]["speaker"]["characterId"] == "P001"


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "left,right",
    [
        (": „", "“"),
        ("«", "»"),
        ("„", "“"),
        ("“", "”"),
        ('"', '"'),
        ("‘", "’"),
        ("'", "'"),
    ],
)
def test_quoted_knowledge_does_not_transfer_to_the_reporter(
    left: str, right: str
) -> None:
    quote = f"Алла сказала {left}Я знаю, кто отец{right}."
    claim = _claim("s0", quote, kind="knowledge", action="знать")
    claim["knownBy"] = ["Я"]
    actor = _claim("s0", quote, kind="knowledge", action="знать", actor="Я")
    speaker = _claim("s0", quote, kind="knowledge", action="знать", speaker="я")
    row, other, attributed = _saved(quote, claim, actor, speaker)
    assert not row["knownBy"] and not row["knowledge"]
    assert row["kind"] == row["certainty"] == "uncertain"
    assert not attributed["roles"]["speaker"] and attributed["kind"] == "uncertain"
    assert (
        not other["participants"]["actor"]["characterId"]
        and not other["roles"]["actor"]
    )


# @verifies REQ-FACT-006
@pytest.mark.parametrize(
    "start,index,valid", [(0, 75, False), (0, 26, True), (1040, 0, True)]
)
def test_talknet_anchor_window(start: int, index: int, valid: bool) -> None:
    story, speech = _sources(1)
    seg = speech["segments"][0]
    seg["startMs"], seg["endMs"] = start, start + 80
    frame = f"f{index}"
    hints = {"speakers": [dict(seg, basis="direct", faceId="P001", frameIds=[frame])]}
    faces = {index: [{"id": "P001", "name": ""}]}

    def generate() -> Json:
        return generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            hints,
            faces=faces,
            frame_time=lambda key: int(key[1:]) * 40,
        )

    with patch("backend.generation.facts.connect") as conn:
        if not valid:
            with pytest.raises(ValueError, match="вне окна"):
                generate()
            conn.assert_not_called()
        else:
            conn.return_value.__enter__.return_value.chat.return_value = _reply(_fact())
            assert generate()["facts"][0]["participants"]["speaker"]["frameIds"] == [
                frame
            ]


# @verifies REQ-FACT-001
def test_removed_predicate_requires_retry_before_publish() -> None:
    story, speech = _sources(1)
    quote = speech["segments"][0]["text"] = "Алла ушла."
    bad = _claim(
        "s0", quote, kind="fact", certainty="confirmed", actor="Алла", action="Мария"
    )
    good = _claim(
        "s0", quote, kind="fact", certainty="confirmed", actor="Алла", action="уйти"
    )
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.side_effect = [_reply(bad), _reply(good)]
        (row,) = generate_facts(story, speech, None, Event(), Mock())["facts"]
        assert chat.call_count == 2 and row["roles"]["action"] == "уйти"
        chat.side_effect = [_reply(bad), _reply(bad)]
        with pytest.raises(ServerError, match="нет действия"):
            generate_facts(story, speech, None, Event(), Mock())


# @verifies REQ-FACT-006
def test_legacy_anchors_need_two_pairs_at_the_producer_step() -> None:
    story, speech = _sources(1)
    segment = speech["segments"][0]
    segment["endMs"] = 200
    hints = {
        "speakers": [dict(segment, voice="v1", frameIds=["f12"], status="unknown")]
    }

    def generate(profiles: bool) -> Json:
        return generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            hints,
            faces={12: [{"id": "P001", "name": ""}]},
            frame_time=lambda key: int(key[1:]) * 40,
            grid=FrameGrid(100, 2, profiles),
        )

    with patch("backend.generation.facts.connect") as conn:
        # При радиусе 4 шага в реплику попадает только f4. При 7 — f0, f2, f4.
        with pytest.raises(ValueError, match="вне окна"):
            generate(False)
        conn.assert_not_called()
        conn.return_value.__enter__.return_value.chat.return_value = _reply(_fact())
        assert generate(True)["facts"][0]["frames"][0]["frameId"] == "f12"
