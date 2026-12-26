import json
from base64 import b64decode
from collections.abc import Callable
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.dialogue import Json, _Budget
from backend.generation.recheck import generate_recheck
from backend.inference.local_api import Target
from backend.inference.server import Cancelled, ServerError
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg


def _speech() -> Transcript:
    return Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=0,
        segments=[],
    )


def _reply(*, compare: bool = False, **fields: object) -> Json:
    result: Json = {
        "status": "uncertain",
        "answer": "Надпись не читается.",
        "fact": "",
        "speaker": "",
        "addressee": "",
        "subject": "",
        "actor": "",
        "knowledge": "",
        "alternatives": [],
        "segmentIds": [],
        "frameIds": [],
    }
    if compare:
        result = {
            "status": "uncertain",
            "claimKey": "event:e2",
        }
    result.update(fields)
    return {
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
        ]
    }


# @verifies REQ-REV-002
# @verifies REQ-CAST-006
def test_silent_short_action_between_anchors(tmp_path: Path) -> None:
    film = tmp_path / "Немая сцена.mkv"
    ffmpeg(
        "-itsoffset",
        "1.2",
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=6,drawbox=x=80:y=50:w=160:h=80:color=red:t=fill:enable='between(n,75,76)'",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story = Dialogue(
        mode="characters",
        castId="v1",
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e2",
                "text": "Виден документ.",
                "segmentIds": [],
                "frames": [
                    {"frameId": "f50", "timeMs": 2000},
                    {"frameId": "f100", "timeMs": 4000},
                ],
            }
        ],
    )

    stop = Event()
    speech = _speech()

    def run() -> Json:
        return generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Что видно?",
            True,
            None,
            None,
            None,
            None,
            stop,
            Mock(),
        )

    face = {"id": "P001", "name": "Ира", "box": [0.1, 0.1, 0.2, 0.2]}
    with (
        patch("backend.cast.store.annotations") as annotations,
        patch("backend.generation.recheck.Server") as server,
    ):
        annotations.return_value = ("other", {})
        with pytest.raises(ValueError, match="Каталог"):
            run()
        server.assert_not_called()
        annotations.return_value = ("v1", {75: [face]})
        chat = server.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(
                status="confirmed",
                answer="Виден красный прямоугольник.",
                fact="Виден красный прямоугольник.",
                frameIds=["f75"],
            ),
            _reply(compare=True, status="confirmed", segmentIds=[]),
        ]
        result = run()
        first, second = chat.call_args_list
        parts = first.args[0]["messages"][1]["content"]
        data = json.loads(parts[0]["text"])
        assert data["speech"] == ""
        assert "events" not in data and "Виден документ" not in parts[0]["text"]
        properties = first.args[0]["response_format"]["json_schema"]["schema"][
            "properties"
        ]
        assert properties["frameIds"]["items"]["enum"] == [
            f["frameId"] for f in result["frames"]
        ]
        assert properties["segmentIds"]["maxItems"] == 0
        comparison = json.loads(second.args[0]["messages"][1]["content"])
        assert comparison["primary"]["frameIds"] == ["f75"]
        assert "frames" not in comparison
        assert [(f["frameId"], f["faces"]) for f in data["frames"] if f["faces"]] == [
            ("f75", [face])
        ]
        assert [p["image_url"]["url"] for p in parts if p["type"] == "image_url"] == [
            "data:image/png;base64," + f["png"] for f in result["frames"]
        ]
        assert result["frameIds"] == ["f75"]
        assert [f["timeMs"] for f in result["frames"] if f["original"]] == [2000, 4000]
        red = []
        for frame in result["frames"]:
            assert 2000 <= frame["timeMs"] <= 4000
            image = cv2.imdecode(
                np.frombuffer(b64decode(frame["png"]), np.uint8), cv2.IMREAD_COLOR
            )
            assert image is not None
            if image[90, 160, 2] > 200:
                red.append((frame["timeMs"], frame["original"]))
        assert red == [(3000, False)]
        speech["segments"] = [
            Segment(segmentId="s1", startMs=1960, endMs=2000, text="Группа крови II.")
        ]
        story["events"][0]["segmentIds"] = ["s1"]
        story["events"][0]["frames"] = [
            {"frameId": "f50", "timeMs": 2000},
            {"frameId": "f54", "timeMs": 2160},
        ]
        chat.side_effect = [
            _reply(frameIds=["f52"]),
            _reply(compare=True, segmentIds=["s1"]),
        ]
        widened = run()
        visual, matching = chat.call_args_list[-2:]
        assert "Группа крови" not in visual.args[0]["messages"][1]["content"][0]["text"]
        versions = json.loads(matching.args[0]["messages"][1]["content"])
        assert versions["speech"] == "s1: Группа крови II." and versions[
            "targetSegmentIds"
        ] == ["s1"]
        assert versions["primary"]["status"] == "uncertain"
        assert widened["status"] == "uncertain"
        assert (
            widened["answer"]
            == "По кадрам: Надпись не читается.\nВ речи: Группа крови II."
        )
        assert widened["frameIds"] == ["f52"] and widened["segmentIds"] == ["s1"]
        assert [(f["timeMs"], f["original"]) for f in widened["frames"]] == [
            (1960, False),
            (2000, True),
            (2080, False),
            (2160, True),
        ]
        speech["segments"] = []
        story["events"][0]["segmentIds"] = []
        story["events"][0]["frames"] = [{"frameId": "f5", "timeMs": 200}]
        chat.side_effect = [
            _reply(frameIds=["f5"]),
            _reply(compare=True, segmentIds=[]),
        ]
        unclear = run()
        assert unclear["status"] == "uncertain" and not unclear["correction"]
        assert (unclear["startMs"], unclear["endMs"]) == (0, 1200)
        assert all(0 <= f["timeMs"] < 1200 for f in unclear["frames"])
        story["events"][0]["frames"] = [{"frameId": "f5", "timeMs": 201}]
        with pytest.raises(ValueError, match="Опорный"):
            run()
        story["events"][0]["frames"] = [{"frameId": "f149", "timeMs": 5960}]
        with patch("backend.generation.recheck_frames.decode") as decode:

            def cancel(*args: object, checkpoint: Callable[[], None]) -> None:
                stop.set()
                checkpoint()

            decode.side_effect = cancel
            with pytest.raises(Cancelled):
                run()
            assert decode.call_args.args[1][-1] == 149
            assert chat.call_count == 6


# @verifies REQ-REV-003
# @verifies REQ-GEN-002
def test_text_context_across_scene_boundary_without_video(tmp_path: Path) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    words = {
        332: "У нас с Аллой",
        333: "будет ребёнок.",
        341: "Он откладывал встречу с Олей.",
        342: "Он не знал, как сказать",
        343: "что придётся",
        344: "расстаться",
        345: "с Олей.",
        346: "Она",
        347: "Что?",
        348: "Она беременна.",
        349: "Ты уверен?",
    }
    speech["segments"] = [
        Segment(
            segmentId=f"s{i}",
            startMs=i * 2250,
            endMs=i * 2250 + 2000,
            text=words.get(i, "Да."),
        )
        for i in range(300, 350)
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e1",
                "text": "Разговор о ребёнке.",
                "segmentIds": ["s332", "s333"],
            },
            {
                "eventId": "e2",
                "text": "Он уверен, что Оля беременна.",
                "segmentIds": ["s345", "s348"],
            },
        ],
    )
    analysis = {
        "scenes": [
            {
                "title": "Известие",
                "summary": "Ожидают ребёнка",
                "blocks": [{"eventIds": ["e1"]}],
            },
            {
                "title": "Встреча",
                "summary": "Новость об Оле",
                "blocks": [{"eventIds": ["e2"]}],
            },
            *[
                {"title": "Другая сцена", "summary": "В пути", "blocks": []}
                for _ in range(3)
            ],
            {"title": "Эпилог", "summary": "Признание", "blocks": []},
        ]
    }
    narrative = {
        "recap": [
            {"sceneIds": [2], "text": "Пересказ разговора."},
            {"sceneIds": [1], "text": "Другой текст."},
        ]
    }
    changes = [
        {"scene": 2, "kind": "belief", "text": "Он подозревает."},
        {"scene": 6, "kind": "knowledge", "text": "Он слышит признание."},
    ]
    warnings = [{"sceneIds": [2, 6], "text": "Когда брат узнал правду?"}]
    continuity = {
        "histories": [{"name": "Брат", "changes": changes, "warnings": warnings}]
    }
    target = Target(
        baseUrl="http://127.0.0.1:8080/v1", model="test", context=12288, reasoning="off"
    )
    with (
        patch("backend.generation.recheck.connect") as connect,
        patch("backend.generation.recheck_frames.admit") as admit,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        observation = _reply(
            answer="Голос за кадром не опознан.",
            knowledge="Подозрение, не знание до признания.",
            alternatives=["Алла: ждут ребёнка.", "Оля: упомянута перед местоимением."],
            segmentIds=["s332", "s333", "s345", "s348"],
        )
        chat.side_effect = [observation, _reply(compare=True, claimKey="warning:1:1")]
        result = generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кто говорит и о ком?",
            False,
            target,
            analysis,
            narrative,
            continuity,
            Event(),
            Mock(),
        )
        admit.assert_not_called()
        initial, matched = chat.call_args_list
        source = json.loads(initial.args[0]["messages"][1]["content"])
        assert "targetSegmentIds" not in source
        continuous = "\n".join(
            f"{s['segmentId']}: {s['text']}" for s in speech["segments"][-18:]
        )
        assert source["speech"].endswith(
            continuous.replace("s345:", "→ s345:").replace("s348:", "→ s348:")
        )
        assert "startMs" not in source["speech"] and "endMs" not in source["speech"]
        assert not source.keys() & {
            "events",
            "scenes",
            "recap",
            "histories",
            "threads",
            "arcs",
        }
        assert connect.call_args.args[0] == target
        request = matched.args[0]
        assert request["response_format"]["json_schema"]["strict"]
        properties = request["response_format"]["json_schema"]["schema"]["properties"]
        data = json.loads(request["messages"][1]["content"])
        claims = data["claims"]
        assert properties["claimKey"]["enum"] == ["", *claims]
        assert data["sceneId"] == 2 and claims["title:2"]["text"] == "Встреча"
        assert claims["history:1:1"]["kind"] == "belief"
        assert claims["history:1:2"]["text"] == changes[1]["text"]
        assert claims["warning:1:1"]["text"] == warnings[0]["text"]
        assert "summary:4" not in claims and claims["summary:6"]["text"] == "Признание"
        assert result["sceneIds"] == [2, 6]
        assert (
            claims["recap:1"]["text"] == "Пересказ разговора."
            and "recap:2" not in claims
        )
        assert data["speech"].endswith(continuous) and "s300:" not in data["speech"]
        assert result["frames"] == [] and result["speaker"] == ""
        assert result["status"] == "uncertain" and len(result["alternatives"]) == 2
        assert result["knowledge"] == "Подозрение, не знание до признания."
        invalid = _reply(compare=True, claimKey="summary:4")
        chat.side_effect = [observation, invalid, invalid]
        with pytest.raises(ServerError, match="ссылки"):
            generate_recheck(
                project,
                story,
                speech,
                "e2",
                "Когда?",
                False,
                target,
                analysis,
                narrative,
                continuity,
                Event(),
                Mock(),
            )
    target["baseUrl"] = "https://example.org/v1"
    with pytest.raises(ValueError, match="127.0.0.1"):
        generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кто?",
            False,
            target,
            None,
            None,
            None,
            Event(),
            Mock(),
        )


# @verifies REQ-REV-003
@pytest.mark.parametrize("long_context", [False, True])
def test_unlinked_previous_phrase_in_epilogue(
    tmp_path: Path, long_context: bool
) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    speech["segments"] = [
        Segment(
            segmentId="s1", startMs=10, endMs=500, text="Мать и новорождённый дома."
        ),
        Segment(segmentId="s2", startMs=510, endMs=900, text="Им помогают соседи."),
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {"eventId": "e2", "text": "Соседи помогают семье.", "segmentIds": ["s2"]}
        ],
    )
    analysis = {
        "scenes": [
            {
                "title": "Ранее",
                "summary": "Семья в пути",
                "blocks": [{"eventIds": ["e1"]}],
            },
            {
                "title": "Эпилог",
                "summary": "Соседи помогают матери и ребёнку.",
                "blocks": [{"eventIds": ["e2"]}],
            },
        ]
    }
    correct = "Соседи помогают матери и ребёнку."
    wrong = "Соседи помогают родителям."
    prefix = "Описание предыстории. " * 500 if long_context else ""
    narrative = {
        "recap": [{"sceneIds": [2], "text": correct}],
        "threads": [
            {"sceneIds": [1], "title": "Дорога", "text": "Поездка."},
            {"sceneIds": [2], "title": "Семья", "text": prefix + wrong},
        ],
    }
    phase = {"status": "present", "text": "Поездка.", "sceneIds": [1], "segmentIds": []}
    continuity = {
        "histories": [],
        "arcs": [
            {
                "thread": 2,
                "setup": phase,
                "development": {
                    **phase,
                    "sceneIds": [2],
                    "status": "uncertain",
                    "text": "Кто помог?",
                },
                "outcome": {
                    **phase,
                    "sceneIds": [],
                    "segmentIds": ["s1"],
                    "status": "gap",
                    "text": "Кому помогают?",
                },
            }
        ],
    }
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(
                status="confirmed",
                answer="Им — матери и новорождённому.",
                fact=correct,
                segmentIds=["s99"],
            ),
            _reply(
                status="confirmed",
                answer="Им — матери и новорождённому.",
                fact=correct,
                actor="Соседи",
                segmentIds=["s1", "s2"],
            ),
            _reply(
                compare=True,
                status="conflict",
                claimKey="thread:2",
            ),
        ]
        result = generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кому помогают? Проверь вывод сюжетной линии.",
            False,
            None,
            analysis,
            narrative,
            continuity,
            Event(),
            Mock(),
        )
        assert chat.call_count == 3
        system, user = chat.call_args.args[0]["messages"]
        assert (
            len((system["content"] + user["content"]).encode()) + 512
            <= _Budget().available
        )
        data = json.loads(user["content"])
        assert (
            data["speech"] == "s1: Мать и новорождённый дома.\ns2: Им помогают соседи."
        )
        claims = data["claims"]
        assert claims["recap:1"]["text"] == correct
        thread = claims["thread:2"]
        assert "thread:1" not in claims and "Семья" in thread["label"]
        assert thread["text"].endswith(wrong)
        assert ("…" in thread["text"]) == long_context
        assert claims["arc:2:development"]["text"] == "Кто помог?"
        assert claims["arc:2:outcome"]["text"] == "Кому помогают?"
        assert "arc:2:setup" not in claims
        assert "Сюжетная линия №2" in result["level"] and wrong in result["level"]
        assert result["correction"] == correct
        assert result["actor"] == "Соседи" and result["segmentIds"] == ["s1", "s2"]
        assert (result["startMs"], result["endMs"]) == (510, 900)


# @verifies REQ-REV-003
def test_same_primary_despite_contradictory_titles_and_recap(tmp_path: Path) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    speech["segments"] = [
        Segment(segmentId="s1", startMs=0, endMs=400, text="Мам, кто тебе угрожал?"),
        Segment(segmentId="s2", startMs=450, endMs=950, text="Сынок, Алла грозилась."),
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e2",
                "text": "Сын спросил мать об угрозах.",
                "segmentIds": ["s1", "s2"],
            }
        ],
    )
    primary = _reply(
        status="confirmed",
        answer="Сын спрашивает мать. По её словам, угрожала Алла.",
        fact="Сын спрашивает мать об угрозах Аллы.",
        speaker="Сын",
        addressee="Мать",
        actor="Алла",
        segmentIds=["s1", "s2"],
    )
    malformed = {"choices": [{"finish_reason": "stop", "message": {"content": "{"}}]}
    right, wrong = "Угрожала Алла.", "Угрожал отец Аллы."
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            primary,
            _reply(compare=True, status="confirmed", claimKey="title:1"),
            malformed,
            primary,
            _reply(
                compare=True,
                status="conflict",
                claimKey="title:1",
                correction="Мать спрашивает сына об угрозах отца Аллы.",
            ),
            _reply(
                compare=True,
                status="conflict",
                claimKey="title:1",
            ),
        ]
        answers = []
        for version in (right, wrong):
            scene = {
                "title": version,
                "summary": "Разговор",
                "blocks": [{"eventIds": ["e2"]}],
            }
            answers.append(
                generate_recheck(
                    project,
                    story,
                    speech,
                    "e2",
                    "Кто кого спрашивает и кто угрожал? Верен ли заголовок сцены?",
                    False,
                    None,
                    {"scenes": [scene]},
                    {"recap": [{"sceneIds": [1], "text": version}]},
                    None,
                    Event(),
                    Mock(),
                )
            )
        first, good, repeated, retry, reversed_roles, bad = chat.call_args_list
        assert reversed_roles.args[0]["messages"][1] == bad.args[0]["messages"][1]
        assert "Ответ неверен" in bad.args[0]["messages"][0]["content"]
        assert first == repeated
        assert retry.args[0]["messages"][1] == first.args[0]["messages"][1]
        assert "отец Аллы" not in first.args[0]["messages"][1]["content"]
        a = json.loads(good.args[0]["messages"][1]["content"])
        b = json.loads(bad.args[0]["messages"][1]["content"])
        assert a["primary"] == b["primary"] and b["primary"]["actor"] == "Алла"
        assert (
            a["claims"]["recap:1"]["text"] == right
            and b["claims"]["recap:1"]["text"] == wrong
        )
        assert [r["status"] for r in answers] == ["confirmed", "conflict"]
        assert answers[1]["level"] == f"Заголовок сцены №1: «{wrong}»"
        assert answers[1]["correction"] == "Сын спрашивает мать об угрозах Аллы."
        for result in answers:
            assert (result["speaker"], result["addressee"], result["actor"]) == (
                "Сын",
                "Мать",
                "Алла",
            )


# @verifies REQ-REV-002
def test_document_heading_resolution_at_64k(tmp_path: Path) -> None:
    film = tmp_path / "Бланк.mkv"
    page = np.full((720, 1280, 3), 255, dtype=np.uint8)
    cv2.putText(page, "REPORT", (560, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    ffmpeg(
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x720",
        "-framerate",
        "25",
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        str(film),
        data=page.tobytes() * 8,
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e2",
                "text": "Виден документ.",
                "segmentIds": [],
                "frames": [{"frameId": "f4", "timeMs": 160}],
            }
        ],
    )
    for context, side in ((32768, 512), (65536, 1024), (131072, 1024)):
        target = Target(
            baseUrl="http://127.0.0.1:8080/v1",
            model="test",
            context=context,
            reasoning="off",
        )
        with patch("backend.generation.recheck.connect") as connect:
            chat = connect.return_value.__enter__.return_value.chat
            chat.side_effect = [
                _reply(frameIds=["f4"]),
                _reply(compare=True, segmentIds=[]),
            ]
            result = generate_recheck(
                project,
                story,
                _speech(),
                "e2",
                "Что за документ?",
                True,
                target,
                None,
                None,
                None,
                Event(),
                Mock(),
            )
            request = chat.call_args_list[0].args[0]
            system, user = request["messages"]
            assert "дословно прочти заголовок" in system["content"]
            parts = user["content"]
            sources = json.loads(parts[0]["text"])
            index = next(
                i for i, f in enumerate(sources["frames"]) if f["frameId"] == "f4"
            )
            png = b64decode(parts[2 + 2 * index]["image_url"]["url"].split(",")[1])
            image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            assert image is not None and image.shape[1] == side
            # Проверяем растр заголовка в реальном PNG запроса, не результат OCR заглушки.
            ref = cv2.resize(page, (side, image.shape[0]), interpolation=cv2.INTER_AREA)
            crop = np.s_[
                image.shape[0] // 2 - 24 : image.shape[0] // 2 + 4,
                side // 2 - 80 : side // 2 + 80,
            ]
            assert image[crop].min() < 80
            assert (
                cv2.matchTemplate(image[crop], ref[crop], cv2.TM_CCOEFF_NORMED)[0, 0]
                > 0.95
            )
            assert result["status"] == "uncertain" and not result["correction"]
