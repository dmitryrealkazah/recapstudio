import json
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import Files
from backend.contracts.generation import AlignedSegment, Transcript, Word
from backend.generation import (
    active_faces,
    alignment,
    community,
    source,
    turns,
    voice_map,
)
from backend.generation.characters import Annotations
from backend.generation.speakers import _Evidence
from backend.generation.speakers_audio import Voice
from backend.inference import local_api
from backend.ipc import cast_commands, insight_commands
from backend.project import Draft, ProjectFile, create_project
from tests.fixtures.vertical import ffmpeg
from tests.integration import test_scenes_ipc as scenes
from tests.integration.test_dialogue_ipc import dialogue_client
from tests.integration.test_insight_ipc import generate
from tests.integration.test_variants_ipc import SOURCE


@pytest.fixture
def project(tmp_path: Path) -> ProjectFile:
    film = tmp_path / "Серия.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=s=320x180:r=25:d=7",
        "-f",
        "lavfi",
        "-i",
        "sine=f=165:r=16000:d=7",
        "-c:v",
        "libx264",
        "-c:a",
        "pcm_s16le",
        str(film),
    )
    return create_project(tmp_path, Draft("Серия", 5, film))


@pytest.fixture
def speech() -> Transcript:
    return Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=1,
        segments=[
            {
                "segmentId": f"S{i}",
                "startMs": i * 1000,
                "endMs": i * 1000 + 900,
                "text": "Он вошёл.",
            }
            for i in range(7)
        ],
    )


def _keys(project: ProjectFile) -> list[str]:
    files = Files(project)
    files.index()
    return files.keys("voicemap")


# @verifies REQ-ASR-013
# @verifies REQ-FACT-011
def test_punctuation_keeps_ctc_positions_but_real_words_are_required(
    project: ProjectFile, speech: Transcript
) -> None:
    speech["segments"] = speech["segments"][:3]
    aligned: list[AlignedSegment] = []
    texts = [", Он вошёл.", "Он , вошёл.", "... ? !"]
    for segment, text in zip(speech["segments"], texts, strict=True):
        segment["text"] = text
        words = alignment._words(text)
        row = AlignedSegment(segmentId=segment["segmentId"], words=words)
        if not words:
            row["reason"] = "empty"
        for i, word in enumerate(words):
            start = segment["startMs"] + i * 400
            word.update({"startMs": start, "endMs": start + 400})
        aligned.append(row)
    speech["alignment"] = {
        "bundleId": "ctc",
        "revision": "r",
        "sourceTranscriptId": "original",
        "settings": alignment.SETTINGS,
        "segments": aligned,
    }

    with (
        patch.object(
            community, "intervals", return_value=[(0, 400, "A"), (400, 3000, "B")]
        ),
        patch.object(active_faces, "inspect", return_value=[_Evidence()] * 3),
    ):
        rows = voice_map.analyze(project, speech, {}, "community", Event(), Mock())
        assert [r["text"] for r in rows] == texts
        assert [
            [(w["index"], w["voice"]) for w in r.get("words", [])] for r in rows
        ] == [
            [(1, "A"), (2, "B")],
            [(0, "B"), (2, "B")],
            [],
        ]
        first, second = aligned[0]["words"]
        for invalid in ([second], [second, first], [first, first], []):
            aligned[0]["words"] = invalid
            with pytest.raises(ValueError, match="Слова не соответствуют"):
                voice_map.analyze(project, speech, {}, "community", Event(), Mock())


# @verifies REQ-FACT-011
# @verifies REQ-CAST-010
def test_words_in_both_reports_use_one_independent_pass_per_version(
    project: ProjectFile, speech: Transcript
) -> None:
    aligned: list[AlignedSegment] = []
    for i, segment in enumerate(speech["segments"]):
        words = [
            Word(index=0, raw="Он", normalized="он"),
            Word(index=1, raw="вошёл.", normalized="вошёл"),
        ]
        if i != 4:
            for j, word in enumerate(words):
                start = i * 1000 + j * 400
                word.update({"startMs": start, "endMs": start + 400})
        aligned.append(AlignedSegment(segmentId=segment["segmentId"], words=words))
    variant = speech.copy()
    variant["transcriptId"] = "words"
    variant["alignment"] = {
        "bundleId": "ctc",
        "revision": "r",
        "sourceTranscriptId": "t",
        "settings": "test",
        "segments": aligned,
    }
    choice = Mock(project=project)
    choice.scenes.source.models = {}
    options = {"kind": "speakers", "voiceModel": "community"}
    evidence = [_Evidence(["f1"], {"P1": "Аня"}) for _ in aligned]
    with (
        patch("backend.cast.store.annotations", return_value=("v1", {})),
        patch("backend.cast.store._current") as current,
        patch.object(active_faces, "inspect", return_value=evidence),
        patch.object(
            community,
            "intervals",
            return_value=[
                (0, 400, "A"),
                (400, 1200, "B"),
                (1200, 3100, "A"),
                (2050, 2051, "B"),
                (3101, 7000, "A"),
            ],
        ) as detect,
    ):
        current.return_value.group.return_value.excluded = False
        current.return_value.suggestions = []
        story = {"mode": "characters", "castId": "v1", "transcriptId": "words"}
        rows = insight_commands.generate(
            choice, Mock(story=story, speech=variant), options, {}, Event(), Mock()
        )["speakers"]
        assert [[w["voice"] for w in r["words"]] for r in rows] == [
            ["A", "B"],
            ["", "A"],
            ["", "A"],
            ["", "A"],
            ["", ""],
            ["A", "A"],
            ["A", "A"],
        ]
        assert all(
            not r["voice"] and not r["faceId"] and r["basis"] == "unknown"
            for r in rows[:4]
        )
        assert rows[4]["voice"] == "A"
        assert rows[0]["words"][1] == {
            **aligned[0]["words"][1],
            "voice": "B",
            "reason": "",
        }
        cast = Mock(
            project=project,
            version="v1",
            transcript_id="words",
            voice_model="community",
            target=None,
        )
        saved, _ = cast_commands._dialogues(cast, variant, Event(), Mock())
        assert saved["transcriptId"] == "words"
        assert saved["speakers"][0]["words"] == rows[0]["words"]
        detect.assert_called_once()
        old = voice_map.analyze(project, speech, {}, "community", Event(), Mock())
        assert all("words" not in row for row in old)
        assert old[3]["voice"] == "A" and detect.call_count == 2


TARGET = local_api.Target(
    baseUrl="http://localhost:1234/v1", model="first", context=12288, reasoning="off"
)


# @verifies REQ-FACT-006
# @verifies REQ-FACT-013
def test_context_in_both_commands(project: ProjectFile, speech: Transcript) -> None:
    texts = [
        "Над морем рассвело.",
        "Вера, ты где?",
        "В порту.",
        "Он ушёл.",
        "День клонился к закату.",
        "Она вошла.",
        "Он ушёл.",
    ]
    for s, text in zip(speech["segments"], texts, strict=True):
        s["text"] = text
    inputs = Mock(
        story={"mode": "characters", "castId": "v1", "transcriptId": "t"}, speech=speech
    )
    choice = Mock(project=project)
    choice.scenes.source.models = {"events": TARGET}
    second = TARGET.copy()
    second["model"] = "second"
    cast = cast_commands.Selection(
        project, "key", "v1", "t", second, voice_model="community"
    )
    annotations = {80: [{"id": "P001", "name": "Секрет", "box": [0.1, 0.2, 0.3, 0.4]}]}
    evidence = [_Evidence([f"f{i}"]) for i in range(7)]
    evidence[3] = _Evidence(["f80"], {"P001": "Секрет"})
    evidence[5] = _Evidence()
    answer = {
        f"S{i}": role
        for i, role in enumerate(
            ("story", "address", "reply", "story", "story", "story", "story")
        )
    }
    reply = {
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(answer)}}
        ]
    }
    models = {"data": [{"id": "first"}, {"id": "second"}]}
    options = {"kind": "speakers", "voiceModel": "community"}
    with (
        patch("backend.cast.store.annotations", return_value=("v1", annotations)),
        patch("backend.cast.store._current") as current,
        patch.object(
            community,
            "intervals",
            return_value=[
                (0, 3000, "A"),
                (3000, 4000, "B"),
                (4000, 7000, "A"),
                (6500, 6600, "B"),
            ],
        ),
        patch.object(active_faces, "inspect", return_value=evidence),
        patch.object(
            local_api, "_exchange", side_effect=[models, reply, models, reply]
        ) as exchange,
    ):
        current.return_value.group.return_value.excluded = False
        current.return_value.suggestions = []
        rows = insight_commands.generate(choice, inputs, options, {}, Event(), Mock())[
            "speakers"
        ]
        assert [r["basis"] for r in rows] == [
            "narrator",
            "unknown",
            "unknown",
            "direct",
            "narrator",
            "unknown",
            "unknown",
        ]
        # @verifies REQ-FACT-011
        assert "наложение" in rows[-1]["reason"] and rows[3]["name"] == "Секрет"
        # @verifies REQ-FACT-012
        assert rows[3]["contextRole"] == "story" and "противоречит" in rows[3]["reason"]
        saved, _ = cast_commands._dialogues(cast, speech, Event(), Mock())
        assert saved["speakers"] == [
            {k: v for k, v in row.items() if k != "name"} for row in rows
        ]
        cast_commands._dialogues(cast, speech, Event(), Mock())
        assert len(_keys(project)) == 2 and exchange.call_count == 4
        for index, model in ((1, "first"), (3, "second")):
            request = exchange.call_args_list[index].args[-1]
            assert request["model"] == model
            assert request["response_format"]["json_schema"]["schema"][
                "required"
            ] == list(answer)
            assert json.loads(request["messages"][1]["content"]) == {
                "required": list(answer),
                "segments": speech["segments"],
            }
            assert "Секрет" not in str(request) and "P001" not in str(request)
        choice.scenes.source.models = {}
        legacy = insight_commands.generate(
            choice, inputs, options, {}, Event(), Mock()
        )["speakers"]
        assert all("contextRole" not in r for r in legacy)
        assert len(_keys(project)) == 3 and exchange.call_count == 4


# @verifies REQ-FACT-006
# @verifies REQ-FACT-013
@pytest.mark.parametrize("failure", ["cancel", "refusal", "length", "wrong_id"])
def test_failed_context_never_publishes(
    project: ProjectFile, speech: Transcript, failure: str
) -> None:
    stop = Event()
    answer = {s["segmentId"]: "story" for s in speech["segments"]}
    if failure == "wrong_id":
        answer["other"] = answer.pop("S0")

    def chat(body: object) -> object:
        if failure == "cancel":
            stop.set()
        return {
            "choices": [
                {
                    "finish_reason": "length" if failure == "length" else "stop",
                    "message": {
                        "content": json.dumps(answer),
                        "refusal": failure == "refusal",
                    },
                }
            ]
        }

    with (
        patch.object(community, "intervals", return_value=[(0, 7000, "A")]),
        patch.object(active_faces, "inspect", return_value=[_Evidence(["f0"])] * 7),
        patch.object(local_api, "connect") as connect,
    ):
        connect.return_value.__enter__.return_value.chat.side_effect = chat
        with pytest.raises(InterruptedError if failure == "cancel" else ValueError):
            voice_map.analyze(project, speech, {}, "community", stop, Mock(), TARGET)
        assert not _keys(project)


# @verifies REQ-FACT-012
# @verifies REQ-FACT-013
@pytest.mark.parametrize("model", ["community", "tracks"])
def test_noise_and_cache_revision(
    project: ProjectFile, speech: Transcript, model: str
) -> None:
    for segment in speech["segments"]:
        segment["text"] = "Мария возвращается."
    faces: Annotations = {
        i: [{"id": face, "name": "", "box": [0.1, 0.2, 0.3, 0.4]}]
        for i, face in enumerate(["P001"] * 6 + ["P002"])
    }
    evidence = [
        _Evidence([f"f{i}"], {boxes[0]["id"]: ""}) for i, boxes in faces.items()
    ]
    with (
        patch.object(
            turns, "voices", return_value=[Voice("A", frozenset({0}), "")] * 7
        ),
        patch.object(active_faces, "inspect", return_value=evidence) as inspect,
    ):
        with patch.object(voice_map, "_VERSION", "voice-map-v2"):
            rows = voice_map.analyze(project, speech, faces, model, Event(), Mock())
        assert [r["basis"] for r in rows] == ["direct"] * 6 + ["unknown"]
        inspect.return_value = [_Evidence([f"f{i}"]) for i in range(6)] + evidence[-1:]
        rows = voice_map.analyze(project, speech, faces, model, Event(), Mock())
        assert [r["basis"] for r in rows] == ["narrator"] * 6 + ["unknown"]
        assert len(_keys(project)) == 2


# @verifies REQ-FACT-010
# @verifies REQ-FACT-012
def test_local_speech_replaces_v1_refusal(
    project: ProjectFile, speech: Transcript
) -> None:
    faces = {5: [{"id": "P001", "name": "", "box": [0.1, 0.2, 0.3, 0.4]}]}
    active = frozenset(range(0, 900, 20))
    reason = "Неоднозначное сходство голосов."
    evidence = [_Evidence(["f5"], {"P001": ""})] + [_Evidence()] * 6
    with (
        patch.object(
            turns, "voices", return_value=[Voice("", active, reason)] * 7
        ) as voices,
        patch.object(active_faces, "inspect", return_value=evidence) as inspect,
    ):
        with patch.object(voice_map, "_VERSION", "voice-map-v1"):
            old = voice_map.analyze(project, speech, faces, "tracks", Event(), Mock())
        assert old[0]["basis"] == "unknown"
        voices.return_value = [Voice("", active, reason, local_speech=True)] * 7
        rows = voice_map.analyze(project, speech, faces, "tracks", Event(), Mock())
        assert rows[0]["basis"] == "direct" and rows[0]["voice"] == ""
        assert rows[0]["faceId"] == "P001"
        assert all(not row["faceId"] for row in rows[1:])
        assert (
            voice_map.analyze(project, speech, faces, "tracks", Event(), Mock()) == rows
        )
        assert voices.call_count == inspect.call_count == 2
        assert len(_keys(project)) == 2


# @verifies REQ-FACT-006
# @verifies REQ-FACT-011
def test_models_in_saved_reports(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    # Подменяем только расчёт: проверяем сохранение способа и чтение старого варианта.
    for client in dialogue_client(film, "tests.integration.test_voice_map_flow"):
        project = str(tmp_path / "Проект")
        revision = client.call("open", path=project)["result"]["inputRevision"]
        scenes.seed(tmp_path, "dialogue", "d1")
        params = dict(SOURCE, inputRevision=revision)
        old = generate(client, params, "speakers")
        new = generate(client, params, "speakers", voiceModel="community")
        params["inputRevision"] = client.call("open", path=project)["result"][
            "inputRevision"
        ]
        for key, model in ((old, None), (new, "community")):
            record = client.call("insight", **params, insightId=key)["result"]["result"]
            assert record.get("voiceModel") == model and record["speakers"]


# @verifies REQ-FACT-010
# @verifies REQ-FACT-012
def test_insight_and_reuse(project: ProjectFile, speech: Transcript) -> None:
    face = {"id": "P001", "name": "", "box": [0.1, 0.2, 0.3, 0.4]}
    faces = {5: [face], 32: [face], 80: [face], 105: [face], 130: [face]}
    request = insight_commands.request(
        {"kind": "speakers", "voiceModel": "tracks"}, "generateInsight"
    )
    assert request
    inputs = Mock(
        story={"mode": "characters", "castId": "v1", "transcriptId": "t"}, speech=speech
    )
    progress = Mock()
    a = Voice("A", frozenset(range(0, 900, 20)), "")
    b = Voice("B", a.active_ms, "")
    with (
        patch("backend.cast.store.annotations", return_value=("v1", faces)),
        patch("socket.socket.connect", side_effect=AssertionError),
        patch.object(
            turns,
            "voices",
            return_value=[a, a, a, b, b, b, Voice("", a.active_ms, "Смена голоса.")],
        ) as voices,
        patch.object(
            active_faces,
            "inspect",
            return_value=[
                _Evidence(["f5"], {"P001": ""}),
                _Evidence(["f32"], {"P001": ""}),
                _Evidence(),
                _Evidence(["f80"]),
                _Evidence(["f105"]),
                _Evidence(unstable=True),
                _Evidence(["f130"], {"P001": ""}),
            ],
        ) as inspect,
    ):
        rows = insight_commands.generate(
            Mock(project=project), inputs, request.options, {}, Event(), progress
        )["speakers"]
        progress.assert_called_with(13, 13)
        assert voices.call_args.args[3] == "tracks"
        assert voices.call_args.args[:2] == inspect.call_args.args[1:3]
        assert [r["basis"] for r in rows[:3]] == ["direct", "direct", "profile"]
        assert rows[0]["faceId"] == "P001" and rows[0]["name"] == ""
        # @verifies REQ-FACT-013
        assert [r["status"] for r in rows[3:6]] == ["narrator", "narrator", "unknown"]
        assert all(not r["faceId"] for r in rows[3:6])
        assert rows[-1]["status"] == "unknown" and not rows[-1]["faceId"]
        for segment, row in zip(speech["segments"], rows, strict=True):
            assert segment.items() <= row.items()
        face["name"] = "Анна"
        with patch.object(source, "prepare", side_effect=AssertionError):
            cached = voice_map.analyze(
                project, speech, faces, "tracks", Event(), Mock()
            )
        assert [r["name"] for r in cached] == ["Анна"] * 3 + [""] * 4
        voices.assert_called_once()
        inspect.assert_called_once()
        voice_map.analyze(project, speech, faces, "community", Event(), Mock())
        face["box"] = [0.2, 0.2, 0.3, 0.4]
        voice_map.analyze(project, speech, faces, "tracks", Event(), Mock())
        speech["segments"][0]["text"] = "Другая фраза."
        voice_map.analyze(project, speech, faces, "tracks", Event(), Mock())
        assert len(_keys(project)) == 4
        assert all(
            b"\\u0410\\u043d\\u043d\\u0430" not in (Files(project).get(k) or b"")
            for k in _keys(project)
        )


# @verifies REQ-CAST-011
def test_pair_uses_only_cached_observations(
    project: ProjectFile, speech: Transcript
) -> None:
    faces: Annotations = {
        i: [{"id": face, "name": "", "box": [0.1, 0.2, 0.3, 0.4]}]
        for i, face in ((5, "P001"), (32, "P001"), (55, "P002"), (80, "P002"))
    }
    evidence = [
        _Evidence([f"f{i}"], {boxes[0]["id"]: ""}) for i, boxes in faces.items()
    ]
    with (
        patch.object(
            turns, "voices", return_value=[Voice("A", frozenset({0}), "")] * 7
        ),
        patch.object(
            active_faces, "inspect", return_value=evidence + [_Evidence()] * 3
        ),
    ):
        voice_map.analyze(project, speech, faces, "tracks", Event(), Mock())
    with patch.object(source, "prepare", side_effect=AssertionError):
        rows = voice_map.analyze(project, speech, faces, "tracks", Event(), Mock())
    assert all(not r["faceId"] and r["basis"] == "unknown" for r in rows)
    pair = {"id": "P002", "targetId": "P001"}
    assert voice_map.support(rows, [pair], faces) == [dict(pair, voiceSupport=True)]
    assert voice_map.support(rows[1:], [pair], faces) == [pair]
    speech["segments"][0]["text"] = (
        "Оле вру, что я свободен, а с Аллой продолжаю встречаться."
    )
    with (
        patch.object(
            turns, "voices", return_value=[Voice("A", frozenset({0}), "")] * 7
        ),
        patch.object(
            active_faces, "inspect", return_value=evidence + [_Evidence()] * 3
        ),
    ):
        revised = voice_map.analyze(project, speech, faces, "tracks", Event(), Mock())
    assert "границы расшифровки" in revised[0]["reason"]
    assert voice_map.support(revised, [pair], faces) == [pair]


# @verifies REQ-FACT-006
def test_no_publication_on_cancel_or_changed_project(
    project: ProjectFile, speech: Transcript
) -> None:
    stop = Event()

    def replace_project(current: int, total: int) -> None:
        project.path.write_bytes(b"changed")

    with (
        patch.object(
            turns, "voices", return_value=[Voice("A", frozenset({0}), "")] * 7
        ),
        patch.object(
            active_faces, "inspect", return_value=[_Evidence()] * 7
        ) as inspect,
    ):
        with pytest.raises(InterruptedError):
            voice_map.analyze(
                project, speech, {}, "tracks", stop, lambda *_: stop.set()
            )
        assert not _keys(project)
        inspect.return_value = []
        with pytest.raises(ValueError):
            voice_map.analyze(project, speech, {}, "tracks", Event(), Mock())
        assert not _keys(project)
        inspect.return_value = [_Evidence()] * 7
        with pytest.raises(ValueError, match="Проект изменился"):
            voice_map.analyze(
                project,
                speech,
                {},
                "tracks",
                Event(),
                replace_project,
            )
        assert not list((project.path.parent / "cache").glob("*-voicemap-*"))


if __name__ == "__main__":
    import runpy

    with patch.object(voice_map, "analyze", return_value=[{"segmentId": "S1"}]):
        runpy.run_module("tests.integration.test_insight_ipc", run_name="__main__")
