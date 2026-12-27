from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation import diarization, speaker_profiles
from backend.generation.speakers_audio import Voice
from backend.ipc import insight_commands
from backend.project import Draft, create_project
from backend.project.admission import admit
from backend.shots.decode import decode
from tests.fixtures.vertical import ffmpeg
from tests.integration import test_scenes_ipc as scenes
from tests.integration.test_dialogue_ipc import dialogue_client
from tests.integration.test_insight_ipc import generate
from tests.integration.test_variants_ipc import SOURCE


# @verifies REQ-FACT-006
def test_reopen_old_and_profile_summaries(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    for client in dialogue_client(film, "tests.integration.test_insight_ipc"):
        project = str(tmp_path / "Проект")
        revision = client.call("open", path=project)["result"]["inputRevision"]
        scenes.seed(tmp_path, "dialogue", "d1")
        source = dict(SOURCE, inputRevision=revision)
        old = generate(client, source, "speakers")
        new = generate(client, source, "speakers", voiceModel="profiles")
        response = client.call(
            "generateInsight", **source, kind="facts", voiceModel="profiles"
        )
        assert response["error"]["code"] == "invalidParams"
        source["inputRevision"] = client.call("open", path=project)["result"][
            "inputRevision"
        ]
        items = client.call("insights", **source)["result"]["items"]
        assert {item["insightId"]: item.get("voiceModel") for item in items} == {
            old: None,
            new: "profiles",
        }
        for identity in (old, new):
            record = client.call("insight", **source, insightId=identity)["result"][
                "result"
            ]
            assert record["speakers"]
            assert record.get("voiceModel") == ("profiles" if identity == new else None)


# @verifies REQ-FACT-006
# @verifies REQ-FACT-010
def test_two_confirmations_and_offscreen_transfer(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=gray:s=320x180:r=25:d=3,"
        "drawbox=x=130:y=55:w=15:h=12:color=black:t=fill,"
        "drawbox=x=174:y=55:w=15:h=12:color=black:t=fill,"
        "drawbox=x=140:y=108:w=40:h=12:color=black:t=fill:enable='eq(n,12)+eq(n,37)'",
        "-f",
        "lavfi",
        "-i",
        "sine=f=165:r=16000:d=3",
        "-c:v",
        "libx264",
        "-c:a",
        "pcm_s16le",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story = Dialogue(
        mode="characters",
        castId="v1",
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[],
    )
    speech = Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=1,
        segments=[
            Segment(
                segmentId=f"s{i}", startMs=i * 1000, endMs=(i + 1) * 1000, text="Да."
            )
            for i in range(3)
        ],
    )
    face = {
        "id": "p1",
        "name": "Анна",
        "box": [110 / 320, 35 / 180, 100 / 320, 100 / 180],
    }
    # На одной опоре нет текстуры для совмещения. Третья фраза — без лица.
    faces = {5: [dict(face, box=[0, 0, 0.1, 0.2])], 12: [face], 37: [face]}
    request = insight_commands.request(
        {"kind": "speakers", "voiceModel": "profiles"}, "generateInsight"
    )
    assert request
    progress = Mock()
    stop = Event()
    with (
        patch("backend.cast.store.annotations", return_value=("v1", faces)),
        patch.object(
            diarization, "_silero", return_value=Mock(return_value=np.ones(32))
        ),
        patch.object(
            diarization,
            "embedder",
            return_value=Mock(return_value=np.array([1.0, 0.0])),
        ),
    ):
        rows = insight_commands.generate(
            Mock(project=project),
            Mock(story=story, speech=speech),
            request.options,
            {},
            stop,
            progress,
        )["speakers"]
        groups = diarization.voices(film, speech, stop, Mock())
    progress.assert_called_with(7, 7)
    assert [row["name"] for row in rows] == ["Анна"] * 3
    assert "губ" in rows[0]["reason"] and "губ" in rows[1]["reason"]
    assert not rows[2]["frameIds"] and "профилю" in rows[2]["reason"]
    evidence = speaker_profiles.inspect(
        admit(project, stop), faces, speech["segments"], groups, Mock(), Mock()
    )
    assert evidence[0].unstable
    assert speaker_profiles.bindings(speech["segments"], groups, evidence) == (
        {0: "p1", 1: "p1"},
        {2: "p1"},
    )

    # Даже с активными окнами VAD отказ по голосу исключает первую фразу.
    # Во второй оставляем короткую чистую речь без устойчивой группы.
    rejected = Voice("", groups[0].active_ms, "Возможны помехи.")
    short = Voice("", frozenset(range(300, 700, 20)), "", short_speech=True)
    mixed = [rejected, short, rejected]
    advance = Mock()
    with patch("backend.generation.speakers.decode", wraps=decode) as decoder:
        evidence = speaker_profiles.inspect(
            admit(project, stop), faces, speech["segments"], mixed, Mock(), advance
        )
    decoder.assert_called_once()
    positions = decoder.call_args.args[1]
    assert 37 in positions and all(25 <= i < 50 for i in positions)
    assert advance.call_count == len(faces)
    assert [item.frames for item in evidence] == [[], ["f37"], []]
    assert speaker_profiles.bindings(speech["segments"], mixed, evidence) == (
        {1: "p1"},
        {},
    )
