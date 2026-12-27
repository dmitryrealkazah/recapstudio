from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation import speakers_wespeaker as we
from backend.ipc import insight_commands
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg
from tests.integration import test_scenes_ipc as scenes
from tests.integration.test_dialogue_ipc import dialogue_client
from tests.integration.test_insight_ipc import generate
from tests.integration.test_variants_ipc import SOURCE


# @verifies REQ-FACT-006
def test_ipc_persists_only_explicit_model(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    for client in dialogue_client(film, "tests.integration.test_insight_ipc"):
        project = str(tmp_path / "Проект")
        revision = client.call("open", path=project)["result"]["inputRevision"]
        scenes.seed(tmp_path, "dialogue", "d1")
        source = dict(SOURCE, inputRevision=revision)
        old = generate(client, source, "speakers")
        new = generate(client, source, "speakers", voiceModel="wespeaker")
        for kind, model in (
            ("facts", "wespeaker"),
            ("speakers", None),
            ("speakers", "other"),
        ):
            response = client.call(
                "generateInsight", **source, kind=kind, voiceModel=model
            )
            assert response["error"]["code"] == "invalidParams"
        source["inputRevision"] = client.call("open", path=project)["result"][
            "inputRevision"
        ]
        items = client.call("insights", **source)["result"]["items"]
        summaries = {item["insightId"]: item for item in items}
        assert "voiceModel" not in summaries[old]
        assert summaries[new]["voiceModel"] == "wespeaker"
        for identity in (old, new):
            record = client.call("insight", **source, insightId=identity)["result"][
                "result"
            ]
            assert record["speakers"] and record.get("voiceModel") == summaries[
                identity
            ].get("voiceModel")


# @verifies REQ-FACT-006
@pytest.mark.parametrize("offset", [-400, 400])
def test_selected_track_mouth_and_static_face(tmp_path: Path, offset: int) -> None:
    film = tmp_path / "Серия.mkv"
    frames = [(offset + ms) // 40 for ms in (480, 1480, 2480)]
    ffmpeg(
        "-itsoffset",
        str(max(0, -offset) / 1000),
        "-f",
        "lavfi",
        "-i",
        "color=gray:s=320x180:r=25:d=4,"
        "drawbox=x=130:y=55:w=15:h=12:color=black:t=fill,"
        "drawbox=x=174:y=55:w=15:h=12:color=black:t=fill,"
        "drawbox=x=140:y=108:w=40:h=12:color=black:t=fill:"
        f"enable='eq(n,{frames[0]})+eq(n,{frames[1]})'",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=4",
        "-itsoffset",
        str(max(0, offset) / 1000),
        "-f",
        "lavfi",
        "-i",
        "aevalsrc='0.15*(sin(2*PI*145*t)+lt(t,1)*sin(2*PI*235*t))':s=16000:d=3",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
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
        streamIndex=2,
        segments=[
            Segment(
                segmentId=f"s{i}",
                startMs=offset + i * 1000,
                endMs=offset + (i + 1) * 1000,
                text="Да.",
            )
            for i in range(3)
        ],
    )
    face = {
        "id": "p1",
        "name": "Анна",
        "box": [110 / 320, 35 / 180, 100 / 320, 100 / 180],
    }
    faces = {i: [face] for i in frames}
    request = insight_commands.request(
        {"kind": "speakers", "voiceModel": "wespeaker"}, "generateInsight"
    )
    assert request
    ort, kaldi = Mock(), Mock()
    kaldi.fbank.return_value.numpy.return_value = np.ones((98, 80), dtype=np.float32)
    session = ort.InferenceSession.return_value
    session.run.return_value = [np.ones((1, 256), dtype=np.float32)]
    with (
        patch("backend.cast.store.annotations", return_value=("v1", faces)),
        patch(
            "backend.models.verified_comparison_path",
            create=True,
            return_value=Path("v.onnx"),
        ),
        patch.object(we, "import_module", side_effect=[ort, Mock(), kaldi]),
    ):
        rows = insight_commands.generate(
            Mock(project=project),
            Mock(story=story, speech=speech),
            request.options,
            {},
            Event(),
            Mock(),
        )["speakers"]
    assert session.run.call_count == 2
    assert [r["startMs"] for r in rows] == [offset, offset + 1000, offset + 2000]
    assert [r["voice"] for r in rows] == ["", "v1", "v1"]
    assert [r["status"] for r in rows] == ["unknown", "candidate", "unknown"]
    assert [r["name"] for r in rows] == ["", "Анна", ""]
    assert "разные голоса" in rows[0]["reason"]
    assert rows[2]["frameIds"] == [f"f{frames[2]}"]
