from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, FrameRef, Segment, Transcript
from backend.generation.speakers import generate_speakers
from backend.project import Draft, create_project
from backend.shots.decode import decode
from tests.fixtures.vertical import ffmpeg


# @verifies REQ-FACT-006
@pytest.mark.parametrize("offset", [-400, 400])
def test_selected_track_pts_pause_static_and_moving_mouth(
    tmp_path: Path, offset: int
) -> None:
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
        "drawbox=x=30:y=55:w=15:h=12:color=black:t=fill,"
        "drawbox=x=74:y=55:w=15:h=12:color=black:t=fill,"
        "drawbox=x=40:y=108:w=40:h=12:color=black:t=fill:"
        f"enable='eq(n,{frames[1] - 4})',"
        "drawbox=x=140:y=108:w=40:h=12:color=black:t=fill:"
        f"enable='eq(n,{frames[0]})+eq(n,{frames[1] + 4})'",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=4",
        "-itsoffset",
        str(max(0, offset) / 1000),
        "-f",
        "lavfi",
        "-i",
        "sine=f=165:r=16000:d=3,volume=0:enable='lt(t,1)'",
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
        events=[
            {
                "eventId": "e1",
                "text": "Сцена",
                "segmentIds": ["s1", "s2", "s3"],
                # Ни опоры с артикуляцией, ни самой артикуляции нет в событии.
                "frames": [
                    FrameRef(frameId=f"f{i}", timeMs=i * 40) for i in frames[2:]
                ],
            }
        ],
    )
    speech = Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=2,
        segments=[
            Segment(
                segmentId=f"s{i + 1}",
                startMs=offset + i * 1000,
                endMs=offset + (i + 1) * 1000,
                text="Да.",
            )
            for i in range(3)
        ],
    )
    faces = {
        i: [
            {
                "id": "p1",
                "name": "Анна",
                "box": [110 / 320, 35 / 180, 100 / 320, 100 / 180],
            }
        ]
        for i in frames
    }
    original = deepcopy((speech, faces))
    progress = Mock()
    with (
        patch("backend.cast.store.annotations", return_value=("v1", faces)),
        patch("backend.generation.speakers.decode", wraps=decode) as decoder,
    ):
        rows = generate_speakers(project, story, speech, Event(), progress)["speakers"]
    assert decoder.call_count == 1
    assert progress.call_args.args[0] == progress.call_args.args[1]
    assert all(0 < n <= total for (n, total), _ in progress.call_args_list)
    assert (speech, faces) == original
    assert [r["startMs"] for r in rows] == [offset, offset + 1000, offset + 2000]
    assert [r["voice"] for r in rows] == ["", "v1", "v1"]
    assert [r["status"] for r in rows] == ["unknown", "candidate", "unknown"]
    assert [r["name"] for r in rows] == ["", "Анна", ""]
    assert rows[1]["frameIds"] == [f"f{frames[1]}"]
    assert rows[2]["frameIds"] == [f"f{frames[2]}"]

    # Опора прежде начала фразы. Сравнение идёт на соседних кадрах
    # после старта голоса; неподвижная область не даёт кандидата.
    early = (offset + 960) // 40
    with patch(
        "backend.cast.store.annotations", return_value=("v1", {early: faces[frames[1]]})
    ):
        nearby = generate_speakers(project, story, speech, Event(), progress)[
            "speakers"
        ]
    assert nearby[1]["frameIds"] == [f"f{early}"]
    assert nearby[1]["status"] == "unknown"
    assert not nearby[0]["frameIds"]

    with patch(
        "backend.cast.store.annotations", return_value=("v1", {0: faces[frames[0]]})
    ):
        unseen = generate_speakers(project, story, speech, Event(), progress)[
            "speakers"
        ]
    assert unseen[1]["voice"] == "v1"
    assert unseen[1]["status"] == "unknown"
    assert not unseen[1]["frameIds"] and not unseen[1]["name"]

    second = {
        "id": "p2",
        "name": "Лев",
        "box": [10 / 320, 35 / 180, 100 / 320, 100 / 180],
    }
    # После ручного объединения групп ID совпадает, но рамки остаются разными.
    merged = {**second, "id": "p1", "name": "Анна"}
    for other in (second, merged):
        both = {frames[1]: [*faces[frames[1]], other]}
        with patch("backend.cast.store.annotations", return_value=("v1", both)):
            ambiguous = generate_speakers(project, story, speech, Event(), progress)[
                "speakers"
            ][1]
        assert ambiguous["status"] == "unknown" and not ambiguous["name"]
        assert "разных лиц" in ambiguous["reason"]

    stop = Event()
    with (
        patch("backend.cast.store.annotations", return_value=("v1", faces)),
        pytest.raises(InterruptedError),
    ):
        generate_speakers(project, story, speech, stop, lambda *_: stop.set())
