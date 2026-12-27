import wave
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from numpy.typing import NDArray

from backend.contracts.generation import Segment
from backend.generation import active_faces
from backend.generation.speakers_audio import Voice
from backend.project import Draft, create_project
from backend.project.admission import admit
from backend.shots.decode import decode as decode_video
from tests.fixtures.vertical import ffmpeg


# @verifies REQ-FACT-012
def test_mkv_pts_wav_offset_and_short_speech(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=gray:s=320x180:r=24000/1001:d=2,"
        "drawbox=x=130:y=55:w=15:h=12:color=black:t=fill,"
        "drawbox=x=174:y=55:w=15:h=12:color=black:t=fill,"
        "drawbox=x=140:y=108:w=40:h=12:color=black:t=fill:enable='eq(n,24)'",
        "-f",
        "lavfi",
        "-i",
        "sine=f=165:r=16000:d=2",
        "-c:v",
        "libx264",
        "-c:a",
        "pcm_s16le",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    video = admit(project, Event())
    path = tmp_path / "речь.wav"
    samples = np.arange(32000, dtype="<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(samples.tobytes())

    def score(
        images: NDArray[np.uint8], audio: NDArray[np.int16]
    ) -> NDArray[np.float32]:
        assert images.dtype == np.uint8 and images.shape == (46, 112, 112)
        assert audio.dtype == np.int16
        np.testing.assert_array_equal(audio, samples[560 : 560 + 46 * 640])
        # PTS кадра 24 — 1001 мс, начало сетки после offset — 160 мс.
        assert np.argmin(images[:, 64:76, 45:65].mean(axis=(1, 2))) == 21
        logits = np.full(46, -1, np.float32)
        logits[19:24] = 0.1
        return logits

    face = {
        "id": "P001",
        "name": "",
        "box": [110 / 320, 35 / 180, 100 / 320, 100 / 180],
    }
    segments = [
        Segment(segmentId=f"s{i}", startMs=t, endMs=t + 200, text="Да")
        for i, t in enumerate([400, 920])
    ]
    short = Voice("", frozenset(range(0, 200, 20)), "Короткая речь", short_speech=True)
    advance = Mock()
    with (
        patch.object(active_faces, "_load", return_value=score) as load,
        patch.object(active_faces, "decode", wraps=decode_video) as decode,
    ):
        earlier, matched = active_faces.inspect(
            video, path, 125, {24: [face]}, segments, [short, short], Event(), advance
        )
    assert not earlier.moving and not earlier.partial
    assert matched.moving == {"P001": ""} and matched.frames == ["f24"]
    advance.assert_called_once()
    decode.assert_called_once()
    load.assert_called_once()
