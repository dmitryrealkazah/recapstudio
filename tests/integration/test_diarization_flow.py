from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest
from numpy.typing import NDArray

from backend.contracts.generation import Segment, Transcript
from backend.generation import diarization as d
from backend.generation.speakers_audio import Vector, Voice
from tests.fixtures.vertical import ffmpeg


# @verifies REQ-FACT-006
# @verifies REQ-FACT-010
def test_track_time_and_order_independent_groups(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=s=160x90:d=5",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=5",
        "-itsoffset",
        "0.4",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc='0.1*(1+between(t,1,2))*sin(2*PI*900*t)':s=16000:d=4",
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
    speech = Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=2,
        segments=[
            Segment(
                segmentId=str(i),
                startMs=400 + i * 1000,
                endMs=400 + i * 1000 + duration,
                text="Да.",
            )
            for i, duration in enumerate([1000, 1000, 1000, 300])
        ],
    )

    def detect(pcm: NDArray[np.float32]) -> NDArray[np.float32]:
        assert 0.09 < pcm.max() < 0.21
        return np.ones(len(pcm) // 512, dtype=np.float32)

    def embed(samples: Vector) -> Vector:
        return np.array([0.0, 1.0] if samples.max() > 5000 else [1.0, 0.0])

    advance = Mock()
    stop = Event()
    with (
        patch.object(
            d, "import_module", return_value=Mock(get_vad_model=lambda: detect)
        ) as load,
        patch.object(d, "embedder", return_value=embed),
    ):
        voices = d.voices(film, speech, stop, advance)
        load.assert_called_once_with("faster_whisper.vad")
        assert advance.call_count == 4
        assert [v.label for v in voices] == ["v1", "v2", "v1", ""]
        assert voices[-1].active_ms and voices[-1].reason
        assert [v.short_speech for v in voices] == [False, False, False, True]
        order = [1, 3, 0, 2]
        speech["segments"] = [speech["segments"][i] for i in order]
        assert d.voices(film, speech, stop, advance) == [voices[i] for i in order]
        assert advance.call_count == 8
        with pytest.raises(InterruptedError):
            d.voices(film, speech, stop, stop.set)

        stop.clear()
        assigned = 0

        def cancel_on_last_label(
            label: str,
            active_ms: frozenset[int],
            reason: str,
            short_speech: bool = False,
        ) -> Voice:
            nonlocal assigned
            if label:
                assigned += 1
                if assigned == 3:
                    stop.set()
            return Voice(label, active_ms, reason, short_speech)

        with (
            patch.object(d, "Voice", side_effect=cancel_on_last_label),
            pytest.raises(InterruptedError),
        ):
            d.voices(film, speech, stop, advance)
