import tempfile
from base64 import b64decode
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backend.cast.detect import detect
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg


class _Detector:
    empty = False

    def setInputSize(self, size: tuple[int, int]) -> None:
        assert size == (320, 180)

    def detect(self, image: Any) -> tuple[int, Any]:
        if self.empty:
            return 1, None
        left = [-4, 20, 68, 90, *range(10), 0.99]
        right = [240, 90, 90, 100, *range(10), 0.95]
        rows = [right, left] if image[0, 0, 2] > 200 else [left, right]
        return 1, np.array(rows, np.float32)


class _Recognizer:
    def alignCrop(self, image: Any, row: Any) -> Any:
        assert row[4:14].tolist() == list(range(10))
        return np.full((112, 112, 3), 255 if row[0] < 0 else 0, np.uint8)

    def feature(self, aligned: Any) -> Any:
        return np.array([[2, 0]] if aligned[0, 0, 0] else [[0, 3]])


# @verifies REQ-CAST-002
# @verifies REQ-GEN-002
def test_local_detection_across_cut_and_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv = pytest.importorskip("cv2")
    film = tmp_path / "Серия.mkv"
    ffmpeg(
        "-itsoffset",
        "3.2",
        "-f",
        "lavfi",
        "-i",
        "color=red:s=320x180:r=25:d=0.08[a];"
        "color=blue:s=320x180:r=25:d=26[b];[a][b]concat=n=2:v=1:a=0",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    paths = (tmp_path / "лица.onnx", tmp_path / "признаки.onnx")
    with pytest.raises(ValueError, match="YuNet"):
        detect(project, paths, Event(), lambda *_: None)
    paths[0].write_bytes(b"yunet")
    paths[1].write_bytes(b"sface")
    detector = _Detector()

    def create_detector(**kwargs: Any) -> _Detector:
        assert kwargs["bufferModel"].tobytes() == b"yunet"
        return detector

    def create_recognizer(**kwargs: Any) -> _Recognizer:
        assert kwargs["bufferModel"].tobytes() == b"sface"
        return _Recognizer()

    monkeypatch.setattr(cv, "FaceDetectorYN", SimpleNamespace(create=create_detector))
    monkeypatch.setattr(
        cv, "FaceRecognizerSF", SimpleNamespace(create=create_recognizer)
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    calls: list[tuple[int, int]] = []
    faces = detect(project, paths, Event(), lambda i, n: calls.append((i, n)))
    frames = sorted({1, *range(0, 652, 5), *range(27, 652, 50)})
    assert calls == [(i, len(frames)) for i in range(len(frames) + 1)]
    assert [(f["faceId"], f["groupId"], f["frame"], f["timeMs"]) for f in faces] == [
        (f"f{i}:{j}", f"P00{j}", i, i * 40) for i in frames for j in (1, 2)
    ]
    assert set(faces[0]) == {
        "faceId",
        "groupId",
        "frame",
        "timeMs",
        "quality",
        "box",
        "jpeg",
    }
    assert faces[0]["box"] == [0, 20 / 180, 0.2, 0.5]
    assert faces[1]["box"] == [0.75, 0.5, 0.25, 0.5]
    data = b64decode(faces[0]["jpeg"], validate=True)
    assert data.startswith(b"\xff\xd8")
    assert cv.imdecode(np.frombuffer(data, np.uint8), 1).shape == (112, 112, 3)
    assert detect(project, paths, Event(), lambda *_: None) == faces
    assert not list(scratch.iterdir())
    detector.empty = True
    assert detect(project, paths, Event(), lambda *_: None) == []
    stop = Event()

    def cancel(i: int, n: int) -> None:
        if i == 1:
            assert list(scratch.iterdir())
            stop.set()

    with pytest.raises(InterruptedError):
        detect(project, paths, stop, cancel)
    assert not list(scratch.iterdir())
