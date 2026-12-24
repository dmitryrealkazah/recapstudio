"""Поиск лиц по сетке исходных кадров. Признаки живут только в этом проходе."""

from base64 import b64encode
from bisect import bisect_right
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from importlib import import_module
from itertools import batched
from math import ceil, sqrt
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.contracts import Frames
from backend.generation.story_frames import _samples, _time_ms
from backend.project import ProjectFile
from backend.project.admission import admit
from backend.shots import _check_film, _detect
from backend.shots.decode import decode

type Vector = NDArray[np.float32]


@dataclass
class _Face:
    box: list[float]
    feature: Vector
    quality: float
    jpeg: str


# @requirement REQ-GEN-002
def _models(cv: Any, paths: tuple[Path, Path]) -> tuple[Any, Any]:
    # Не передаём OpenCV узкие пути Windows, в том числе для профиля на кириллице.
    def weights(path: Path) -> NDArray[np.uint8]:
        return np.frombuffer(path.read_bytes(), np.uint8)

    detector = cv.FaceDetectorYN.create(
        framework="onnx",
        bufferModel=weights(paths[0]),
        bufferConfig=b"",
        input_size=(320, 320),
        score_threshold=0.85,
    )
    recognizer = cv.FaceRecognizerSF.create(
        framework="onnx",
        bufferModel=weights(paths[1]),
        bufferConfig=b"",
    )
    return detector, recognizer


def _faces(
    cv: Any, detector: Any, recognizer: Any, png: bytes, checkpoint: Callable[[], None]
) -> list[_Face]:
    image = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Не удалось прочитать кадр для поиска лиц")
    height, width = image.shape[:2]
    # YuNet дополняет вход до кратного 32 справа и снизу. Ориентиры
    # для alignCrop остаются в координатах исходного BGR-изображения.
    detector.setInputSize((width, height))
    _, rows = detector.detect(image)
    if rows is None:
        return []
    faces = []
    for row in rows:
        checkpoint()
        if not np.isfinite(row).all():
            continue
        x, y, w, h = map(float, row[:4])
        left, top = max(x, 0) / width, max(y, 0) / height
        right, bottom = min(x + w, width) / width, min(y + h, height) / height
        if right <= left or bottom <= top:
            continue
        box = [left, top, right - left, bottom - top]
        aligned = recognizer.alignCrop(image, row)
        vector = np.array(recognizer.feature(aligned), dtype=np.float32).reshape(-1)
        length = np.linalg.norm(vector)
        if not np.isfinite(length) or length == 0:
            raise ValueError("SFace не вернул признаки лица")
        ok, data = cv.imencode(".jpg", aligned, [cv.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("Не удалось сохранить миниатюру лица")
        quality = float(row[14]) * sqrt(box[2] * box[3])
        faces.append(
            _Face(box, vector / length, quality, b64encode(data).decode("ascii"))
        )
    return sorted(faces, key=lambda face: face.box)


def _overlap(a: list[float], b: list[float]) -> float:
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return area / (w * h + s * t - area)


@dataclass
class _Group:
    total: Vector
    center: Vector
    best: _Face
    last: _Face
    step: int
    shot: int

    def score(self, face: _Face, step: int, shot: int) -> float:
        # Центр снижает влияние случайного сходства с одним ракурсом.
        center = float(self.center @ face.feature)
        recent = float(self.last.feature @ face.feature)
        best = float(self.best.feature @ face.feature)
        score = (center + max(center, best, recent)) / 2
        if self.shot == shot and self.step == step - 1 and recent >= 0.32:
            score = max(score, recent + 0.16 * _overlap(self.last.box, face.box))
        return score


def _assign(
    groups: list[_Group], faces: list[_Face], step: int, shot: int
) -> list[int]:
    # Сначала самые уверенные пары по всему кадру. Каждая группа
    # доступна ровно один раз; уже созданные группы не сливаются.
    pairs = []
    for i, face in enumerate(faces):
        for j, group in enumerate(groups):
            score = group.score(face, step, shot)
            if score >= 0.46:
                pairs.append((-score, i, j))
    matches: dict[int, int] = {}
    used = set()
    for _, i, j in sorted(pairs):
        if i not in matches and j not in used:
            matches[i] = j
            used.add(j)
    for i, face in enumerate(faces):
        if i not in matches:
            matches[i] = len(groups)
            groups.append(
                _Group(face.feature.copy(), face.feature, face, face, step, shot)
            )
        else:
            group = groups[matches[i]]
            group.total += face.feature
            group.center = group.total / np.linalg.norm(group.total)
            if face.quality > group.best.quality:
                group.best = face
            group.last, group.step, group.shot = face, step, shot
    return [matches[i] + 1 for i in range(len(faces))]


def _positions(count: int, cuts: tuple[int, ...], fps: Fraction) -> list[int]:
    stride = max(Fraction(1), fps / 5)
    indices = {int(i * stride) for i in range(ceil(count / stride))}
    start = 0
    for end in (*cuts, count):
        indices.update(index for index, _ in _samples(start, end, fps))
        start = end
    return sorted(indices)


# @requirement REQ-CAST-002
def detect(
    project: ProjectFile,
    paths: tuple[Path, Path],
    stop: Event,
    progress: Callable[[int, int], None],
) -> list[dict[str, Any]]:
    def checkpoint() -> None:
        if stop.is_set():
            raise InterruptedError("Поиск лиц отменён")

    checkpoint()
    if not all(path.is_file() for path in paths):
        raise ValueError("Для поиска лиц установите YuNet и SFace")
    cv = import_module("cv2")
    cv.setNumThreads(2)
    detector, recognizer = _models(cv, paths)
    video = admit(project, stop)
    film = project.draft.film
    assert film is not None
    count = len(video.pts)
    cuts = _detect(video, Frames(0, count), checkpoint).cuts
    positions = _positions(count, cuts, video.film.source.fps)
    _check_film(film, video)
    progress(0, len(positions))
    groups: list[_Group] = []
    result: list[dict[str, Any]] = []
    step = 0
    for chunk in batched(positions, 128):
        checkpoint()
        with closing(decode(video, chunk, 1280, checkpoint=checkpoint)) as decoded:
            for frame, png in decoded:
                checkpoint()
                faces = _faces(cv, detector, recognizer, png, checkpoint)
                ids = _assign(groups, faces, step, bisect_right(cuts, frame))
                for i, face in enumerate(faces):
                    result.append(
                        {
                            "faceId": f"f{frame}:{i + 1}",
                            "groupId": f"P{ids[i]:03}",
                            "frame": frame,
                            "timeMs": _time_ms(video, frame),
                            "box": face.box,
                            "quality": face.quality,
                            "jpeg": face.jpeg,
                        }
                    )
                step += 1
                progress(step, len(positions))
                checkpoint()
    _check_film(film, video)
    return result
