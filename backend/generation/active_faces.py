"""Синхронные наблюдения TalkNet вокруг опор каталога."""

import wave
from bisect import bisect_left
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from numpy.typing import NDArray

from backend.cast.store import Face
from backend.contracts.generation import Segment
from backend.generation.characters import Annotations
from backend.generation.speakers import Image, _Evidence
from backend.generation.speakers_audio import Voice
from backend.generation.story_frames import _time_ms
from backend.project import AdmittedVideo
from backend.shots.decode import decode

type Box = tuple[int, int, int, int]
type Score = Callable[[Image, NDArray[np.int16]], NDArray[np.float32]]


def _load(stop: Event) -> Score:
    from backend.generation.talknet import scorer

    return scorer(stop)


def _box(image: Image, face: Face) -> Box:
    h, w = image.shape
    x, y, width, height = face["box"]
    return round(x * w), round(y * h), round(width * w), round(height * h)


def _crop(image: Image, box: Box) -> Image:
    # demoTalkNet: cropScale=0.4, затем центральные 112 из 224.
    x, y, w, h = box
    r = max(w, h) / 2
    cx, cy = x + w / 2, y + h / 2
    left, top = int(cx - 1.4 * r), int(cy - r)
    right, bottom = int(cx + 1.4 * r), int(cy + 1.8 * r)
    height, width = image.shape
    patch = cv2.copyMakeBorder(
        image[max(top, 0) : bottom, max(left, 0) : right],
        max(-top, 0),
        max(bottom - height, 0),
        max(-left, 0),
        max(right - width, 0),
        cv2.BORDER_CONSTANT,
        value=110,
    )
    return np.asarray(cv2.resize(patch, (224, 224))[56:168, 56:168], dtype=np.uint8)


def _follow(image: Image, head: Image, previous: Box) -> Box | None:
    x, y, w, h = previous
    left, top = max(0, x - w // 4), max(0, y - h // 4)
    region = image[top : y + 3 * h // 4, left : x + w + w // 4]
    match = cv2.matchTemplate(region, head, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(match)
    x, y = left + dx, top + dy
    if score < 0.75 or y + h > image.shape[0]:
        return None
    if cv2.absdiff(image[y : y + h // 2, x : x + w], head).mean() > 25:
        return None
    return x, y, w, h


def _track(
    images: dict[int, Image],
    times: dict[int, int],
    faces: Annotations,
    anchor: int,
    face: Face,
    first: int,
    last: int,
) -> dict[int, Box]:
    x, y, w, h = origin = _box(images[anchor], face)
    head = images[anchor][y : y + h // 2, x : x + w]
    if min(w, h) < 12 or head.shape != (h // 2, w) or head.std() < 5:
        return {}
    boxes = {anchor: origin}
    for step, limit in ((-1, first), (1, last)):
        previous = origin
        ref = anchor
        for i in range(anchor + step, limit + step, step):
            current = _follow(images[i], head, previous)
            if current is None:
                break
            boxes[i] = previous = current
            if i not in faces:
                continue
            # Интерполируем только после непрерывного прохода до соседней
            # опоры. Один ID сам по себе не доказывает совпадение рамок.
            matches = [_box(images[i], f) for f in faces[i] if f["id"] == face["id"]]
            close = [
                b
                for b in matches
                if abs(b[0] - current[0]) < w / 4 and abs(b[1] - current[1]) < h / 4
            ]
            if len(close) != 1:
                del boxes[i]
                break
            for j in range(ref + step, i + step, step):
                fraction = (times[j] - times[ref]) / (times[i] - times[ref])
                cx, cy, cw, ch = (
                    round(a + (b - a) * fraction)
                    for a, b in zip(boxes[ref], close[0], strict=True)
                )
                if abs(cx - boxes[j][0]) < w / 8 and abs(cy - boxes[j][1]) < h / 8:
                    boxes[j] = cx, cy, cw, ch
            ref = i
    return boxes


@dataclass
class _Window:
    anchor: int
    first: int
    last: int
    targets: dict[int, list[int]]


def _batches(
    video: AdmittedVideo,
    faces: Annotations,
    segments: list[Segment],
    groups: list[Voice],
    check: Callable[[], None],
    advance: Callable[[], None],
) -> Iterator[list[_Window]]:
    ends = [s["endMs"] for s in segments]
    anchors = sorted(faces)
    if anchors and (anchors[0] < 0 or anchors[-1] >= len(video.pts)):
        raise ValueError("Кадр каталога вне видео.")
    batch: list[_Window] = []
    for i in anchors:
        check()
        first, last = max(0, i - 26), min(len(video.pts) - 1, i + 26)
        left, right = _time_ms(video, first), _time_ms(video, last + 1)
        targets = {}
        for k in range(bisect_left(ends, left), len(segments)):
            start = segments[k]["startMs"]
            if start >= right:
                break
            voice = groups[k]
            if not voice.active_ms or not (
                voice.label or voice.short_speech or voice.local_speech
            ):
                continue
            ticks = [
                ms
                for ms in range(
                    (max(left, start) + 39) // 40 * 40, min(right, ends[k] - 39), 40
                )
                if voice.sounding(ms, ms + 39, start)
            ]
            if ticks:
                targets[k] = ticks
        if not targets or not faces[i]:
            advance()
            continue
        if batch and last - batch[0].first >= 160:
            yield batch
            batch = []
        batch.append(_Window(i, first, last, targets))
    if batch:
        yield batch


@dataclass
class _Votes:
    frames: set[int] = field(default_factory=set)
    checked: set[int] = field(default_factory=set)
    nearest: dict[int, tuple[int, bool]] = field(default_factory=dict)
    unscored: set[int] = field(default_factory=set)
    positive: set[int] = field(default_factory=set)
    winners: set[object] = field(default_factory=set)
    names: dict[str, str] = field(default_factory=dict)

    def finish(self) -> _Evidence:
        result = _Evidence(frames=[f"f{i}" for i in sorted(self.frames)])
        result.competing = len(self.winners) > 1
        # Спорный отсчёт не подтверждает лицо, но не уменьшает число
        # проверенных отсчётов, относительно которого считаем большинство.
        missing = self.unscored | {ms for ms, (_, lost) in self.nearest.items() if lost}
        valid = self.positive - missing
        stable = any(ms + 40 in valid and ms + 80 in valid for ms in valid)
        if not result.competing and stable and len(valid) * 2 > len(self.checked):
            result.moving = self.names
        else:
            result.unstable = bool(missing)
            result.partial.update(self.names)
        return result


@dataclass
class _Track:
    face: Face
    boxes: dict[int, Box]
    key: object = field(default_factory=object)
    anchors: set[int] = field(default_factory=set)
    scored: set[int] = field(default_factory=set)

    def matches(self, face: Face, boxes: dict[int, Box]) -> bool:
        if self.face["id"] != face["id"]:
            return False
        common = boxes.keys() & self.boxes.keys()
        if not common:
            return False
        for i in common:
            x, y, w, h = boxes[i]
            a, b, c, d = self.boxes[i]
            if abs(x - a) >= min(w, c) / 4 or abs(y - b) >= min(h, d) / 4:
                return False
        return True


def _collect(
    window: _Window,
    images: dict[int, Image],
    times: dict[int, int],
    faces: Annotations,
    tracks: list[_Track],
    votes: list[_Votes],
    check: Callable[[], None],
) -> None:
    anchor, first, last = window.anchor, window.first, window.last
    left, right = times[first], times[last + 1]
    for face in faces[anchor]:
        check()
        boxes = _track(images, times, faces, anchor, face, first, last)
        if not boxes:
            right = left
            continue
        left = max(left, times[min(boxes)])
        right = min(right, times[max(boxes) + 1])
        # Сливаем только однозначное продолжение на общей части треков.
        # Две рамки одной опоры всегда остаются разными, даже при одном ID.
        matches = [t for t in tracks if t.matches(face, boxes)]
        if len(matches) == 1 and anchor not in matches[0].anchors:
            track = matches[0]
            track.boxes.update(boxes)
        else:
            track = _Track(face, boxes)
            tracks.append(track)
        track.anchors.add(anchor)
    # Окна перекрываются и тогда, когда сами опоры не попадают в окно
    # друг друга. Выбираем ближайшую по PTS для каждого отсчёта плана
    # среди всех пачек, не перенося изображения через границу пачки.
    for k, ticks in window.targets.items():
        nearest = votes[k].nearest
        for ms in ticks:
            if ms < times[first] or ms + 40 > times[last + 1]:
                continue
            distance = abs(times[anchor] - ms)
            if ms not in nearest or distance <= nearest[ms][0]:
                nearest[ms] = distance, not (left <= ms and ms + 40 <= right)


def _observe(
    track: _Track,
    batch: list[_Window],
    images: dict[int, Image],
    times: dict[int, int],
    audio: wave.Wave_read,
    offset: int,
    votes: list[_Votes],
    score: Score,
    check: Callable[[], None],
) -> None:
    first, last = min(track.boxes), max(track.boxes)
    start = (max(times[first], offset) + 39) // 40 * 40
    end = min(times[last + 1], offset + audio.getnframes() // 16) - 40
    grid = range(start, end + 1, 40)
    targets: dict[int, set[int]] = {}
    for window in batch:
        if window.anchor not in track.anchors:
            continue
        for k, ticks in window.targets.items():
            active = {ms for ms in ticks if ms in grid}
            if not active:
                continue
            if len(grid) < 3:
                votes[k].unscored.update(active)
                continue
            votes[k].frames.add(window.anchor)
            if pending := active - track.scored:
                targets.setdefault(k, set()).update(pending)
    if not targets:
        return
    check()
    audio.setpos((start - offset) * 16)
    samples = np.frombuffer(audio.readframes(len(grid) * 640), dtype="<i2")
    if len(samples) != len(grid) * 640:
        raise ValueError("Неполная дорожка WAV.")
    positions = [
        min(range(first, last + 1), key=lambda j: abs(times[j] - ms)) for ms in grid
    ]
    crops = np.stack([_crop(images[j], track.boxes[j]) for j in positions])
    logits = score(crops, samples)
    check()
    if logits.shape != (len(grid),) or not np.isfinite(logits).all():
        raise ValueError("Некорректные оценки TalkNet.")
    for k, unique_ticks in targets.items():
        track.scored.update(unique_ticks)
        votes[k].checked.update(unique_ticks)
        positive = {ms for ms in unique_ticks if logits[grid.index(ms)] > 0}
        if positive:
            votes[k].winners.add(track.key)
            votes[k].positive.update(positive)
            votes[k].names[track.face["id"]] = track.face["name"]


# @requirement REQ-FACT-012
def inspect(
    video: AdmittedVideo,
    path: Path,
    offset_ms: int,
    faces: Annotations,
    segments: list[Segment],
    groups: list[Voice],
    stop: Event,
    advance: Callable[[], None],
) -> list[_Evidence]:
    def check() -> None:
        if stop.is_set():
            raise InterruptedError("Проверка говорящих лиц остановлена.")

    model: Score | None = None

    def score(images: Image, samples: NDArray[np.int16]) -> NDArray[np.float32]:
        nonlocal model
        check()
        if model is None:
            model = _load(stop)
        return model(images, samples)

    check()
    votes = [_Votes() for _ in segments]
    tracks: list[_Track] = []
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("Нужен моно WAV 16 кГц PCM16.")
        for batch in _batches(video, faces, segments, groups, check, advance):
            check()
            positions = range(batch[0].first, batch[-1].last + 1)
            times = {
                i: _time_ms(video, i)
                for i in range(positions.start, positions.stop + 1)
            }
            images: dict[int, Image] = {}
            previous: Image | None = None
            cuts = []
            with closing(decode(video, positions, 640, checkpoint=check)) as decoded:
                for i, png in decoded:
                    check()
                    image = cv2.imdecode(
                        np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE
                    )
                    if image is None:
                        raise ValueError("Не удалось прочитать кадр MKV.")
                    images[i] = np.asarray(image, dtype=np.uint8)
                    small = cv2.resize(
                        images[i], (32, 18), interpolation=cv2.INTER_AREA
                    )
                    if (
                        previous is not None
                        and cv2.absdiff(previous, small).mean() > 35
                    ):
                        cuts.append(i)
                    previous = np.asarray(small, dtype=np.uint8)
            # Между пачками сохраняем лишь пересечение: геометрию для
            # проверки продолжения и уже учтённые отсчёты, без изображений.
            for track in tracks:
                track.boxes = {i: b for i, b in track.boxes.items() if i in positions}
                track.scored = {
                    ms for ms in track.scored if ms >= times[positions.start]
                }
                track.anchors.clear()
            tracks = [t for t in tracks if t.boxes]
            for window in batch:
                check()
                for cut in cuts:
                    if cut <= window.anchor:
                        window.first = max(window.first, cut)
                    else:
                        window.last = min(window.last, cut - 1)
                _collect(window, images, times, faces, tracks, votes, check)
            for track in tracks:
                _observe(
                    track, batch, images, times, audio, offset_ms, votes, score, check
                )
            for window in batch:
                advance()
                check()
    check()
    return [v.finish() for v in votes]
