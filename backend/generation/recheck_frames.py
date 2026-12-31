"""Локальная выборка по PTS события, без повторного поиска планов."""

from base64 import b64decode, b64encode
from bisect import bisect_left
from contextlib import closing
from itertools import pairwise
from threading import Event

from backend.cast import store
from backend.contracts.generation import Dialogue, FrameRef
from backend.generation import characters
from backend.generation.dialogue import _PROFILE, Json, _check
from backend.generation.story_frames import _time_ms
from backend.project import AdmittedVideo, ProjectFile
from backend.project.admission import admit
from backend.shots import _check_film
from backend.shots.decode import decode


# @requirement REQ-CAST-006
def catalogue(project: ProjectFile, story: Dialogue) -> characters.Annotations:
    if story.get("mode") != "characters":
        return {}
    version, faces = store.annotations(project)
    if version != story.get("castId"):
        raise ValueError("Каталог персонажей хронологии изменился.")
    return faces


def _positions(first: int, last: int, original: set[int], step: int) -> list[int]:
    # Сначала границы и опоры, затем середины самых длинных пробелов.
    # У длинного события оставляем место и для новых кадров.
    limit = _PROFILE.max_images_per_request
    anchors = sorted({first, last, *original})
    selected = set(anchors)
    if len(anchors) >= limit:
        n = limit // 2
        selected = {anchors[round(i * (len(anchors) - 1) / (n - 1))] for i in range(n)}
    # Край фразы за пределами опор не заменяет кадр между ними.
    gaps = sorted(pairwise(sorted(original)), key=lambda p: p[1] - p[0], reverse=True)
    for left, right in gaps:
        if right - left <= 1 or len(selected) >= limit:
            break
        selected.add((left + right) // 2)
    while 1 < len(selected) < limit:
        left, right = max(pairwise(sorted(selected)), key=lambda p: p[1] - p[0])
        if right - left <= 1 or (right - left <= step and selected - original):
            break
        selected.add((left + right) // 2)
    return sorted(selected)


# @requirement REQ-REV-002
def extract(
    project: ProjectFile,
    refs: list[FrameRef],
    start: int,
    end: int,
    faces: characters.Annotations,
    stop: Event,
    long_side: int = 512,
) -> tuple[int, int, list[Json]]:
    video = admit(project, stop)
    count = len(video.pts)
    original: set[int] = set()
    for ref in refs:
        key = ref["frameId"]
        i = int(key[1:])
        if key != f"f{i}" or not 0 <= i < count or _time_ms(video, i) != ref["timeMs"]:
            raise ValueError("Опорный кадр не соответствует времени MKV.")
        original.add(i)

    if len(original) == 1 and end - start < 1000:
        center = refs[0]["timeMs"]
        start, end = min(start, center - 1000), max(end, center + 1000)
    start, end = max(0, start), min(_time_ms(video, count), end)

    def time(index: int) -> int:
        return _time_ms(video, index)

    first = bisect_left(range(count), start, key=time)
    last = bisect_left(range(count), end, key=time) - 1
    if first > last:
        raise ValueError("В выбранном интервале нет кадров MKV.")
    positions = _positions(first, last, original, round(video.film.source.fps / 5))
    return (
        start,
        end,
        _decode(project, video, positions, original, faces, stop, long_side),
    )


# @requirement REQ-FACT-003
def extract_windows(
    project: ProjectFile,
    windows: list[tuple[int, int]],
    phrases: list[tuple[int, int]],
    stop: Event,
    long_side: int,
) -> list[Json]:
    """Одна сетка MKV для всех непересекающихся разрешённых интервалов."""
    video = admit(project, stop)

    def time(index: int) -> int:
        return _time_ms(video, index)

    grid = range(len(video.pts))
    available: list[int] = []
    for start, end in windows:
        _check(stop)
        first = bisect_left(grid, start, key=time)
        after = bisect_left(grid, end, lo=first, key=time)
        available.extend(range(first, after))
    if not available:
        raise ValueError("Нет кадров MKV в доступных интервалах целевых фраз.")

    # Берём последний разрешённый кадр первой заканчивающейся фразы.
    # Он может одновременно покрыть несколько перекрывающихся фраз.
    selected: list[int] = []
    for start, end in sorted(phrases, key=lambda span: span[1]):
        _check(stop)
        if selected and time(selected[-1]) >= start:
            continue
        after = bisect_left(available, end, key=time)
        if after and time(available[after - 1]) >= start:
            selected.append(available[after - 1])

    def spread(items: list[int], count: int) -> list[int]:
        if len(items) <= count:
            return items
        if count == 1:
            return [items[len(items) // 2]]
        return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]

    limit = _PROFILE.max_images_per_request
    if len(selected) > limit:
        selected = spread(selected, limit)
    elif len(selected) < limit:
        rest = [i for i in available if i not in selected]
        selected.extend(spread(rest, limit - len(selected)))
        selected.sort()
    return _decode(project, video, selected, set(), {}, stop, long_side)


# @requirement REQ-FACT-008
def claim_frame(project: ProjectFile, ref: Json, stop: Event) -> Json:
    _check(stop)
    video = admit(project, stop)
    key = ref["frameId"]
    pos = int(key[1:])
    if (
        key != f"f{pos}"
        or not 0 <= pos < len(video.pts)
        or _time_ms(video, pos) != ref["timeMs"]
    ):
        raise ValueError("Кадр утверждения не соответствует времени MKV.")
    (frame,) = _decode(project, video, [pos], {pos}, {}, stop, 768)
    _check(stop)
    if frame["frameId"] != key:
        raise ValueError("Декодирован другой кадр.")
    return frame


def _decode(
    project: ProjectFile,
    video: AdmittedVideo,
    positions: list[int],
    original: set[int],
    faces: characters.Annotations,
    stop: Event,
    long_side: int,
) -> list[Json]:
    frames: list[Json] = []
    # Не декодируем длинные промежутки между редкими точками выборки.
    begin = 0
    for index, pos in enumerate(positions, 1):
        if (
            index < len(positions)
            and _time_ms(video, positions[index]) - _time_ms(video, pos) <= 5000
        ):
            continue
        _check(stop)
        with closing(
            decode(
                video,
                positions[begin:index],
                long_side,
                checkpoint=lambda: _check(stop),
            )
        ) as decoded:
            for i, png in decoded:
                _check(stop)
                marked = characters.marked(png, faces.get(i, []))
                frames.append(
                    {
                        "frameId": f"f{i}",
                        "timeMs": _time_ms(video, i),
                        "original": i in original,
                        "png": b64encode(marked).decode("ascii"),
                    }
                )
        begin = index
    assert project.draft.film is not None
    _check_film(project.draft.film, video)
    return frames


def previews(frames: list[Json], stop: Event) -> list[Json]:
    # Ограничиваем именно сумму строк base64: у PNG даже при 512 px есть
    # накладные расходы. Каждый раз уменьшаем исходные кадры, не их копии.
    limit = 12 * 1024**2
    side = _PROFILE.image_long_side_px
    result = frames
    while sum(len(f["png"]) for f in result) > limit:
        _check(stop)
        if side < 1:
            raise ValueError("Кадры проверки превышают допустимый размер для показа.")
        result = _resize(frames, side, stop)
        side = side * 9 // 10
    return result


def _resize(frames: list[Json], side: int, stop: Event) -> list[Json]:
    import cv2
    import numpy as np

    result: list[Json] = []
    for frame in frames:
        _check(stop)
        raw = np.frombuffer(b64decode(frame["png"]), np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Не удалось прочитать кадр проверки.")
        scale = side / max(image.shape[:2])
        if scale >= 1:
            result.append(frame)
            continue
        height, width = image.shape[:2]
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png", small)
        if not ok:
            raise ValueError("Не удалось подготовить кадр для показа.")
        result.append({**frame, "png": b64encode(png.tobytes()).decode("ascii")})
    return result
