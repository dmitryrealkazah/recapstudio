"""Локальная выборка по PTS события, без повторного поиска планов."""

from base64 import b64encode
from bisect import bisect_left
from contextlib import closing
from itertools import pairwise
from threading import Event

from backend.cast import store
from backend.contracts.generation import Dialogue, FrameRef
from backend.generation import characters
from backend.generation.dialogue import _PROFILE, Json, _check
from backend.generation.story_frames import _time_ms
from backend.project import ProjectFile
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
    frames: list[Json] = []
    # Не декодируем длинные промежутки между редкими точками выборки.
    begin = 0
    for index, pos in enumerate(positions, 1):
        if index < len(positions) and time(positions[index]) - time(pos) <= 5000:
            continue
        _check(stop)
        with closing(
            decode(video, positions[begin:index], 512, checkpoint=lambda: _check(stop))
        ) as decoded:
            for i, png in decoded:
                _check(stop)
                marked = characters.marked(png, faces.get(i, []))
                frames.append(
                    {
                        "frameId": f"f{i}",
                        "timeMs": time(i),
                        "original": i in original,
                        "png": b64encode(marked).decode("ascii"),
                    }
                )
        begin = index
    assert project.draft.film is not None
    _check_film(project.draft.film, video)
    return start, end, frames
