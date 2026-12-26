"""Подсказки о говорящих без изменения каталога и расшифровки."""

import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from itertools import batched
from threading import Event
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from backend.cast.store import Face
from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.recheck_frames import catalogue
from backend.generation.speakers_audio import Voice, voices
from backend.generation.story_frames import _time_ms
from backend.project import AdmittedVideo, ProjectFile
from backend.project.admission import admit
from backend.shots import _check_film
from backend.shots.decode import decode

type Json = dict[str, Any]
type Image = NDArray[np.uint8]


@dataclass
class _Evidence:
    frames: list[str] = field(default_factory=list)
    moving: dict[str, str] = field(default_factory=dict)
    unstable: bool = False


# @requirement REQ-FACT-006
def _mouth(anchor: Image, other: Image, face: Face) -> bool | None:
    """None — малое лицо, смена плана или не удалось совместить голову."""
    height, width = anchor.shape
    left, top, wide, tall = face["box"]
    x, y = round(left * width), round(top * height)
    w, h = round(wide * width), round(tall * height)
    if min(w, h) < 24 or x < 0 or y < 0 or x + w > width or y + h > height:
        return None
    # Ищем сдвиг по верхней половине, без рта. Не принимаем за
    # артикуляцию общее движение, вспышку или изменение всего лица.
    ref = anchor[y : y + h, x : x + w]
    head = ref[: h // 2]
    if head.std() < 7:
        return None
    x0, y0 = max(0, x - w // 4), max(0, y - h // 4)
    region = other[y0 : y + h // 2 + h // 4, x0 : x + w + w // 4]
    match = cv2.matchTemplate(region, head, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(match)
    aligned = other[y0 + dy : y0 + dy + h, x0 + dx : x0 + dx + w]
    if score < 0.85 or aligned.shape != ref.shape:
        return None
    delta = cv2.absdiff(ref, aligned)
    mask = np.zeros_like(delta, dtype=bool)
    mask[3 * h // 5 : 9 * h // 10, w // 4 : 3 * w // 4] = True
    background = float(delta[~mask].mean())
    if background > 12:
        return None
    return bool(delta[mask].mean() > 8 + 2 * background)


def _inspect(
    video: AdmittedVideo,
    project: ProjectFile,
    story: Dialogue,
    segments: list[Segment],
    groups: list[Voice],
    check: Callable[[], None],
    advance: Callable[[], None],
) -> list[_Evidence]:
    faces = catalogue(project, story)
    refs: set[int] = set()
    for event in story["events"]:
        for ref in event.get("frames", []):
            key = ref["frameId"]
            i = int(key[1:])
            if (
                key != f"f{i}"
                or not 0 <= i < len(video.pts)
                or _time_ms(video, i) != ref["timeMs"]
            ):
                raise ValueError("Опорный кадр не соответствует времени MKV.")
            if faces.get(i):
                refs.add(i)
    ordered = sorted(refs)
    times = [_time_ms(video, i) for i in ordered]
    step = max(1, round(video.film.source.fps / 12))
    results = [_Evidence() for _ in segments]
    pending: list[tuple[int, _Evidence]] = []
    for segment, group, result in zip(segments, groups, results, strict=True):
        check()
        start, end = segment["startMs"], segment["endMs"]
        for i in ordered[bisect_left(times, start) : bisect_left(times, end)]:
            if i < step or i + step >= len(video.pts):
                continue
            if all(
                group.active(_time_ms(video, j), start) for j in (i - step, i, i + step)
            ):
                pending.append((i, result))
    # Один проход по каждой пачке соседних опор, а не по фильму на фразу.
    for batch in batched(pending, 64):
        check()
        positions = sorted({j for i, _ in batch for j in (i - step, i, i + step)})
        images: dict[int, Image] = {}
        with closing(decode(video, positions, 512, checkpoint=check)) as decoded:
            for j, png in decoded:
                check()
                image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError("Не удалось прочитать кадр для проверки губ.")
                images[j] = np.asarray(image, dtype=np.uint8)
        for i, result in batch:
            check()
            result.frames.append(f"f{i}")
            for face in faces[i]:
                changes = [
                    _mouth(images[i], images[j], face) for j in (i - step, i + step)
                ]
                if None in changes:
                    result.unstable = True
                elif all(changes):
                    result.moving[face["id"]] = face["name"]
            advance()
    return results


_NARRATION = re.compile(
    r"^\s*(?:тем временем|в это время|спустя|прошло|на следующий день|"
    r"ранее в сериале|вскоре|позже|наш герой|наша героиня)\b",
    re.IGNORECASE,
)


def _summaries(
    segments: list[Segment], groups: list[Voice], evidence: list[_Evidence]
) -> list[Json]:
    matches: dict[str, set[str]] = defaultdict(set)
    narration: dict[str, int] = defaultdict(int)
    for segment, group, item in zip(segments, groups, evidence, strict=True):
        matches[group.label].update(item.moving)
        if group.label and not item.unstable and _NARRATION.search(segment["text"]):
            narration[group.label] += 1
    result: list[Json] = []
    for segment, group, item in zip(segments, groups, evidence, strict=True):
        name, status = "", "unknown"
        if not group.label:
            reason = group.reason
        elif item.unstable:
            reason = "Не удалось устойчиво совместить лицо; возможна смена плана."
        elif len(matches[group.label]) > 1:
            reason = "В этой группе голоса движение губ у разных лиц."
        elif item.moving:
            name = next(iter(item.moving.values()))
            reason = (
                "Во время звучания голоса меняется область рта относительно головы."
            )
            if name:
                status = "candidate"
            else:
                reason += " Имя неизвестно."
        elif (
            not matches[group.label]
            and narration[group.label] >= 3
            and _NARRATION.search(segment["text"])
        ):
            status = "narrator"
            reason = "Повторяющийся голос в повествовательных переходах без подтверждения по губам."
        elif item.frames:
            reason = "Движение губ относительно головы не подтверждено."
        else:
            reason = "Нет подходящей разметки лица во время звучания голоса."
        result.append(
            {
                "segmentId": segment["segmentId"],
                "startMs": segment["startMs"],
                "endMs": segment["endMs"],
                "voice": group.label,
                "name": name,
                "status": status,
                "reason": reason,
                "frameIds": item.frames,
            }
        )
    return result


# @requirement REQ-FACT-006
def generate_speakers(
    project: ProjectFile,
    story: Dialogue,
    speech: Transcript,
    stop: Event,
    progress: Callable[[int, int], None],
) -> Json:
    def check() -> None:
        if stop.is_set():
            raise InterruptedError("Сопоставление голосов остановлено.")

    check()
    if story["transcriptId"] != speech["transcriptId"]:
        raise ValueError("Расшифровка не соответствует хронологии.")
    video = admit(project, stop)
    film = project.draft.film
    assert film is not None
    segments = speech["segments"]
    total = len(segments) + sum(len(e.get("frames", [])) for e in story["events"]) + 1
    done = 0

    def advance() -> None:
        nonlocal done
        done += 1
        progress(done, total)
        check()

    groups = voices(film, speech, stop, advance)
    evidence = _inspect(video, project, story, segments, groups, check, advance)
    result = _summaries(segments, groups, evidence)
    _check_film(film, video)
    progress(total, total)
    check()
    return {"speakers": result}
