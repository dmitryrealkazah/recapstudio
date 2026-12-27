"""Подсказки о говорящих без изменения каталога и расшифровки."""

import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from itertools import batched, pairwise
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
    partial: set[str] = field(default_factory=set)
    competing: bool = False


# @requirement REQ-FACT-006
def _align(anchor: Image, other: Image, face: Face) -> Image | None:
    """Каждый сосед привязывается к проверенному лицу, без дрейфа рамки."""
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
    if other is anchor:
        return ref
    x0, y0 = max(0, x - w // 4), max(0, y - h // 4)
    region = other[y0 : y + h // 2 + h // 4, x0 : x + w + w // 4]
    match = cv2.matchTemplate(region, head, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(match)
    aligned = other[y0 + dy : y0 + dy + h, x0 + dx : x0 + dx + w]
    if score < 0.85 or aligned.shape != ref.shape:
        return None
    if cv2.absdiff(head, aligned[: h // 2]).mean() > 12:
        return None
    return aligned


def _mouth(first: Image, second: Image, profiles: bool = False) -> bool | None:
    """Изменение области рта относительно остальной части совмещённого лица."""
    h, w = first.shape
    delta = cv2.absdiff(first, second)
    mask = np.zeros_like(delta, dtype=bool)
    mask[3 * h // 5 : 9 * h // 10, w // 4 : 3 * w // 4] = True
    background = float(delta[~mask].mean())
    if background > 12:
        return None
    # При небольшом открытии рта меняется лишь часть прямоугольника.
    mouth = delta[mask]
    if profiles:
        # Узкая щель губ может занимать лишь несколько строк. Ищем полосу
        # изменений по обе стороны центра, а не одиночное пятно на щеке.
        center = delta[3 * h // 5 : 9 * h // 10, w // 3 : 2 * w // 3]
        left, right = np.array_split(center, 2, axis=1)
        bilateral = np.minimum(left.mean(axis=1), right.mean(axis=1))
        return bool(
            mouth.mean() > 2 + 1.8 * background
            and (bilateral > 12 + 2 * background).sum() >= max(2, h // 30)
        )
    return bool(mouth.mean() > 5 + 1.6 * background and (mouth > 22).mean() > 0.06)


def _track(
    images: dict[int, Image],
    anchor: int,
    positions: list[int],
    face: Face,
    *,
    profiles: bool = False,
) -> dict[int, bool]:
    """Пары с ключом правого кадра; после потери лица не продолжаем трек."""
    reference = images[anchor]
    origin = _align(reference, reference, face)
    changes: dict[int, bool] = {}
    if origin is None:
        return changes
    middle = positions.index(anchor)
    for side in (positions[:middle][::-1], positions[middle + 1 :]):
        previous, prev_index = origin, anchor
        for i in side:
            before, after = (
                cv2.resize(images[j], (32, 18), interpolation=cv2.INTER_AREA)
                for j in (prev_index, i)
            )
            if cv2.absdiff(before, after).mean() > 35:
                break
            current = _align(reference, images[i], face)
            if current is None:
                break
            moved = _mouth(previous, current, profiles)
            if moved is None:
                break
            changes[max(prev_index, i)] = moved
            previous, prev_index = current, i
    return changes


def _inspect(
    video: AdmittedVideo,
    faces: dict[int, list[Face]],
    story: Dialogue | None,
    segments: list[Segment],
    groups: list[Voice],
    check: Callable[[], None],
    advance: Callable[[], None],
    *,
    profile_mask: list[bool] | None = None,
) -> list[_Evidence]:
    for event in story["events"] if story is not None else []:
        for ref in event.get("frames", []):
            key = ref["frameId"]
            i = int(key[1:])
            if (
                key != f"f{i}"
                or not 0 <= i < len(video.pts)
                or _time_ms(video, i) != ref["timeMs"]
            ):
                raise ValueError("Опорный кадр не соответствует времени MKV.")
    # Событие может ссылаться лишь на один из кадров каталога. Номера
    # остальных проверяем по сетке MKV; decode также сверяет PTS при чтении.
    if any(not 0 <= i < len(video.pts) for i in faces):
        raise ValueError("Кадр каталога вне видео.")
    step = max(1, round(video.film.source.fps / 12))
    profiles = profile_mask is not None
    radius = (7 if profiles else 4) * step
    results = [_Evidence() for _ in segments]
    ends = [s["endMs"] for s in segments]
    pending: list[tuple[int, list[int], dict[int, list[int]]]] = []
    for i in sorted(faces):
        check()
        window = [
            j
            for j in range(i - radius, i + radius + 1, step)
            if 0 <= j < len(video.pts)
        ]
        times = [_time_ms(video, j) for j in window]
        targets: dict[int, list[int]] = {}
        # Опора может приходиться на паузу. Сами пары должны целиком
        # принадлежать одной фразе, с голосом на большей части интервала.
        for k in range(bisect_left(ends, times[0]), len(segments)):
            start, end = segments[k]["startMs"], ends[k]
            if start >= times[-1]:
                break
            if profile_mask is not None and not profile_mask[k]:
                continue
            pairs = [
                j
                for j, (left, right) in zip(window[1:], pairwise(times), strict=True)
                if start <= left < right < end
                and groups[k].sounding(left, right, start)
            ]
            if len(pairs) >= 2:
                targets[k] = pairs
        if targets:
            if profiles:
                # Для совмещения нужен непрерывный путь от опоры до обеих
                # границ каждой пары, но не хвосты окна за этими парами.
                first = min(i, min(p[0] for p in targets.values()) - step)
                last = max(i, max(p[-1] for p in targets.values()))
                window = list(range(first, last + 1, step))
            pending.append((i, window, targets))
        else:
            advance()
    # Один проход по каждой пачке соседних опор, а не по фильму на фразу.
    for batch in batched(pending, 24):
        check()
        positions = sorted({j for _, window, _ in batch for j in window})
        images: dict[int, Image] = {}
        with closing(decode(video, positions, 512, checkpoint=check)) as decoded:
            for j, png in decoded:
                check()
                image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError("Не удалось прочитать кадр для проверки губ.")
                images[j] = np.asarray(image, dtype=np.uint8)
        for i, window, targets in batch:
            check()
            for k in targets:
                results[k].frames.append(f"f{i}")
            tracks = [
                (_track(images, i, window, face, profiles=profiles), face)
                for face in faces[i]
            ]
            for k, pairs in targets.items():
                result = results[k]
                # Пропажу второго лица нельзя принять за его молчание.
                shared = [j for j in pairs if all(j in track for track, _ in tracks)]
                if len(shared) < 2:
                    result.unstable = True
                # Считаем рамки одной опоры до объединения по ID персонажа.
                active_boxes = 0
                for track, face in tracks:
                    if not any(track.get(j) for j in pairs):
                        continue
                    active_boxes += 1
                    if sum(track[j] for j in shared) >= 2:
                        result.moving[face["id"]] = face["name"]
                    else:
                        result.partial.add(face["id"])
                if active_boxes > 1:
                    result.competing = True
            advance()
    return results


_NARRATION = re.compile(
    r"^\s*(?:тем временем|в это время|спустя|прошло|на следующий день|"
    r"ранее в сериале|вскоре|позже|наш герой|наша героиня)\b",
    re.IGNORECASE,
)
_DIRECT = re.compile(
    r'[?!«»":]|^\s*[-—–]|\b(?:я|мы|ты|вы|мне|меня|нас|нам|тебе|тебя|вам|вас|мой|твой|ваш)\b',
    re.IGNORECASE,
)
_THIRD_PERSON = re.compile(
    r"^(?:(?i:но|и|а|тогда|затем|однако|после этого)\s+)?"
    r"(?:(?i:он|она|они|мужчина|женщина|девушка|парень|мать|отец|сын|дочь|герой|героиня)"
    r"|[А-ЯЁ][а-яё]{2,})\s+"
    r"(?:(?i:не|уже|всё же|снова|наконец|так и|сразу|вдруг)\s+){0,3}"
    r"(?i:(?:[а-яё]{2,}[аяеёиоуыю]|бы|жи|да)л[аио]?(?:ся|сь)?|[а-яё]*ш[её]л|[а-яё]*шл[аио])\b"
)


def _narrative(text: str) -> bool:
    text = text.strip()
    return not _DIRECT.search(text) and bool(
        _NARRATION.search(text) or _THIRD_PERSON.match(text)
    )


def _summaries(
    segments: list[Segment],
    groups: list[Voice],
    evidence: list[_Evidence],
    *,
    profile_mask: list[bool] | None = None,
) -> list[Json]:
    matches: dict[str, set[str]] = defaultdict(set)
    narration: dict[str, int] = defaultdict(int)
    for i, (segment, group, item) in enumerate(
        zip(segments, groups, evidence, strict=True)
    ):
        # Пропущенная проверка губ не подтверждает закадровую речь.
        if profile_mask is not None and not profile_mask[i]:
            continue
        matches[group.label].update(item.moving)
        if (
            group.label
            and not item.unstable
            and not item.partial
            and _narrative(segment["text"])
        ):
            narration[group.label] += 1
    result: list[Json] = []
    for segment, group, item in zip(segments, groups, evidence, strict=True):
        name, status = "", "unknown"
        if not group.label:
            reason = group.reason
        elif item.unstable:
            reason = "Не удалось устойчиво совместить лицо; возможна смена плана."
        elif item.competing:
            reason = "На одной опоре меняется область рта у разных лиц."
        elif len(matches[group.label]) > 1:
            reason = "В этой группе голоса движение губ у разных лиц."
        elif item.partial - item.moving.keys():
            reason = (
                "Есть отдельное изменение области рта, но нет однозначной артикуляции."
            )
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
            and _narrative(segment["text"])
        ):
            status = "narrator"
            reason = "Повторяющийся голос в нескольких повествовательных фразах без подтверждения по губам."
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
    *,
    wespeaker: bool = False,
    profiles: bool = False,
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
    faces = catalogue(project, story)
    total = len(segments) + len(faces) + 1
    done = 0

    def advance() -> None:
        nonlocal done
        done += 1
        progress(done, total)
        check()

    if profiles:
        from backend.generation import diarization, speaker_profiles

        groups = diarization.voices(film, speech, stop, advance)
        evidence = speaker_profiles.inspect(
            video, faces, segments, groups, check, advance, story=story
        )
        result = speaker_profiles.summaries(segments, groups, evidence)
    else:
        classify = None
        if wespeaker:
            from backend.generation.speakers_wespeaker import classifier

            classify = classifier(stop)
        groups = voices(film, speech, stop, advance, classify)
        evidence = _inspect(video, faces, story, segments, groups, check, advance)
        result = _summaries(segments, groups, evidence)
    _check_film(film, video)
    progress(total, total)
    check()
    return {"speakers": result}
