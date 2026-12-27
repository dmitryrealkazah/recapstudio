"""Проверка оснований имени в одном снимке каталога, без записи в него."""

import re
from base64 import b64encode
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import closing
from itertools import pairwise
from threading import Event

from backend.cast import name_model, store
from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation import characters, speakers
from backend.generation.dialogue import Json, _check, _escaped_json
from backend.generation.speakers_audio import voices
from backend.generation.story_frames import _time_ms
from backend.inference.local_api import Target, connect
from backend.inference.server import Server
from backend.models.profiles import default_settings
from backend.project import AdmittedVideo, ProjectFile
from backend.project.admission import admit
from backend.shots import _check_film
from backend.shots.decode import decode


def _near(segments: list[Segment], i: int) -> range:
    start = i
    end = i + 1
    if i and segments[i]["startMs"] - segments[i - 1]["endMs"] < 2000:
        start -= 1
    if end < len(segments) and segments[end]["startMs"] - segments[i]["endMs"] < 2000:
        end += 1
    return range(start, end)


def _windows(
    segments: list[Segment], indices: list[int], limit: int
) -> Iterator[tuple[range, list[int]]]:
    """По соседу с каждой стороны. Не декодируем промежутки между сценами."""
    window = range(0)
    active: list[int] = []
    for i in indices:
        near = _near(segments, i)
        if active and (near.start >= window.stop or near.stop - window.start > limit):
            yield window, active
            active = []
        window = range(window.start, near.stop) if active else near
        active.append(i)
    if active:
        yield window, active


def _images(
    video: AdmittedVideo,
    selected: dict[int, int],
    segments: list[Segment],
    boxes: characters.Annotations,
    check: Callable[[], None],
) -> tuple[list[Json], dict[str, Json]]:
    images: list[Json] = []
    photos: dict[str, Json] = {}
    with closing(decode(video, sorted(selected), 448, checkpoint=check)) as decoded:
        for f, png in decoded:
            check()
            label = {
                "frameId": f"f{f}",
                "segmentId": segments[selected[f]]["segmentId"],
                "faces": [face["id"] for face in boxes[f]],
            }
            data = b64encode(characters.marked(png, boxes[f])).decode("ascii")
            photos[f"f{f}"] = {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + data},
            }
            images.extend(
                [{"type": "text", "text": _escaped_json(label)}, photos[f"f{f}"]]
            )
    return images, photos


def _profile_reason(person: str) -> str:
    return (
        f" Голосовой профиль указывает на {person}: движение губ подтверждено"
        " в других репликах, но не в этой."
    )


# @requirement REQ-CAST-009
def _evidence(
    row: Json,
    segments: list[Segment],
    i: int,
    frames: dict[str, tuple[int, dict[str, str]]],
    speaking: dict[int, str],
    hints: dict[int, str] | None = None,
) -> tuple[Json, bool] | None:
    segment = segments[i]
    speaker, other = row["speaker"], row["addressee"]
    intro = row["kind"] == "self"
    if not name_model.literal(segment["text"], row["name"], row["kind"]):
        return None
    owner = speaker if intro else other
    if not owner or speaker == other or row["frameId"] not in frames:
        return None
    j, faces = frames[row["frameId"]]
    near = set(_near(segments, i))
    if owner not in faces or j not in near or (intro and j != i):
        return None
    visible = {p for k, ids in frames.values() if k in near for p in ids}
    during = {p for k, ids in frames.values() if k == i for p in ids}
    if (speaker and speaker not in during) or (other and other not in visible):
        return None
    confirmed = speaking.get(i, "")
    if confirmed and speaker and confirmed != speaker:
        return None
    if confirmed == other and confirmed:
        return None
    strong = bool(confirmed and confirmed == speaker)
    reason = "Представление." if intro else "Обращение."
    # @requirement REQ-FACT-010
    profile = (hints or {}).get(i)
    conflict = bool(profile and (profile == other or (speaker and profile != speaker)))
    if profile:
        reason += _profile_reason(profile)
        if conflict:
            reason += " Профиль противоречит распределению ролей."
        strong = False
        speaker = ""
    elif not strong:
        if hints is not None:
            speaker = ""
        reason += " Говорящий не подтверждён по голосу и движению губ."
    elif (
        intro
        and not re.search(r"\b(?:я|меня|мо[её] имя)\b", segment["text"], re.IGNORECASE)
        and not (
            i - 1 in near
            and speaking.get(i - 1) == speaker
            and re.search(r"\bпредставиться\b", segments[i - 1]["text"], re.IGNORECASE)
            or i + 1 in near
            and speaking.get(i + 1) not in (None, speaker)
            and re.search(
                rf"\bприятно,\s*{re.escape(row['name'])}\b",
                segments[i + 1]["text"],
                re.IGNORECASE,
            )
        )
    ):
        strong = False
        reason += " Отдельное имя без подтверждения знакомства."
    elif not intro and (
        len(visible) != 2 or not any(speaking.get(k) == other for k in near - {i})
    ):
        strong = False
        reason += " Нет однозначной встречной реплики адресата."
    else:
        reason += " Голос и движение губ согласуются с распределением ролей."
    return {
        "name": row["name"],
        "segmentId": segment["segmentId"],
        "text": segment["text"],
        "timeMs": segment["startMs"],
        "frameId": row["frameId"],
        "jpeg": faces[owner],
        "speaker": speaker,
        "addressee": other,
        "subject": owner,
        "reason": reason,
        "conflict": conflict,
    }, strong


def _sources(claims: list[tuple[Json, bool]]) -> Iterator[tuple[Json, bool]]:
    """Рамка и заполненность ролей не превращают одну фразу в две."""
    grouped: dict[tuple[str, str, str], list[tuple[Json, bool]]] = defaultdict(list)
    for row, strong in claims:
        key = (row["subject"], row["name"].casefold(), row["segmentId"])
        grouped[key].append((row, strong))
    for variants in grouped.values():
        source, strong = max(
            variants, key=lambda pair: (pair[0].get("conflict", False), pair[1])
        )
        item = source.copy()
        mixed = len({v["addressee"] == v["subject"] for v, _ in variants}) > 1
        conflict = mixed
        for role in ("speaker", "addressee"):
            ids = {v[role] for v, _ in variants if v[role]}
            conflict |= len(ids) > 1
            item[role] = next(iter(ids)) if len(ids) == 1 and not mixed else ""
        if conflict:
            item["conflict"] = True
            item["reason"] += " Расходятся роли участников одной реплики."
        yield item, strong and not conflict


def _confirmed(
    intros: list[tuple[int, Json]],
    addresses: list[tuple[int, Json]],
    independent: Callable[[Json, Json], bool],
) -> str:
    # Сначала наиболее разнесённые эпизоды. Повтор знакомства в конце
    # не отменяет независимого обращения в середине фильма.
    for episode, intro in intros:
        for other, address in sorted(
            addresses, key=lambda pair: abs(pair[0] - episode), reverse=True
        ):
            if other != episode and independent(intro, address):
                return str(intro["name"])
    return ""


# @requirement REQ-CAST-007
def _resolve(
    groups: set[str],
    claims: list[tuple[Json, bool]],
    segments: list[Segment],
    independent: Callable[[Json, Json], bool],
) -> dict[str, Json]:
    """Один голос не может подтвердить себя повторами или несколькими кадрами."""
    result: dict[str, Json] = {p: {"name": "", "evidence": []} for p in groups}
    owners: dict[str, set[str]] = defaultdict(set)
    names: dict[str, set[str]] = defaultdict(set)
    # Экспериментальная граница эпизодов — разрыв диалога, а не смена
    # плана, номер запроса или несколько реплик в одном знакомстве.
    breaks = [
        b["startMs"] for a, b in pairwise(segments) if b["startMs"] - a["endMs"] >= 5000
    ]
    intros: dict[str, list[tuple[int, Json]]] = defaultdict(list)
    addresses: dict[str, list[tuple[int, Json]]] = defaultdict(list)
    for item, strong in _sources(claims):
        p, name = item["subject"], item["name"].casefold()
        owners[name].add(p)
        names[p].add(name)
        result[p]["evidence"].append(item)
        if strong:
            episodes = intros if p == item["speaker"] else addresses
            episodes[p].append((bisect_left(breaks, item["timeMs"] + 1), item))
    for p, values in names.items():
        rows = result[p]["evidence"]
        if (
            len(values) > 1
            or any(len(owners[n]) > 1 for n in values)
            or any(row.get("conflict") for row in rows)
        ):
            for item in rows:
                item["conflict"] = True
                item["reason"] += " Противоречивые назначения имени."
        else:
            result[p]["name"] = _confirmed(intros[p], addresses[p], independent)
            if result[p]["name"]:
                continue
            for item in rows:
                item["reason"] += (
                    " Нет пары представление — обращение в разных эпизодах."
                )
    return result


# @requirement REQ-CAST-009
def _review_exchanges(
    result: dict[str, Json],
    segments: list[Segment],
    exchanges: dict[int, list[Json]],
    seen: dict[int, dict[str, tuple[str, str]]],
    hints: dict[int, str] | None = None,
) -> None:
    """Добавляем подсказки после разрешения конфликтов, не как назначения."""
    attributed = {
        row["segmentId"] for group in result.values() for row in group["evidence"]
    }
    for start, rows in exchanges.items():
        scene = range(start, start + 4)
        people = {p for j in scene for p in seen.get(j, {})}
        if len(people) != 2:
            continue
        for i, row in enumerate(rows, start + 1):
            if row["segmentId"] in attributed:
                continue
            reason = (
                "Знакомство двух участников. Неизвестно, кому принадлежит имя."
                " Кадр из сцены для ручной проверки."
            )
            if hints and i in hints:
                reason += _profile_reason(hints[i])
            for p in people:
                nearest = min(
                    (j for j in scene if p in seen.get(j, {})), key=lambda j: abs(j - i)
                )
                frame, jpeg = seen[nearest][p]
                result[p]["evidence"].append(
                    {
                        "name": row["name"],
                        "segmentId": row["segmentId"],
                        "text": segments[i]["text"],
                        "timeMs": segments[i]["startMs"],
                        "frameId": frame,
                        "jpeg": jpeg,
                        "speaker": "",
                        "addressee": "",
                        "subject": "",
                        "reason": reason,
                        "conflict": False,
                    }
                )


def identify(
    project: ProjectFile,
    speech: Transcript,
    target: Target,
    stop: Event,
    progress: Callable[[int, int], None],
    profiles: bool = False,
    dialogue: list[Json] | None = None,
) -> dict[str, Json]:
    def check() -> None:
        _check(stop)

    check()
    cast = store._load(project)
    if not cast:
        raise ValueError("Сначала распознайте персонажей.")
    groups = set(cast.groups)
    segments = speech["segments"]
    index = {s["segmentId"]: i for i, s in enumerate(segments)}
    if len(index) != len(segments):
        raise ValueError("Повторный ID реплики.")
    # @requirement REQ-CAST-009
    if dialogue is not None:
        for segment, line in zip(segments, dialogue, strict=True):
            line.pop("mentionedName", None)
            if mentioned := name_model.mentioned_name(segment["text"]):
                line["mentionedName"] = mentioned
    empty: dict[str, Json] = {p: {"name": "", "evidence": []} for p in groups}
    if not any(not g.excluded for g in cast.groups.values()) or not segments:
        progress(1, 1)
        return empty
    batch = 96 if target["context"] >= 32768 else 32
    blocks = range(0, len(segments), batch)
    total = len(blocks) + 2 * len(segments) + 1
    if profiles:
        total += len(
            {
                f["frame"]
                for g in cast.groups.values()
                if not g.excluded
                for f in g.faces.values()
            }
        )
    done = 0

    def advance() -> None:
        nonlocal done
        done += 1
        progress(done, total)
        check()

    claims: list[tuple[Json, bool]] = []
    samples: dict[str, Json] = {}
    result = empty
    with connect(target, default_settings(), stop, Server, reply_tokens=4096) as server:
        candidates: dict[int, list[Json]] = defaultdict(list)
        for start in blocks:
            for row in name_model.select(server, stop, segments, start, start + batch):
                i = index[row["segmentId"]]
                if dialogue is None or "mentionedName" not in dialogue[i]:
                    candidates[i].append(row)
            advance()
        exchanges = {}
        for start in range(len(segments) - 3):
            rows = name_model.exchange(segments[start : start + 4])
            if not rows or any(
                j + 1 not in _near(segments, j) for j in range(start, start + 3)
            ):
                continue
            exchanges[start] = rows
            for i, row in enumerate(rows, start + 1):
                if not any(
                    c["name"].casefold() == row["name"].casefold()
                    for c in candidates[i]
                ):
                    candidates[i].append(row)
        name_model.addresses(segments, candidates, stop)
        if candidates:
            video = admit(project, stop)
            film = project.draft.film
            assert film is not None
            if dialogue is not None:
                audio = []
            elif profiles:
                from backend.generation import diarization

                audio = diarization.voices(film, speech, stop, advance)
            else:
                audio = voices(film, speech, stop, advance)
            boxes: characters.Annotations = {}
            thumbs: dict[int, dict[str, str]] = {}
            for p, group in cast.groups.items():
                if group.excluded:
                    continue
                for face in group.faces.values():
                    check()
                    f = face["frame"]
                    if (
                        not 0 <= f < len(video.pts)
                        or _time_ms(video, f) != face["timeMs"]
                    ):
                        raise ValueError("Кадр каталога не соответствует MKV.")
                    # Локальная метка T75 — ID, а не изменяемое имя автора.
                    boxes.setdefault(f, []).append(
                        {"id": p, "name": p, "box": face["box"]}
                    )
                    thumbs.setdefault(f, {})[p] = face["jpeg"]
            positions = sorted(boxes)
            times = [_time_ms(video, f) for f in positions]
            seen: dict[int, dict[str, tuple[str, str]]] = {
                j: {} for start in exchanges for j in range(start, start + 4)
            }
            story = Dialogue(
                dialogueId="", transcriptId=speech["transcriptId"], events=[], lines=[]
            )
            # @requirement REQ-FACT-010
            profile_hints = None
            # @requirement REQ-CAST-010
            if dialogue is not None:
                speaking = {}
                profile_hints = {}
                for i, row in enumerate(dialogue):
                    if row["status"] != "candidate" or not row["faceId"]:
                        continue
                    if row["basis"] == "direct":
                        speaking[i] = row["faceId"]
                    elif row["basis"] == "profile":
                        profile_hints[i] = row["faceId"]
            elif profiles:
                from backend.generation import speaker_profiles

                evidence = speaker_profiles.inspect(
                    video, boxes, segments, audio, check, advance
                )
                check()
                speaking, profile_hints = speaker_profiles.bindings(
                    segments, audio, evidence
                )
            for window, active in _windows(
                segments, sorted(candidates), 9 if batch == 96 else 4
            ):
                check()
                frames: dict[str, tuple[int, dict[str, str]]] = {}
                selected: dict[int, int] = {}
                for i in window:
                    start_ms, end_ms = segments[i]["startMs"], segments[i]["endMs"]
                    part = positions[
                        bisect_left(times, start_ms) : bisect_left(times, end_ms)
                    ]
                    # Для состава знакомства важны и лица между кадрами модели.
                    if i in seen:
                        for f in part:
                            for p, jpeg in thumbs[f].items():
                                seen[i].setdefault(p, (f"f{f}", jpeg))
                    if part:
                        for f in (part[len(part) // 4], part[3 * len(part) // 4]):
                            selected[f] = i
                            frames[f"f{f}"] = (i, thumbs[f])
                if selected:
                    if not profiles and dialogue is None:
                        local = segments[window.start : window.stop]
                        sound = audio[window.start : window.stop]
                        evidence = speakers._inspect(
                            video,
                            {f: boxes[f] for f in selected},
                            story,
                            local,
                            sound,
                            check,
                            check,
                        )
                        hints = speakers._summaries(local, sound, evidence)
                        speaking = {
                            i: h["name"]
                            for i, h in zip(window, hints, strict=True)
                            if h["status"] == "candidate"
                        }
                    images, photos = _images(video, selected, segments, boxes, check)
                    context_slice = slice(max(0, window.start - 2), window.stop + 2)
                    rows = name_model.verify(
                        server,
                        stop,
                        {s["segmentId"]: s["text"] for s in segments[context_slice]},
                        [c for i in active for c in candidates[i]],
                        images,
                        dialogue[context_slice] if dialogue is not None else None,
                    )
                    for row in rows:
                        claim = _evidence(
                            row,
                            segments,
                            index[row["segmentId"]],
                            frames,
                            speaking,
                            profile_hints,
                        )
                        if claim:
                            claims.append(claim)
                            if claim[1]:
                                samples[row["frameId"]] = photos[row["frameId"]]
                for _ in active:
                    advance()

            def independent(first: Json, second: Json) -> bool:
                scenes: list[Json] = []
                for item in (first, second):
                    i = index[item["segmentId"]]
                    context = {
                        "text": item["text"],
                        "neighbors": [segments[j]["text"] for j in _near(segments, i)],
                    }
                    scenes.extend(
                        [
                            {"type": "text", "text": _escaped_json(context)},
                            samples[item["frameId"]],
                        ]
                    )
                return name_model.independent(server, stop, scenes)

            result = _resolve(groups, claims, segments, independent)
            _review_exchanges(result, segments, exchanges, seen, profile_hints)
            _check_film(film, video)
    progress(total, total)
    check()
    return result
