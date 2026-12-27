"""Прямые наблюдения и предположения по голосу на одной дорожке фильма."""

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
from threading import Event

from backend.cache.files import Files, project_lock
from backend.contracts.generation import Segment, Transcript
from backend.generation import characters, source
from backend.generation.speakers import Json, _Evidence, _narrative
from backend.generation.speakers_audio import Voice
from backend.project import ProjectFile
from backend.project.admission import admit
from backend.shots import _check_film

_VERSION = "voice-map-v2"


# @requirement REQ-FACT-011
def _suspect_timing(segment: Segment) -> bool:
    # Экспериментальная граница для русской речи: не менее 12 гласных
    # и строго больше 10 гласных в секунду по времени расшифровки.
    vowels = sum(char in "аеёиоуыэюя" for char in segment["text"].lower())
    return vowels >= 12 and vowels * 1000 > 10 * (segment["endMs"] - segment["startMs"])


def _repeated(rows: list[Json]) -> bool:
    return any(
        a["segmentId"] != b["segmentId"]
        and (a["endMs"] <= b["startMs"] or b["endMs"] <= a["startMs"])
        and set(a["frameIds"]).isdisjoint(b["frameIds"])
        for a, b in combinations(rows, 2)
    )


# @requirement REQ-FACT-012
def _observe(segment: Segment, group: Voice, item: _Evidence) -> Json:
    row: Json = {
        **segment,
        "voice": group.label,
        "frameIds": item.frames,
        "faceId": "",
        "name": "",
        "basis": "unknown",
        "status": "unknown",
    }
    if _suspect_timing(segment):
        row["voice"] = ""
        row["reason"] = (
            "Неправдоподобно быстрый темп речи. Перепроверьте границы расшифровки."
        )
    elif not group.active_ms or not (
        group.label or group.short_speech or group.local_speech
    ):
        row["voice"] = ""
        row["reason"] = group.reason or "Нет однозначного голоса."
    elif item.competing or len(item.moving) > 1:
        row.update(reason="Одновременно активны разные лица.", competing=True)
    elif item.unstable or item.partial - item.moving.keys():
        row["reason"] = "Не удалось однозначно проверить движение губ."
    elif item.frames and item.moving:
        row["observedFaceId"] = next(iter(item.moving))
        row["reason"] = "Движение губ совпадает с речью."
        if group.local_speech and not group.label:
            row["reason"] += (
                " Внутри фразы голос устойчив, но его не удалось однозначно "
                "связать с голосовым профилем фильма."
            )
    elif item.frames:
        row["reason"] = "Не подтверждено движение губ."
    else:
        row["reason"] = "Нет подходящих опорных кадров."
    return row


# @requirement REQ-FACT-010
def _summaries(
    segments: list[Segment], groups: list[Voice], evidence: list[_Evidence]
) -> list[Json]:
    rows = [_observe(*args) for args in zip(segments, groups, evidence, strict=True)]
    people: dict[str, set[str]] = defaultdict(set)
    voices: dict[str, set[str]] = defaultdict(set)
    direct: dict[str, list[Json]] = defaultdict(list)
    narration: dict[str, list[Json]] = defaultdict(list)
    competing: set[str] = set()
    for row, item in zip(rows, evidence, strict=True):
        if not (label := row["voice"]):
            continue
        if row.get("competing"):
            competing.add(label)
        for face in item.moving.keys() | item.partial:
            people[label].add(face)
            voices[face].add(label)
        if row.get("observedFaceId"):
            direct[label].append(row)
        elif (
            item.frames
            and not item.unstable
            and not item.partial
            and not item.moving
            and not item.competing
            and _narrative(row["text"])
        ):
            narration[label].append(row)

    profiles = {label for label, items in direct.items() if _repeated(items)}
    narrators = {label for label, items in narration.items() if _repeated(items)}
    # Две чистые привязки одного голоса — особый случай для ручной
    # проверки. Другие противоречия блокируют даже такую подсказку.
    for label, ids in people.items():
        if len(ids) > 2 or any(len(voices[face]) > 1 for face in ids):
            competing.add(label)
    for row, item in zip(rows, evidence, strict=True):
        label = row["voice"]
        if label and (label in competing or len(people[label]) > 1):
            row["reason"] = "Противоречивые соответствия голосов и лиц."
            if label in competing:
                row["competing"] = True
        elif observed := row.get("observedFaceId"):
            row.update(status="candidate", basis="direct", faceId=observed)
        elif item.unstable or item.partial or item.moving or item.competing:
            continue
        elif label in profiles:
            row.update(
                status="candidate",
                basis="profile",
                faceId=direct[label][0]["observedFaceId"],
                reason="По голосовому профилю: артикуляция подтверждена в других фрагментах.",
            )
        # @requirement REQ-FACT-013
        elif (
            label in narrators
            and not people[label]
            and item.frames
            and _narrative(row["text"])
        ):
            row.update(
                status="narrator",
                basis="narrator",
                reason="Повторяющийся голос в разных повествовательных фрагментах без видимого говорящего.",
            )
    return rows


# @requirement REQ-CAST-011
def support(
    rows: list[Json], suggestions: list[Json], faces: characters.Annotations
) -> list[Json]:
    frames: dict[str, set[str]] = defaultdict(set)
    for index, boxes in faces.items():
        for box in boxes:
            frames[box["id"]].add(f"f{index}")
    observations: dict[str, list[Json]] = defaultdict(list)
    voices: dict[str, set[str]] = defaultdict(set)
    people: dict[str, set[str]] = defaultdict(set)
    blocked = {row["voice"] for row in rows if row.get("competing")}
    for row in rows:
        if not (voice := row.get("voice")) or row.get("basis") in (
            "profile",
            "narrator",
        ):
            continue
        face = row.get("observedFaceId")
        if row.get("basis") == "direct":
            face = row["faceId"]
        if face and not frames[face].isdisjoint(row["frameIds"]):
            observations[face].append(row)
            voices[face].add(voice)
            people[voice].add(face)

    result = []
    for pair in suggestions:
        a, b = pair["id"], pair["targetId"]
        copy = pair.copy()
        copy.pop("voiceSupport", None)
        if (
            a != b
            and frames[a].isdisjoint(frames[b])
            and len(voices[a]) == 1
            and voices[a] == voices[b]
            and not voices[a] & blocked
            and people[next(iter(voices[a]))] == {a, b}
            and _repeated(observations[a])
            and _repeated(observations[b])
        ):
            copy["voiceSupport"] = True
        result.append(copy)
    return result


# @requirement REQ-FACT-006
# @requirement REQ-FACT-011
def analyze(
    project: ProjectFile,
    speech: Transcript,
    faces: characters.Annotations,
    model: str,
    stop: Event,
    progress: Callable[[int, int], None],
) -> list[Json]:
    if model not in ("tracks", "community"):
        raise ValueError("Неверная модель голоса.")
    segments = speech["segments"]
    total = len(segments) + len(faces) + 1
    done = 0

    def check() -> None:
        if stop.is_set():
            raise InterruptedError("Сопоставление голосов остановлено.")

    def advance() -> None:
        nonlocal done
        done += 1
        progress(done, total)
        check()

    check()
    video = admit(project, stop)
    film = project.draft.film
    assert film is not None
    geometry = {
        i: [(box["id"], box["box"]) for box in boxes] for i, boxes in faces.items()
    }
    inputs = (_VERSION, model, asdict(video.film), speech, geometry)
    key = (
        "voicemap-"
        + sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()
    )
    files = Files(project)
    files.index()
    data = files.get(key)
    check()
    if data is None:
        from backend.generation import active_faces, turns

        with source.prepare(film, speech["streamIndex"], stop) as audio:
            groups = turns.voices(
                audio.path, audio.offset_ms, segments, model, stop, advance
            )
            check()
            evidence = active_faces.inspect(
                video,
                audio.path,
                audio.offset_ms,
                faces,
                segments,
                groups,
                stop,
                advance,
            )
        check()
        rows = _summaries(segments, groups, evidence)
    else:
        rows = json.loads(data)
    progress(total, total)
    check()
    with project_lock(project):
        _check_film(film, video)
        if data is None:
            files.put(key, json.dumps(rows).encode(), stop=stop)
    names = {box["id"]: box["name"] for boxes in faces.values() for box in boxes}
    for row in rows:
        row["name"] = names.get(row["faceId"], "")
    check()
    return rows
