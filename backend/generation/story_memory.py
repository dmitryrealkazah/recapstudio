"""Индекс первоисточников внутри одной версии памяти. Не формат обмена."""

import json
import re
from copy import deepcopy
from hashlib import sha256

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.characters import Annotations
from backend.generation.dialogue import Json
from backend.generation.fact_roles import (
    Sources,
    action_polarity,
    possible_introduction,
)


def _digest(*values: object) -> str:
    return sha256(
        json.dumps(values, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _validate_sources(fact: Json, links: Sources) -> None:
    ids = fact["segmentIds"]
    expected = list(dict.fromkeys(e for sid in ids for e in links.events.get(sid, [])))
    if not ids or not set(ids) <= links.segments.keys() or fact["eventIds"] != expected:
        raise ValueError("Чужая фраза или событие факта.")
    people = [*fact["participants"].values(), *fact["knowledge"]]
    if "relationTarget" in fact:
        people.append(fact["relationTarget"])
    if any(p["characterId"] and p["characterId"] not in links.names for p in people):
        raise ValueError("Чужой персонаж факта.")
    for frame in fact["frames"]:
        fid = frame["frameId"]
        if (
            frame["eventIds"] != [e for e in expected if fid in links.event_frames[e]]
            or frame["segmentIds"] != [sid for sid in ids if fid in links.frames[sid]]
            or not (frame["eventIds"] or frame["segmentIds"])
        ):
            raise ValueError("Чужой кадр факта.")


def _speech_status(fact: Json, links: Sources) -> None:
    if "relation" in fact:
        return
    quote = " ".join(links.segments[i]["text"] for i in fact["segmentIds"])
    address = fact["participants"]["addressee"]
    sid = address["segmentId"]
    if possible_introduction(links.segments[sid]["text"], fact["roles"]["addressee"]):
        fact["roles"]["addressee"] = ""
        fact["participants"]["addressee"] = {
            "basis": "unknown",
            "characterId": "",
            "segmentId": sid,
        }
        fact.update(
            kind="uncertain",
            certainty="uncertain",
            knowledge=[],
            knownBy=[],
            text=quote,
        )
    action = fact["roles"]["action"]
    negated = action_polarity(quote, action)
    stated = action_polarity(fact["text"], action)
    if negated is not None and (
        (stated is not None and stated != negated)
        or negated != bool(re.match(r"(?i)не\s+", action))
    ):
        fact["roles"]["action"] = ""
        fact.update(
            text=quote,
            kind="uncertain",
            certainty="uncertain",
            knownBy=[],
            knowledge=[],
        )
    if any(
        re.search(
            r"(?i)\b(?:по слухам|ходят слухи|якобы|поговаривают)\b"
            r"|,\s*говорят\s*,(?!\s*чтобы\b)"
            r"|(?:^|[.!?…])\s*(?:а\s+)?говорят(?:\s*,(?!\s*чтобы\b)|\s+что\b)",
            links.segments[sid]["text"],
        )
        for sid in fact["segmentIds"]
    ):
        fact["report"] = "rumor"
    elif any(
        not re.search(r"(?i)\bне\s+$", quote[: match.start()])
        for match in re.finditer(
            r"(?i)\bобвин(?:я(?:ю|ешь|ет|ем|ете|ют|л[аои]?)|и(?:л[аои]?|т|шь|м|те)|ят)\b",
            quote,
        )
    ):
        fact["report"] = "accusation"
    else:
        return
    if fact["kind"] in ("fact", "uncertain", "knowledge"):
        fact.update(
            kind="uncertain",
            certainty="reported",
            text=quote,
            knowledge=[],
            knownBy=[],
        )


def _knowledge_time(fact: Json) -> None:
    times = {f["frameId"]: f["timeMs"] for f in fact["frames"]}
    if "relation" in fact:
        # У признания или отрицания есть автор, но не обязательно знание.
        # check_relation сохраняет время высказывания; опора автора может
        # появиться позже и раскрывает именно его позицию.
        speaker = fact["participants"]["speaker"]
        refs = set(speaker.get("frameIds", []))
        if (
            fact["relation"]["holderId"]
            and refs
            and all(times[i] is not None for i in refs)
        ):
            at = max(times[i] for i in refs)
            if at > fact["endMs"]:
                fact["knowledgeEvidenceMs"] = at
        return
    for entry in fact["knowledge"]:
        # Упоминание того же имени не заменяет основание привязки голоса.
        refs = {
            i
            for p in fact["participants"].values()
            if entry["characterId"] and p["characterId"] == entry["characterId"]
            for i in p.get("frameIds", [])
        }
        if not refs or any(times[i] is None for i in refs):
            continue
        entry["sinceMs"] = max(entry["sinceMs"], *(times[i] for i in refs))


# @requirement REQ-CAST-012
def _roles(event: Json, links: Sources, frames: dict[str, Json]) -> Json:
    roles: Json = {"speaker": [], "actor": [], "subject": [], "addressee": []}
    for sid in event["segmentIds"]:
        roles["speaker"].append(links.speaker(sid))
    for role, rows in event.get("roles", {}).items():
        if role == "speaker":
            # У выбранного анализа голоса приоритет над картой хронологии.
            continue
        for row in rows:
            key, gid, basis = row["sourceId"], row["faceId"], row["basis"]
            if gid and gid not in links.names:
                raise ValueError("Нет персонажа роли события.")
            if basis == "frame":
                if (
                    role != "actor"
                    or key not in event["frameIds"]
                    or gid not in frames[key]["characterIds"]
                ):
                    raise ValueError("Нет рамки исполнителя действия.")
                roles[role].append(
                    {
                        "frameId": key,
                        "characterId": gid,
                        "basis": basis,
                        "confirmed": False,
                    }
                )
            else:
                quote = row["quote"]
                if (
                    key not in event["segmentIds"]
                    or quote not in links.segments[key]["text"]
                ):
                    raise ValueError("Нет фразы участника события.")
                if role == "addressee" and possible_introduction(
                    links.segments[key]["text"], quote
                ):
                    gid, basis = "", "unknown"
                roles[role].append(
                    {
                        "segmentId": key,
                        "characterId": gid,
                        "basis": basis,
                        "quote": quote,
                        "confirmed": False,
                    }
                )
    return roles


# @requirement REQ-FACT-001
def assemble(
    memory_id: str,
    story: Dialogue,
    speech: Transcript,
    facts: list[Json],
    links: Sources,
    faces: Annotations,
) -> Json:
    """Используем тот же Sources, что проверял ответ модели, до отбора блоков."""
    if not memory_id.strip() or speech["transcriptId"] != story["transcriptId"]:
        raise ValueError("Неверная версия истории.")
    frames: dict[str, Json] = {}

    def register(key: str, ms: int | None) -> None:
        if key in frames:
            if ms is not None and frames[key]["timeMs"] not in (None, ms):
                raise ValueError("Разное время одного кадра.")
            if ms is not None:
                frames[key]["timeMs"] = ms
            return
        frames[key] = {
            "frameId": key,
            "timeMs": ms,
            "characterIds": list(
                dict.fromkeys(p["id"] for p in faces.get(int(key[1:]), []))
            ),
        }

    segments: list[Json] = []
    for sid, segment in links.segments.items():
        for key, ms in links.frames[sid].items():
            register(key, ms)
        segments.append({**segment, "speaker": links.speaker(sid)})

    facts = deepcopy(facts)
    embargo: dict[str, int] = {}
    for fact in facts:
        _validate_sources(fact, links)
        _speech_status(fact, links)
        _knowledge_time(fact)
        if fact["revealedMs"] > fact["endMs"]:
            for sid in fact["segmentIds"]:
                embargo[sid] = max(embargo.get(sid, 0), fact["revealedMs"])
    release = {
        sid: max(s["endMs"], embargo.get(sid, 0)) for sid, s in links.segments.items()
    }
    for row in segments:
        row["revealedMs"] = release[row["segmentId"]]

    events: list[Json] = []
    actions: list[Json] = []
    through = 0
    for source in story["events"]:
        eid, ids = source["eventId"], source["segmentIds"]
        refs = links.event_frames[eid]
        for key, ms in refs.items():
            register(key, ms)
        if not ids and not refs:
            raise ValueError("Событие без источников.")
        through = max(through, *refs.values(), *(release[i] for i in ids))
        event: Json = {
            "eventId": eid,
            "segmentIds": ids,
            "frameIds": list(refs),
            "text": source["text"],
            "revealedMs": through,
        }
        roles = event["roles"] = _roles(dict(source) | event, links, frames)
        events.append(event)
        actors = [p for p in roles["actor"] if p["basis"] == "frame"]
        # У смешанного события кадр может быть только фоном обвинения.
        # Без отдельной рамки исполнителя не выделяем из него поступок.
        if refs and (not ids or actors):
            event["actionId"] = f"action:{eid}"
            evidence = list(dict.fromkeys(p["frameId"] for p in actors)) or list(refs)
            actions.append(
                {
                    "id": event["actionId"],
                    "eventId": eid,
                    "frameIds": evidence,
                    "sourceStartMs": min(refs[key] for key in evidence),
                    "sourceEndMs": max(refs[key] for key in evidence),
                    "actors": actors,
                    "revealedMs": through,
                    "eventTime": None,
                    "basis": "mixed" if ids else "visual",
                    "text": "" if ids else source["text"],
                }
            )
    index = deepcopy(
        {
            "dialogueId": story["dialogueId"],
            "transcriptId": speech["transcriptId"],
            "source": _digest(story, speech),
            "characters": [
                {"id": gid, "name": name} for gid, name in links.names.items()
            ],
            "segments": segments,
            "events": events,
            "frames": list(frames.values()),
            "actions": actions,
        }
    )
    return {
        "memoryId": memory_id,
        "story": index,
        "facts": facts,
        "storyDigest": _digest(memory_id, index, facts),
    }


# @requirement REQ-FACT-008
def _index(memory: Json, memory_id: str) -> Json:
    index = memory.get("story")
    if (
        not isinstance(index, dict)
        or memory.get("memoryId", memory.get("insightId")) != memory_id
        or memory.get("storyDigest") != _digest(memory_id, index, memory["facts"])
    ):
        raise ValueError("История не соответствует версии памяти или источникам.")
    return index


def checked(
    memory: Json, memory_id: str, story: Dialogue, speech: Transcript
) -> Json | None:
    if "story" not in memory and "storyDigest" not in memory:
        return None
    index = _index(memory, memory_id)
    if index.get("source") != _digest(story, speech):
        raise ValueError("Изменились источники истории.")
    return index


def visible_fact(fact: Json, through: int, visible: set[str] | None = None) -> Json:
    from backend.generation.draft_evidence import snapshot

    row = snapshot(fact, through)
    if "knowledgeEvidenceMs" in row:
        at = row.pop("knowledgeEvidenceMs")
        for k in row["knowledge"]:
            k["sinceMs"] = at
    if visible is not None:
        row["eventIds"] = [i for i in row["eventIds"] if i in visible]
    # Окно артикуляции может закончиться в паузе после фразы. Не выдаём
    # личность или основанное на ней знание до опорного кадра.
    hidden = {
        f["frameId"]
        for f in fact.get("frames", [])
        if f["timeMs"] is None or f["timeMs"] > through
    }
    for role, person in fact["participants"].items():
        if hidden.isdisjoint(person.get("frameIds", [])):
            continue
        row["participants"][role] = {
            "basis": "unknown",
            "characterId": "",
            "segmentId": person["segmentId"],
        }
        row["roles"][role] = ""
        row["knowledge"] = [
            k for k in row["knowledge"] if k["characterId"] != person["characterId"]
        ]
        row["knownBy"] = [k["person"] for k in row["knowledge"]]
        if role == "speaker":
            for field in ("relation", "relationTarget", "previousStatements"):
                row.pop(field, None)
    return row


def speaker_at(person: Json, frames: dict[str, Json], through: int) -> Json:
    if any(
        frames[i]["timeMs"] is None or frames[i]["timeMs"] > through
        for i in person["frameIds"]
    ):
        return {"characterId": "", "basis": "unknown", "segmentId": person["segmentId"]}
    return person


def event_at(event: Json, frames: dict[str, Json], through: int) -> Json:
    roles = event["roles"]
    return {
        **event,
        "roles": {
            **roles,
            "speaker": [speaker_at(p, frames, through) for p in roles["speaker"]],
        },
    }


# @requirement REQ-FACT-001
def story_slice(memory: Json, through_ms: int) -> Json:
    """Срез уже проверенной памяти, без каталожных имён и будущих ссылок."""
    memory_id = memory.get("memoryId") or memory["insightId"]
    index = _index(memory, memory_id)
    frames = {f["frameId"]: f for f in index["frames"]}
    events = [
        event_at(e, frames, through_ms)
        for e in index["events"]
        if e["revealedMs"] <= through_ms
    ]
    visible = {e["eventId"] for e in events}
    segments = [s for s in index["segments"] if s["revealedMs"] <= through_ms]
    ids = {s["segmentId"] for s in segments}
    facts = [
        visible_fact(f, through_ms, visible)
        for f in memory["facts"]
        if ids.issuperset(f["segmentIds"])
    ]
    actions = [a for a in index["actions"] if a["eventId"] in visible]
    shown = {i for e in events for i in e["frameIds"]}
    shown.update(i for s in segments for i in s["speaker"]["frameIds"])
    return {
        "memoryId": memory_id,
        "throughMs": through_ms,
        "factIds": [f["id"] for f in facts],
        "facts": facts,
        "actionIds": [a["id"] for a in actions],
        "actions": deepcopy(actions),
        "events": deepcopy(events),
        "segments": deepcopy(
            [
                {**s, "speaker": speaker_at(s["speaker"], frames, through_ms)}
                for s in segments
            ]
        ),
        "frames": deepcopy(
            [
                f
                for f in index["frames"]
                if f["frameId"] in shown
                and f["timeMs"] is not None
                and f["timeMs"] <= through_ms
            ]
        ),
    }
