"""Срезы выбранной памяти: время показа, а не время описанного действия."""

from copy import deepcopy
from threading import Event

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json, _check
from backend.generation.relations import check_relation
from backend.generation.story_memory import checked, event_at, visible_fact


def _ids(values: list[str]) -> set[str]:
    if len(set(values)) != len(values) or not all(
        isinstance(v, str) and v.strip() for v in values
    ):
        raise ValueError("Повтор или пустой ID источника.")
    return set(values)


def _time(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Неверное время свидетельства.")
    return value


# @requirement REQ-FACT-001
def snapshot(fact: Json, through: int, *, local_review: bool = False) -> Json:
    if through < max(fact["endMs"], fact.get("revealedMs", 0)):
        raise ValueError("Свидетельство ещё не раскрыто.")
    row = deepcopy(fact)
    if not local_review:
        row.pop("holderName", None)
    if "knowledge" in row:
        row["knowledge"] = [k for k in row["knowledge"] if k["sinceMs"] <= through]
        row["knownBy"] = [k["person"] for k in row["knowledge"]]
    if "frames" in row:
        # В запросе нужны основания ролей, не каталог всех кадров события.
        frames = {
            f["frameId"]
            for f in row.pop("frames")
            if f["timeMs"] is None or f["timeMs"] <= through
        }
        for person in row.get("participants", {}).values():
            if "frameIds" in person:
                person["frameIds"] = [i for i in person["frameIds"] if i in frames]
    return row


def _check_roles(fact: Json, ids: set[str]) -> None:
    frames = {f["frameId"]: f for f in fact.get("frames", [])}
    if len(frames) != len(fact.get("frames", [])):
        raise ValueError("Повтор кадра факта.")
    for p in fact.get("participants", {}).values():
        if any(
            p[k] not in ids for k in ("segmentId", "replyId", "identityId") if k in p
        ):
            raise ValueError("Нет фразы для роли.")
        anchor = p.get("replyId") or p.get("identityId") or p["segmentId"]
        if any(
            i not in frames or anchor not in frames[i]["segmentIds"]
            for i in p.get("frameIds", [])
        ):
            raise ValueError("Нет кадра для роли.")
    for k in fact.get("knowledge", []):
        if (
            k["person"] not in fact["knownBy"]
            or k["kind"] != fact["kind"]
            or _time(k["sinceMs"]) < fact["endMs"]
        ):
            raise ValueError("Знание не соответствует факту.")


# @requirement REQ-FACT-008
# @requirement REQ-GEN-011
def timeline(
    story: Dialogue,
    speech: Transcript,
    memory: Json,
    memory_id: str,
    stop: Event,
    selection: Json | None = None,
) -> list[list[Json]]:
    if (
        not memory_id.strip()
        or memory.get("memoryId", memory_id) != memory_id
        or story["transcriptId"] != speech["transcriptId"]
    ):
        raise ValueError("Неверная версия источников.")
    segments = {s["segmentId"]: s for s in speech["segments"]}
    events = {e["eventId"]: e for e in story["events"]}
    index = checked(memory, memory_id, story, speech)
    _ids([s["segmentId"] for s in speech["segments"]])
    _ids([e["eventId"] for e in story["events"]])
    _ids([f["id"] for f in memory["facts"]])
    embargo: dict[str, int] = {}
    for fact in memory["facts"]:
        _check(stop)
        ids = _ids(fact["segmentIds"])
        if (
            fact.get("memoryId", memory_id) != memory_id
            or not ids
            or not ids <= segments.keys()
            or not _ids(fact["eventIds"]) <= events.keys()
            or any(ids.isdisjoint(events[i]["segmentIds"]) for i in fact["eventIds"])
            or fact["startMs"] != min(segments[i]["startMs"] for i in ids)
            or fact["endMs"] != max(segments[i]["endMs"] for i in ids)
        ):
            raise ValueError("Нет источника факта в выбранной версии.")
        _check_roles(fact, ids)
        if "relation" in fact:
            check_relation(fact, segments[fact["segmentIds"][0]]["text"])
        when = fact.get("eventTime")
        if when and (
            when["segmentId"] not in ids
            or when["text"] not in segments[when["segmentId"]]["text"]
        ):
            raise ValueError("Нет цитаты времени события.")
        for frame in fact.get("frames", []):
            if (
                not (frame["segmentIds"] or frame["eventIds"])
                or not _ids(frame["segmentIds"]) <= ids
                or not _ids(frame["eventIds"]) <= set(fact["eventIds"])
                or any(
                    {"frameId": frame["frameId"], "timeMs": frame["timeMs"]}
                    not in events[i].get("frames", [])
                    for i in frame["eventIds"]
                )
            ):
                raise ValueError("Нет источника кадра факта.")
        at = _time(fact.get("revealedMs", fact["endMs"]))
        if at < _time(fact["endMs"]):
            raise ValueError("Раскрытие раньше первоисточника.")
        if at > fact["endMs"]:
            for i in ids:
                embargo[i] = max(embargo.get(i, 0), at)

    # Сначала собираем все запреты. Иначе другая запись памяти может раскрыть
    # ту же реплику через текст, роли или повторный запрос исходных фраз.
    reveals: dict[int, list[Json]] = {}
    view = visible_fact if index else snapshot
    before: set[int] = set()
    after: set[int] = set()
    for fact in memory["facts"]:
        at = max(fact["endMs"], *(embargo.get(i, 0) for i in fact["segmentIds"]))
        if "relation" in fact:
            before.add(at)
            after.add(at)
        if (
            at > fact["endMs"]
            or fact["kind"] == "knowledge"
            or fact.get("certainty") in ("admission", "confirmed")
        ):
            before.add(at)
        if fact["kind"] == "suspicion":
            after.add(at)
        reveals.setdefault(at, []).append(view(fact, at))
        disclosures = {k["sinceMs"] for k in fact.get("knowledge", [])}
        if selection and fact["id"] in selection["later"]:
            disclosures.add(selection["later"][fact["id"]])
        if index and "knowledgeEvidenceMs" in fact:
            # В том числе признание или отрицание без записи knowledge.
            disclosures.add(fact["knowledgeEvidenceMs"])
        for t in sorted(t for t in disclosures if t > at):
            before.add(t)
            after.add(t)
            reveals.setdefault(t, []).append(view(fact, t))

    shown: dict[int, list[Json]] = {}
    if index:
        frames = {f["frameId"]: f for f in index["frames"]}
        indexed = {e["eventId"]: e for e in index["events"]}
        actions = {a["id"]: a for a in index["actions"]}
    prefix = 0
    for event in events.values():
        _check(stop)
        keys = event["segmentIds"]
        if not _ids(keys) <= segments.keys():
            raise ValueError("Нет фразы события.")
        times = [max(segments[i]["endMs"], embargo.get(i, 0)) for i in keys]
        times.extend(f["timeMs"] for f in event.get("frames", []))
        if not times:
            raise ValueError("Нет времени события.")
        # Конец следующего события может лежать внутри предшествующего.
        # Сдвигается доступность префикса, но не порядок и не время источника.
        prefix = max(prefix, *times)
        # У смешанного события описание остаётся подсказкой к видеоряду,
        # но не конкурирует с первоисточником речи в поле text.
        shown.setdefault(prefix, []).append(
            {
                "eventIds": [event["eventId"]],
                "timeMs": prefix,
                "text": "" if keys else event["text"],
                **(
                    {"visualNote": event["text"]}
                    if keys and event.get("frames")
                    else {}
                ),
                "segmentIds": keys,
                "speech": [segments[i]["text"] for i in keys],
                "facts": [],
                "memoryId": memory_id,
            }
        )
        # @requirement REQ-PLT-006
        if index:
            entry = event_at(indexed[event["eventId"]], frames, prefix)
            shown[prefix][-1]["roles"] = entry["roles"]
            if "actionId" in entry:
                shown[prefix][-1]["action"] = actions[entry["actionId"]]

    if selection:
        for sid, at in selection["questions"].items():
            before.add(at)
            after.add(at)
            # Вопрос может вообще не иметь события, либо прозвучать до его конца.
            shown.setdefault(at, []).append(
                {
                    "eventIds": [],
                    "timeMs": at,
                    "text": "",
                    "facts": [],
                    "memoryId": memory_id,
                    "segmentIds": [sid],
                    "questionIds": [sid],
                    "speech": [segments[sid]["text"]],
                }
            )
    windows: list[list[Json]] = []
    current: list[Json] = []
    visible: set[str] = set()
    for t in sorted(shown.keys() | reveals.keys()):
        items = shown.get(t, [])
        visible.update(key for item in items for key in item["eventIds"])
        if t in before and current:
            windows.append(current)
            current = []
        for fact in reveals.get(t, []):
            if index or "relation" in fact:
                fact["eventIds"] = [key for key in fact["eventIds"] if key in visible]
            item = next(
                (
                    r
                    for r in items
                    if not r["facts"]
                    and r["eventIds"]
                    and r["eventIds"][0] in fact["eventIds"]
                ),
                None,
            )
            if item is None:
                item = {
                    "eventIds": [],
                    "timeMs": t,
                    "text": "",
                    "speech": [],
                    "facts": [],
                    "memoryId": memory_id,
                }
                items.append(item)
            item["facts"].append(fact)
            source_ids = (
                events[item["eventIds"][0]]["segmentIds"] if item["eventIds"] else []
            )
            item["speech"].extend(
                segments[i]["text"] for i in fact["segmentIds"] if i not in source_ids
            )
            item["segmentIds"] = list(dict.fromkeys([*source_ids, *fact["segmentIds"]]))
        current.extend(items)
        if t in after:
            windows.append(current)
            current = []
    if current:
        windows.append(current)
    if not windows:
        raise ValueError("Нет материала для варианта.")
    return windows
