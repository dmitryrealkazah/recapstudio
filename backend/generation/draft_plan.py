"""Текущие границы автора и локальные источники выбранных пунктов."""

from backend.generation.dialogue import Json
from backend.generation.draft_structure import _extract
from backend.generation.story_memory import speaker_at
from backend.generation.story_selection import _visual, names_for


# @requirement REQ-SCN-002
# @requirement REQ-SCN-004
def partition(
    windows: list[list[Json]],
    analysis: Json,
    facts: list[Json],
    saved: list[Json] | None = None,
) -> list[tuple[int, int, list[Json]]]:
    """Не склеиваем части авторского блока по разные стороны раскрытия."""
    positions = {
        eid: (n, i)
        for n, s in enumerate(analysis["scenes"])
        for i, b in enumerate(s["blocks"])
        for eid in b["eventIds"]
    }
    parts: list[tuple[int, int, list[Json]]] = []
    anchors = {f["id"]: [positions[e] for e in f["eventIds"]] for f in facts}
    order = iter(positions.values())
    following = next(order)
    current = (0, 0)
    for window in windows:
        for i, row in enumerate(window):
            if row["eventIds"]:
                pos = positions[row["eventIds"][0]]
                following = next(order, pos)
            else:
                # Это только позиция снимка на шкале. Принадлежность факта
                # вычисляется независимо, даже за несколькими границами.
                refs = [p for f in row["facts"] for p in anchors[f["id"]]]
                pos = min(following, max(current, min(refs, default=current)))
            if not i or pos != current:
                parts.append((*pos, []))
            parts[-1][2].append(row)
            current = pos
    if saved is None:
        return parts
    # Контекст может разделить, но не склеить авторские блоки или окна.
    result = []
    stored = iter(b for s in saved for b in s["blocks"])
    for n, block, rows in parts:
        start = 0
        while start < len(rows):
            entry = next(stored, None)
            size = entry.get("itemCount") if entry else None
            if type(size) is not int or not 1 <= size <= len(rows) - start:
                raise ValueError("Нарушена граница авторского блока.")
            result.append((n, block, rows[start : start + size]))
            start += size
    return result


def author_block(original: Json, i: int, rows: list[Json]) -> Json:
    ids = [e for row in rows for e in row["eventIds"]]
    return {
        "memoryId": rows[0]["memoryId"],
        "authorBlock": i + 1,
        "eventIds": ids,
        "itemCount": len(rows),
        "factIds": [f["id"] for r in rows for f in r["facts"]],
        "throughMs": rows[-1]["timeMs"],
        "text": original["text"] if ids == original["eventIds"] else _extract(rows),
    }


# @requirement REQ-SCN-003
def from_analysis(
    parts: list[tuple[int, int, list[Json]]], analysis: Json, changes: list[Json]
) -> list[Json]:
    scenes: list[Json] = []
    for n, i, rows in parts:
        card = analysis["scenes"][n]
        original = card["blocks"][i]
        if n == len(scenes):
            scenes.append(
                {
                    **card,
                    "blocks": [],
                    "changes": changes[n],
                    "memoryId": rows[0]["memoryId"],
                }
            )
        scene = scenes[n]
        block = author_block(original, i, rows)
        scene["throughMs"] = rows[-1]["timeMs"]
        scene["blocks"].append(block)
    return scenes


def owners(analysis: Json, facts: list[Json]) -> dict[str, set[int]]:
    positions = {
        e: n
        for n, scene in enumerate(analysis["scenes"], 1)
        for block in scene["blocks"]
        for e in block["eventIds"]
    }
    return {f["id"]: {positions[e] for e in f["eventIds"]} for f in facts}


# @requirement REQ-PLT-006
def structure_sources(
    scenes: list[Json], sources: list[list[Json]], anchors: dict[str, set[int]]
) -> list[list[Json]]:
    """Проекция для обзора сцен. Не меняет порядок и видимость в самом плане."""
    numbers = [n for n, s in enumerate(scenes, 1) for _ in s["blocks"]]
    last = {n: i for i, n in enumerate(numbers)}
    result: list[list[Json]] = [[] for _ in sources]
    for i, part in enumerate(sources):
        n = numbers[i]
        for row in part:
            if not row["facts"]:
                result[i].append(row)
                continue
            # timeline прикрепляет к событию не более одного снимка.
            (fact,) = row["facts"]
            destinations = anchors[fact["id"]] or {n}
            if n in destinations:
                result[i].append(row)
            for dest in destinations - {n}:
                # Не переносим событие или его роли в соседнюю сцену.
                speech = dict(zip(row["segmentIds"], row["speech"], strict=True))
                # Снимок из предыдущей сцены идёт до местных, из следующей —
                # после. При равном времени сохраняется порядок исходной шкалы.
                target = last[dest - 1] + 1 if n < dest else last[dest]
                result[target].append(
                    {
                        "timeMs": row["timeMs"],
                        "facts": [fact],
                        "segmentIds": fact["segmentIds"],
                        "speech": [speech[k] for k in fact["segmentIds"]],
                    }
                )
    return result


def event_sources(memory: Json) -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {}
    for fact in memory["facts"]:
        for eid in fact["eventIds"]:
            refs.setdefault(eid, set()).add(fact["id"])
    for action in memory["story"]["actions"]:
        refs.setdefault(action["eventId"], set()).add(action["id"])
    return refs


def edits_at(
    scenes: list[Json],
    scope: Json,
    events: set[str],
    refs: dict[str, set[str]],
    prior: set[str],
) -> list[Json]:
    # Произвольный текст правки не разделить по ID без домысливания.
    # Пропускаем целиком сводку с хотя бы одной неотобранной опорой.
    selected = prior.union(
        scope["selectedFactIds"],
        scope["selectedActionIds"],
        scope["selectedQuestionIds"],
    )
    allowed = {e for e in events if refs.get(e) and refs[e] <= selected}
    changes = []
    for n in scope["sceneIds"]:
        scene = scenes[n - 1]
        if "changes" not in scene:
            continue
        row = scene["changes"]
        if (
            scene["throughMs"] > scope["throughMs"]
            or not set(scene["factIds"]) <= selected
            or not all(e in allowed for b in scene["blocks"] for e in b["eventIds"])
        ):
            row = {k: row[k] for k in ("legacy", "importance") if k in row}
        changes.append(
            {
                **row,
                "scene": n,
                "blocks": [
                    b
                    for b in scene["changes"]["blocks"]
                    if set(b["eventIds"]) <= allowed
                    and any(refs[e] - prior for e in b["eventIds"])
                ],
            }
        )
    return changes


# @requirement REQ-PLT-006
# @requirement REQ-FACT-008
def restrict(
    data: Json, index: Json, changes: list[Json], selection: Json, prior: set[str]
) -> Json:
    """В модель не уходит каталог доступных, но не выбранных ID."""
    facts = [f for f in data["facts"] if f["id"] in data["selectedFactIds"]]
    segments = set(data["selectedQuestionIds"])
    fact_events = set()
    people: set[str] = set()
    for fact in facts:
        segments.update(fact["segmentIds"])
        fact_events.update(fact["eventIds"])
        people.update(p["characterId"] for p in fact["participants"].values())
        people.update(k["characterId"] for k in fact["knowledge"])
        if target := fact.get("relationTarget"):
            people.add(target["characterId"])
    events = []
    for event in data["events"]:
        row = dict(event)
        action = row.pop("action", None)
        note = row.pop("visualNote", "")
        if action and action["id"] in data["selectedActionIds"]:
            row["action"] = action
            if action["basis"] == "mixed":
                row["visualNote"] = _visual(
                    note,
                    {
                        s["segmentId"]: s["text"]
                        for s in data["speech"]
                        if s["segmentId"] in row["segmentIds"]
                    },
                )
        elif not fact_events.intersection(row["eventIds"]):
            continue
        else:
            row["text"] = ""
        row["segmentIds"] = [s for s in row["segmentIds"] if s in segments]
        row["roles"] = {
            role: [
                p
                for p in entries
                if p.get("segmentId") in segments
                or ("action" in row and p.get("frameId") in row["action"]["frameIds"])
            ]
            for role, entries in row["roles"].items()
        }
        people.update(
            p["characterId"] for entries in row["roles"].values() for p in entries
        )
        events.append(row)
    # В строке события ответ может идти перед добавленной из факта репликой.
    # Индекс задаёт порядок, но не расширяет набор фраз текущего пункта.
    available = {s["segmentId"]: s for s in data["speech"]}
    frames = {f["frameId"]: f for f in index["frames"]}
    speech = []
    voices = []
    for source in index["segments"]:
        sid = source["segmentId"]
        if sid not in segments or sid not in available:
            continue
        if source["revealedMs"] > data["throughMs"]:
            continue
        speech.append(available[sid])
        voices.append(speaker_at(source["speaker"], frames, data["throughMs"]))
    people.update(p["characterId"] for p in voices)
    current = set(
        data["selectedFactIds"]
        + data["selectedActionIds"]
        + data["selectedQuestionIds"]
    )
    prior.update(current)
    # Не передаём объяснения и цитаты от модели, видевшей финал.
    dependencies = [
        {k: edge[k] for k in ("fromId", "toId", "kind")}
        for edge in selection["dependencies"]
        if edge["toId"] in current
        and edge["fromId"] in prior
        and edge["availableMs"] <= data["throughMs"]
    ]
    outcomes = [
        {k: row[k] for k in ("startId", "endId", "status")}
        for row in selection["outcomes"]
        if row["endId"] in current
        and row["startId"] in prior
        and row["availableMs"] <= data["throughMs"]
    ]
    return {
        **data,
        "factIds": data["selectedFactIds"],
        "actionIds": data["selectedActionIds"],
        "questionIds": data["selectedQuestionIds"],
        "segmentIds": [s["segmentId"] for s in speech],
        "facts": facts,
        "events": events,
        "speech": speech,
        "voices": voices,
        "dependencies": dependencies,
        "outcomes": outcomes,
        "names": names_for(index, people),
        "changes": changes,
    }
