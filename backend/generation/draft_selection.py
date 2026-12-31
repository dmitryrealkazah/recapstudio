"""Отбор варианта. Решения по всей серии не являются текстом для ранних пунктов."""

from collections import deque
from collections.abc import Iterator
from itertools import groupby
from typing import Any

from backend.contracts.generation import Dialogue
from backend.generation.dialogue import Json
from backend.generation.scenes import validate_scenes
from backend.generation.story_selection import _closure, _items


# @requirement REQ-GEN-008
def options(value: Any) -> Json:
    if not isinstance(value, dict) or value.keys() - {
        "theme",
        "minutes",
        "wordsPerMinute",
        "includeIds",
        "excludeIds",
    }:
        raise ValueError("Неверные настройки отбора.")
    if "theme" in value:
        theme = value["theme"]
        if not isinstance(theme, str) or not theme.strip() or "\0" in theme:
            raise ValueError("Укажите тему пересказа.")
        value = {**value, "theme": theme.strip()}
    if "minutes" in value or "wordsPerMinute" in value:
        minutes, speed = value.get("minutes"), value.get("wordsPerMinute")
        if (
            type(minutes) is not int
            or not 1 <= minutes <= 10
            or type(speed) is not int
            or speed <= 0
        ):
            raise ValueError(
                "Укажите 1–10 минут и положительный целый темп в словах в минуту."
            )
    for key in ("includeIds", "excludeIds"):
        ids = value.get(key, [])
        if (
            not isinstance(ids, list)
            or any(not isinstance(i, str) or not i.strip() or "\0" in i for i in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError("Пустые или повторяющиеся ID отбора.")
    if set(value.get("includeIds", [])) & set(value.get("excludeIds", [])):
        raise ValueError("Нельзя одновременно включить и исключить один ID.")
    return dict(value)


# @requirement REQ-SCN-004
# @requirement REQ-PLT-006
def author_scenes(story: Dialogue, analysis: Json | None) -> list[Json]:
    if analysis is None:
        return []
    if not analysis["analysisId"] or analysis["dialogueId"] != story["dialogueId"]:
        raise ValueError("Разбор другой хронологии.")
    fields = analysis.get("editFields", {"legacy": []} if analysis["edited"] else {})
    result = []
    for scene in validate_scenes(analysis["scenes"], story):
        first = scene["blocks"][0]["eventIds"][0]
        changes: Json = {"importance": scene["importance"]}
        if "legacy" in fields:
            changes["legacy"] = True
        for key in ("title", "summary"):
            if first in fields.get(key, []):
                changes[key] = dict(scene)[key]
            if parts := fields.get(f"{key}:{first}"):
                changes[key + "Parts"] = parts
        changes["blocks"] = [
            b
            for b in scene["blocks"]
            if b["eventIds"][0] in fields.get("blockText", [])
        ]
        result.append(changes)
    return result


def priorities(
    memory: Json, analysis: Json | None, changes: list[Json]
) -> dict[str, Json]:
    if not analysis:
        return {}
    by_event = {
        eid: i
        for i, scene in enumerate(analysis["scenes"])
        for block in scene["blocks"]
        for eid in block["eventIds"]
    }
    refs = {f["id"]: f["eventIds"] for f in memory["facts"]}
    refs.update({a["id"]: [a["eventId"]] for a in memory["story"]["actions"]})
    return {
        key: {
            "scenes": [
                {**changes[n], "scene": n + 1}
                for n in sorted({by_event[e] for e in ids})
            ]
        }
        for key, ids in refs.items()
        if ids
    }


def _words(item: Json) -> int:
    if item["kind"] == "mixed":
        text = next(iter(item["visualNote"].values()))
    else:
        text = item.get("text") or " ".join(item["sources"].values())
    return max(1, len(text.split()))


def _spread(keys: list[str]) -> Iterator[str]:
    """Среди равных сначала оба края, затем середины ещё не покрытых отрезков."""
    yield keys[0]
    if len(keys) > 1:
        yield keys[-1]
    ranges = deque([(1, len(keys) - 1)])
    while ranges:
        start, end = ranges.popleft()
        if start < end:
            mid = (start + end) // 2
            yield keys[mid]
            ranges.extend(((start, mid), (mid + 1, end)))


# @requirement REQ-FACT-008
# @requirement REQ-PLT-002
def choose(memory: Json, prepared: Json, goal: Json, edits: dict[str, Json]) -> Json:
    items = _items(memory, memory["story"])
    by_id = {r["id"]: r for r in items}
    include, exclude = set(prepared["includeIds"]), set(prepared["excludeIds"])
    selectable = {r["id"] for r in items if r["kind"] != "phrase"}
    if not (include | exclude) <= selectable:
        raise ValueError("Чужие ID отбора.")
    unsupported = {
        r["id"]
        for r in items
        if r["kind"] == "mixed" and not any(r["visualNote"].values())
    }
    parents: dict[str, set[str]] = {}
    for edge in prepared["dependencies"]:
        if edge["kind"] == "requires":
            parents.setdefault(edge["toId"], set()).add(edge["fromId"])
    outcomes = set()
    for row in prepared["outcomes"]:
        if end := row["endId"]:
            outcomes.add(end)
            parents.setdefault(end, set()).update(
                [row["startId"], *row.get("questionStartIds", [])]
            )
    required = _closure(set(prepared["requiredIds"]), parents)
    if forbidden := required & (exclude | unsupported):
        raise ValueError(
            f"Отбор невозможен: запрещён или не подтверждён обязательный источник {sorted(forbidden)}."
        )
    important = set(prepared["importantIds"])
    limit = goal["minutes"] * goal["wordsPerMinute"] if "minutes" in goal else None
    costs = {key: _words(r) for key, r in by_id.items()}
    used = sum(costs[key] for key in required)
    if limit is not None and used > limit:
        raise ValueError(
            f"Нельзя вместить обязательное без потери смысла: по текстам источников {used} слов при бюджете {limit}. ID: {sorted(required)}."
        )
    chosen = required.copy()
    reasons = {
        k: "Включено автором"
        if k in include
        else "Обязательно для цели или понимания исхода"
        for k in required
    }
    rank = {"high": 0, "medium": 1, "low": 2}

    def priority(key: str) -> tuple[bool, int, bool]:
        level = min(
            (rank[s["importance"]] for s in edits.get(key, {}).get("scenes", [])),
            default=1,
        )
        return key not in outcomes, level, key not in important

    reasons.update(
        dict.fromkeys(unsupported, "Нет самостоятельного описания видимого действия")
    )
    reasons.update(dict.fromkeys(exclude, "Исключено автором"))
    candidates = (selectable | outcomes) - exclude - unsupported - required
    ranked = sorted((k for k in by_id if k in candidates), key=priority)
    for key in (
        k
        for _, group_keys in groupby(ranked, priority)
        for k in _spread(list(group_keys))
    ):
        if key in chosen:
            continue
        group = _closure({key}, parents) - chosen
        extra = sum(costs[k] for k in group)
        if blocked := group & (exclude | unsupported):
            reasons[key] = f"Нет разрешённой предпосылки: {sorted(blocked)}"
        elif limit is not None and used + extra > limit:
            reasons[key] = "Не помещается вместе с предпосылками в бюджет слов"
        elif (
            "theme" in goal
            and key not in outcomes | important
            and priority(key)[1] != 0
        ):
            reasons[key] = "Не отмечено для темы или исхода"
        else:
            used += extra
            chosen.update(group)
            for k in group:
                reasons[k] = (
                    "Предпосылка"
                    if k != key
                    else (
                        "Исход или открытый вопрос"
                        if k in outcomes
                        else "Значимо для серии"
                        if k in important
                        else "Дополняет пересказ"
                    )
                )
    if not chosen:
        raise ValueError("Пустой отбор: нет подходящих источников для пересказа.")
    # Требуем позднюю опору только там, где решение могло на неё опираться.
    supported = _closure(
        required | {r["id"] for r in prepared["choices"]} | outcomes | set(parents),
        parents,
    )
    if "theme" in goal or "minutes" in goal:
        supported.update(important)
    later = {
        k: by_id[k]["later"][-1]["at"]
        for k in sorted(chosen & supported)
        # У mixed позднее меняется голос, а не уже видимое действие.
        # Связи с поздними основаниями по-прежнему ограничены availableMs.
        if by_id[k]["kind"] != "mixed" and by_id[k].get("later")
    }
    if edits or goal:
        # Повторные снимки знания остаются в источниках. Для целевого
        # пересказа один ID занимает одно место, на последнем раскрытии.
        for fact in memory["facts"]:
            key = fact["id"]
            if key not in chosen:
                continue
            release = max(
                by_id[key]["at"],
                fact.get("knowledgeEvidenceMs", 0),
                *(k["sinceMs"] for k in fact["knowledge"]),
            )
            if release > by_id[key]["at"]:
                later[key] = max(release, later.get(key, 0))
    return {
        **prepared,
        "options": goal,
        "wordBudget": limit,
        "sourceWords": used,
        "selectedIds": [k for k in by_id if k in chosen],
        "mandatoryIds": sorted(required),
        "later": later,
        "questions": {
            k: later.get(k, by_id[k]["at"]) for k in by_id if k in chosen - selectable
        },
        "decisions": [
            {"id": k, "selected": k in chosen, "reason": reasons[k]}
            for k in by_id
            if k in reasons
        ],
    }


def selected(scope: Json, selection: Json) -> Json:
    ids = {
        k
        for k in selection["selectedIds"]
        if selection["later"].get(k, 0) <= scope["throughMs"]
    }
    return {
        "selectedFactIds": [k for k in scope["factIds"] if k in ids],
        "selectedActionIds": [k for k in scope["actionIds"] if k in ids],
        "selectedQuestionIds": scope["questionIds"],
    }
