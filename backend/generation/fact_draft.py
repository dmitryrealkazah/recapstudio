"""Сцены и линии всей серии, текст каждого пункта — только по его срезу."""

from collections.abc import Callable, Iterable
from copy import deepcopy
from threading import Event

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json, _Budget, _check, _Stages
from backend.generation.draft_evidence import snapshot, timeline
from backend.generation.draft_structure import (
    draft_blocks,
    draft_scenes,
    draft_structure,
)
from backend.generation.narrative import _links, draft_passage
from backend.generation.scenes import _input_json
from backend.generation.story_memory import event_at, visible_fact
from backend.inference.local_api import Target
from backend.inference.server import Server

_LABELS = {
    "fact": "факт",
    "belief": "убеждение",
    "suspicion": "подозрение",
    "knowledge": "знание",
    "motive": "мотив",
    "plan": "намерение",
    "uncertain": "не подтверждено",
}


def _batches(windows: list[list[Json]], budget: int) -> list[list[Json]]:
    batches: list[list[Json]] = []
    for window in windows:
        used = 0
        for item in window:
            size = len(_input_json(item).encode())
            if not used or used + size > budget:
                batches.append([])
                used = 0
            batches[-1].append(item)
            used += size
    return batches


def _union(rows: Iterable[Json], field: str) -> list[str]:
    return list(dict.fromkeys(i for row in rows for i in row[field]))


def _references(rows: list[Json]) -> Json:
    if "actionIds" not in rows[0]:
        return {}
    return {key: _union(rows, key) for key in ("actionIds", "segmentIds")}


def _sources(rows: list[Json]) -> Json:
    return {
        "actionIds": [r["action"]["id"] for r in rows if "action" in r],
        "segmentIds": _union(rows, "segmentIds"),
    }


# @requirement REQ-FACT-008
def _relation_slices(windows: list[list[Json]]) -> dict[str, Json]:
    # timeline изолирует момент раскрытия целиком. Даже если бюджет разделит
    # окно на несколько запросов, одновременные реплики не предшествуют друг другу.
    history: dict[tuple[str, str, str], dict[str, list[Json]]] = {}
    result: dict[str, Json] = {}
    for window in windows:
        pending: dict[tuple[str, str, str], dict[str, list[Json]]] = {}
        for item in window:
            for fact in item["facts"]:
                if not (link := fact.get("relation")):
                    continue
                pair = (link["fromId"], link["predicate"], link["toId"])
                prior = history.get(pair, {})
                row = result[fact["id"]] = dict(fact)
                if prior:
                    row["previousStatements"] = [
                        entry for entries in prior.values() for entry in entries
                    ]
                if holder := link["holderId"]:
                    pending.setdefault(pair, {}).setdefault(holder, []).append(
                        {
                            **link,
                            "sinceMs": item["timeMs"],
                            "segmentIds": fact["segmentIds"],
                        }
                    )
        for pair, positions in pending.items():
            for entries in positions.values():
                if len(entries) > 1:
                    for entry in entries:
                        entry["ambiguous"] = True
            history.setdefault(pair, {}).update(positions)
    return result


def _check_scope(row: Json, expected: Json) -> None:
    if (
        any(row.get(k) != v for k, v in expected.items())
        or type(row.get("throughMs")) is not int
    ):
        raise ValueError("Неверная ссылка на срез выбранной памяти.")


def _numbers(ids: list[int], count: int) -> list[int]:
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or not 1 <= i <= count for i in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError("Неверные номера сцен или блоков.")
    return ids


def _point(blocks: list[Json], scene_numbers: list[int], ids: list[int]) -> Json:
    rows = [blocks[i - 1] for i in ids]
    return {
        "memoryId": rows[0]["memoryId"],
        "throughMs": rows[-1]["throughMs"],
        "sceneIds": list(dict.fromkeys(scene_numbers[i - 1] for i in ids)),
        "blockIds": ids,
        "factIds": _union(rows, "factIds"),
        **_references(rows),
    }


def _thread(scenes: list[Json], ids: list[int]) -> Json:
    rows = [scenes[i - 1] for i in _numbers(ids, len(scenes))]
    return {
        "memoryId": rows[0]["memoryId"],
        "throughMs": rows[-1]["throughMs"],
        "factIds": _union(rows, "factIds"),
        **_references(rows),
    }


# @requirement REQ-FACT-008
def validate_draft(
    answer: Json,
    memory_id: str,
    memory: Json,
    story: Dialogue,
    speech: Transcript,
    stop: Event,
) -> None:
    """Повторяем привязку к первоисточникам, не доверяем даже согласованной подмене ID."""
    if (
        answer["memoryId"] != memory_id
        or answer["facts"] != memory["facts"]
        or answer.get("storyDigest") != memory.get("storyDigest")
    ):
        raise ValueError("Вариант относится к другой памяти.")
    windows = timeline(story, speech, memory, memory_id, stop)
    scenes = answer["scenes"]
    blocks: list[Json] = []
    numbers: list[int] = []
    window = cursor = 0
    cuts: set[int] = set()
    for n, scene in enumerate(scenes, 1):
        if not scene["blocks"]:
            raise ValueError("Пустая сцена.")
        for block in scene["blocks"]:
            size = block["itemCount"]
            if (
                type(size) is not int
                or size < 1
                or window >= len(windows)
                or cursor + size > len(windows[window])
            ):
                raise ValueError("Неверная граница блока.")
            rows = windows[window][cursor : cursor + size]
            _check_scope(
                block,
                {
                    "memoryId": memory_id,
                    "throughMs": rows[-1]["timeMs"],
                    "eventIds": _union(rows, "eventIds"),
                    "factIds": [f["id"] for r in rows for f in r["facts"]],
                    **(_sources(rows) if "story" in memory else {}),
                },
            )
            blocks.append(block)
            numbers.append(n)
            cursor += size
            if cursor == len(windows[window]):
                cuts.add(len(blocks))
                window += 1
                cursor = 0
        _check_scope(
            scene,
            {
                "memoryId": memory_id,
                "throughMs": blocks[-1]["throughMs"],
                "factIds": _union(scene["blocks"], "factIds"),
                **_references(scene["blocks"]),
            },
        )
    if window != len(windows) or not answer["threads"]:
        raise ValueError("Неполный вариант.")
    _links(answer["links"], len(scenes))
    for thread in answer["threads"]:
        _check_scope(thread, _thread(scenes, thread["sceneIds"]))
    start = 1
    for plan, paragraph in zip(answer["plan"], answer["recap"], strict=True):
        ids = _numbers(plan["blockIds"], len(blocks))
        if ids != list(range(start, ids[-1] + 1)) or cuts.intersection(ids[:-1]):
            raise ValueError("Нарушена последовательность раскрытия.")
        scope = _point(blocks, numbers, ids)
        for row in (plan, paragraph):
            _numbers(row["sceneIds"], len(scenes))
            _numbers(row["blockIds"], len(blocks))
            _check_scope(row, scope)
        start = ids[-1] + 1
    if start != len(blocks) + 1:
        raise ValueError("Неполный план.")


def _structure_for_point(answer: Json, scope: Json, last: bool) -> Json:
    # Модель всего фильма могла упомянуть финал даже в названии ранней
    # линии. До конца серии передаём только проверенные отношения номеров.
    scenes = answer["scenes"]
    current = set(scope["sceneIds"])
    upto = max(current)
    threads = []
    for thread in answer["threads"]:
        if not current.isdisjoint(thread["sceneIds"]):
            threads.append({"sceneIds": [i for i in thread["sceneIds"] if i <= upto]})
    links = []
    for link in answer["links"]:
        target = link["toScene"]
        if target in current and scenes[target - 1]["throughMs"] <= scope["throughMs"]:
            links.append(
                link if last else {"fromScene": link["fromScene"], "toScene": target}
            )
    return {"threads": threads, "links": links}


# @requirement REQ-FACT-008
# @requirement REQ-GEN-015
def generate_draft(
    story: Dialogue,
    speech: Transcript,
    memory: Json,
    models: dict[str, Target],
    stop: Event,
    progress: Callable[[int, int], None],
    memory_id: str,
) -> Json:
    _check(stop)
    windows = timeline(story, speech, memory, memory_id, stop)
    limits = {
        name: _Budget(models.get(name))
        for name in ("blocks", "scenes", "threads", "plan", "recap")
    }
    batches = _batches(windows, min(b.available for b in limits.values()) // 2)
    answer: Json = {
        "memoryId": memory_id,
        "facts": deepcopy(memory["facts"]),
        "plan": [],
        "recap": [],
    }
    facts = {f["id"]: f for f in memory["facts"]}
    relations = _relation_slices(windows)
    if "story" in memory:
        answer["storyDigest"] = memory["storyDigest"]
        indexed = {e["eventId"]: e for e in memory["story"]["events"]}
        frames = {f["frameId"]: f for f in memory["story"]["frames"]}
        # У одного ID теперь возможны два среза: до и после опорного кадра.
        # Не подставляем поздний снимок вместо исходного факта.
        for key, row in relations.items():
            if "previousStatements" in row:
                facts[key] = {
                    **facts[key],
                    "previousStatements": row["previousStatements"],
                }
    else:
        facts.update(relations)

    def at_time(rows: list[Json], through: int) -> list[Json]:
        if "story" not in memory:
            return rows
        result = []
        for item in rows:
            updated = dict(item)
            if item["eventIds"]:
                event = indexed[item["eventIds"][0]]
                updated["roles"] = event_at(event, frames, through)["roles"]
                updated["throughMs"] = through
            result.append(updated)
        return result

    segments = {s["segmentId"]: s for s in speech["segments"]}
    events = {e["eventId"]: e for e in story["events"]}
    size = len(batches)
    total = 3 * size + 3
    progress(0, total)
    blocks: list[Json] = []
    sources: list[list[Json]] = []
    cuts: set[int] = set()
    with _Stages(stop, Server) as stages:
        server = stages.use(limits["blocks"])
        for n, batch in enumerate(batches, 1):
            groups = draft_blocks(server, stop, limits["blocks"], batch)
            cursor = 0
            for block in groups:
                rows = batch[cursor : cursor + block["itemCount"]]
                if "story" in memory:
                    block.update(_sources(rows))
                cursor += len(rows)
                blocks.append(block)
                details = at_time(rows, block["throughMs"])
                if "story" in memory:
                    for item in details:
                        item["facts"] = [
                            visible_fact(
                                facts[f["id"]], block["throughMs"], set(f["eventIds"])
                            )
                            for f in item["facts"]
                        ]
                sources.append(details)
            cuts.add(len(blocks))
            progress(n, total)
        # Один разговор может пересекать несколько границ знания.
        scenes = draft_scenes(
            stages.use(limits["scenes"]),
            stop,
            limits["scenes"],
            blocks,
            sources,
        )
        answer["scenes"] = scenes
        if "story" in memory:
            for scene in scenes:
                scene.update(_references(scene["blocks"]))
        numbers = [i for i, s in enumerate(scenes, 1) for _ in s["blocks"]]
        progress(size + 1, total)
        structure = draft_structure(
            stages.use(limits["threads"]), stop, limits["threads"], answer, sources
        )
        answer.update(structure)
        for thread in answer["threads"]:
            thread.update(_thread(scenes, thread["sceneIds"]))
        progress(size + 2, total)
        server = stages.use(limits["plan"])
        ends = draft_structure(
            server, stop, limits["plan"], answer, sources, boundaries=True
        )["ends"]
        for i, n in enumerate(numbers, 1):
            if n in ends and (i == len(numbers) or numbers[i] != n):
                cuts.add(i)
        progress(size + 3, total)
        for stage, name in enumerate(("plan", "recap"), 1):
            server = stages.use(limits[name])
            visible: set[str] = set()
            start = 1
            for i, end in enumerate(sorted(cuts)):
                _check(stop)
                scope = _point(blocks, numbers, list(range(start, end + 1)))
                rows = [r for source in sources[start - 1 : end] for r in source]
                rows = at_time(rows, scope["throughMs"])
                visible.update(_union(rows, "eventIds"))
                start = end + 1
                # Ни заголовки целых сцен, ни тексты блоков из более широкого
                # запроса не могут пронести будущее в текущий фрагмент.
                data = {
                    **scope,
                    "facts": [
                        visible_fact(facts[k], scope["throughMs"], visible)
                        if "story" in memory
                        else snapshot(facts[k], scope["throughMs"])
                        for k in scope["factIds"]
                    ],
                    "speech": [segments[k] for k in _union(rows, "segmentIds")],
                    "events": [
                        {
                            "eventIds": r["eventIds"],
                            "timeMs": r["timeMs"],
                            "segmentIds": events[r["eventIds"][0]]["segmentIds"],
                            "text": r["text"],
                            **{k: r[k] for k in ("action", "roles") if k in r},
                            **(
                                {"visualNote": r["visualNote"]}
                                if "visualNote" in r
                                else {}
                            ),
                        }
                        for r in rows
                        if r["eventIds"]
                    ],
                    "previous": answer[name][-1]["text"] if i else None,
                }
                if name == "plan":
                    data.update(_structure_for_point(answer, scope, end == len(blocks)))
                else:
                    _check_scope(answer["plan"][i], scope)
                    data["plan"] = answer["plan"][i]["text"]
                text = draft_passage(server, stop, name, limits[name], data)
                answer[name].append({**scope, "text": text})
                progress(stage * size + 3 + (i + 1) * size // len(cuts), total)
                _check(stop)
    validate_draft(answer, memory_id, memory, story, speech, stop)
    _check(stop)
    return answer
