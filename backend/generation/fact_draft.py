"""Сцены и линии всей серии, текст каждого пункта — только по его срезу."""

import json
from collections.abc import Callable, Iterable
from copy import deepcopy
from threading import Event

from backend.contracts.generation import Dialogue, Transcript
from backend.generation import draft_claims, draft_plan, draft_selection
from backend.generation.dialogue import Json, _Budget, _check, _Stages
from backend.generation.draft_evidence import snapshot, timeline
from backend.generation.draft_structure import (
    draft_blocks,
    draft_scenes,
    draft_structure,
)
from backend.generation.narrative import (
    PassageOverload,
    _links,
    draft_passage,
    fits_passages,
)
from backend.generation.scenes import _input_json
from backend.generation.story_memory import event_at, visible_fact
from backend.generation.story_selection import prepare_selection, replay_selection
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
    return {
        key: _union(rows, key)
        for key in (
            "actionIds",
            "segmentIds",
            "questionIds",
            "selectedFactIds",
            "selectedActionIds",
            "selectedQuestionIds",
        )
        if key in rows[0]
    }


def _sources(rows: list[Json], selection: Json | None = None) -> Json:
    refs: Json = {
        "actionIds": [r["action"]["id"] for r in rows if "action" in r],
        "segmentIds": _union(rows, "segmentIds"),
    }
    if selection:
        refs["questionIds"] = [s for r in rows for s in r.get("questionIds", [])]
        refs.update(
            draft_selection.selected(
                {
                    **refs,
                    "throughMs": rows[-1]["timeMs"],
                    "factIds": [f["id"] for r in rows for f in r["facts"]],
                },
                selection,
            )
        )
    return refs


def _chosen(block: Json) -> bool:
    return "selectedFactIds" not in block or any(
        block[k]
        for k in ("selectedFactIds", "selectedActionIds", "selectedQuestionIds")
    )


# @requirement REQ-FACT-008
def _relation_slices(
    windows: list[list[Json]], selection: Json | None = None
) -> dict[str, Json]:
    # timeline изолирует момент раскрытия целиком. Даже если бюджет разделит
    # окно на несколько запросов, одновременные реплики не предшествуют друг другу.
    history: dict[tuple[str, str, str], dict[str, list[Json]]] = {}
    result: dict[str, Json] = {}
    for window in windows:
        pending: dict[tuple[str, str, str], dict[str, list[Json]]] = {}
        for item in window:
            for fact in item["facts"]:
                if selection and (
                    fact["id"] not in selection["selectedIds"]
                    or item["timeMs"] < selection["later"].get(fact["id"], 0)
                ):
                    continue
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


def _scene_scopes(
    scenes: list[Json], projected: list[list[Json]], selection: Json
) -> list[Json]:
    scopes = []
    start = 0
    for scene in scenes:
        end = start + len(scene["blocks"])
        rows = sorted(
            (r for part in projected[start:end] for r in part),
            key=lambda r: r["timeMs"],
        )
        refs = _sources(rows, selection)
        released = {
            f["id"]
            for r in rows
            for f in r["facts"]
            if selection["later"].get(f["id"], 0) <= r["timeMs"]
        }
        scopes.append(
            {
                **refs,
                "factIds": list(
                    dict.fromkeys(f["id"] for r in rows for f in r["facts"])
                ),
                "selectedFactIds": list(
                    dict.fromkeys(k for k in refs["selectedFactIds"] if k in released)
                ),
                "throughMs": max(scene["blocks"][-1]["throughMs"], rows[-1]["timeMs"]),
            }
        )
        start = end
    return scopes


def _point(
    blocks: list[Json],
    scene_numbers: list[int],
    ids: list[int],
    anchors: dict[str, set[int]] | None = None,
) -> Json:
    rows = [blocks[i - 1] for i in ids]
    scenes = {scene_numbers[i - 1] for i in ids}
    if anchors is not None:
        # Позднее раскрытие может оказаться уже за границей исходной сцены.
        # Не перемещаем блок назад во времени и не приписываем ему чужую правку.
        scenes = set()
        for i, block in zip(ids, rows, strict=True):
            position = scene_numbers[i - 1]
            if block["selectedActionIds"] or block["selectedQuestionIds"]:
                scenes.add(position)
            for key in block["selectedFactIds"]:
                scenes.update(anchors[key] or {position})
    return {
        "memoryId": rows[0]["memoryId"],
        "throughMs": rows[-1]["throughMs"],
        "sceneIds": sorted(scenes),
        "blockIds": ids,
        "factIds": _union(rows, "factIds"),
        **_references(rows),
    }


def _thread(scenes: list[Json], ids: list[int]) -> Json:
    rows = [scenes[i - 1] for i in _numbers(ids, len(scenes))]
    return {
        "memoryId": rows[0]["memoryId"],
        "throughMs": max(r["throughMs"] for r in rows),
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
    analysis: Json | None = None,
    goal: Json | None = None,
) -> None:
    """Повторяем привязку к первоисточникам, не доверяем даже согласованной подмене ID."""
    if (
        answer["memoryId"] != memory_id
        or answer["facts"] != memory["facts"]
        or answer.get("storyDigest") != memory.get("storyDigest")
    ):
        raise ValueError("Вариант относится к другой памяти.")
    selection = answer.get("selection")
    linked = "claimsVersion" in answer
    if (
        (
            linked
            and (
                not selection
                or type(answer["claimsVersion"]) is not int
                or answer["claimsVersion"] != 1
            )
        )
        or any(("claims" in p) != linked for p in answer["recap"])
        or any("claims" in p for p in answer["plan"])
    ):
        raise ValueError("Неверная версия утверждений.")
    changes = draft_selection.author_scenes(story, analysis)
    if "selection" in answer:
        if not isinstance(selection, dict) or "story" not in memory:
            raise ValueError("Нет истории для отбора.")
        settings = draft_selection.options(
            selection["options"] if goal is None else goal
        )
        expected = draft_selection.choose(
            memory,
            replay_selection(memory, memory_id, selection, settings),
            settings,
            draft_selection.priorities(memory, analysis, changes),
        )
        if json.dumps(selection, sort_keys=True) != json.dumps(
            expected, sort_keys=True
        ) or answer.get("analysisId") != (analysis and analysis["analysisId"]):
            raise ValueError("Отбор не соответствует исходным данным.")
    elif goal is not None or any(
        {"selectedFactIds", "selectedActionIds", "selectedQuestionIds", "questionIds"}
        & row.keys()
        for k in ("scenes", "threads", "plan", "recap")
        for r in answer[k]
        for row in (r, *r.get("blocks", []))
    ):
        raise ValueError("Нет оснований отбора.")
    windows = timeline(story, speech, memory, memory_id, stop, selection)
    scenes = answer["scenes"]
    anchors = None
    scopes = []
    if selection and analysis:
        anchors = draft_plan.owners(analysis, memory["facts"])
        parts = draft_plan.partition(windows, analysis, memory["facts"], scenes)
        expected_scenes = draft_plan.from_analysis(parts, analysis, changes)
        projected = draft_plan.structure_sources(
            expected_scenes, [p[2] for p in parts], anchors
        )
        scopes = _scene_scopes(expected_scenes, projected, selection)
        for scene, card in zip(scenes, expected_scenes, strict=True):
            if any(
                scene[k] != v
                for k, v in card.items()
                if k not in ("blocks", "throughMs")
            ):
                raise ValueError("Изменились правки сцен.")
            for block, original in zip(scene["blocks"], card["blocks"], strict=True):
                _check_scope(block, original)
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
                    **(_sources(rows, selection) if "story" in memory else {}),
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
            {"memoryId": memory_id, **scopes[n - 1]}
            if scopes
            else {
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
    pending = [i for i, b in enumerate(blocks, 1) if _chosen(b)]
    catalogue = draft_claims.Sources(memory) if linked else None
    shown: set[str] = set()
    cursor = 0
    previous = None
    start = 0
    for plan, paragraph in zip(answer["plan"], answer["recap"], strict=True):
        ids = _numbers(plan["blockIds"], len(blocks))
        if ids != pending[start : start + len(ids)] or any(
            ids[0] <= c < ids[-1] for c in cuts
        ):
            raise ValueError("Нарушена последовательность раскрытия.")
        scope = _point(blocks, numbers, ids, anchors)
        for row in (plan, paragraph):
            _numbers(row["sceneIds"], len(scenes))
            _numbers(row["blockIds"], len(blocks))
            _check_scope(row, scope)
        if catalogue:
            _check(stop)
            shown.update(_union(blocks[cursor : ids[-1]], "eventIds"))
            cursor = ids[-1]
            draft_claims.validate(paragraph, catalogue.at(scope, shown), previous)
            previous = paragraph["claims"][-1]
        start += len(ids)
    if not pending or start != len(pending):
        raise ValueError("Неполный план.")
    if selection:
        for name in ("plan", "recap"):
            for passage in answer[name]:
                if (
                    not isinstance(passage.get("text"), str)
                    or not passage["text"].strip()
                ):
                    raise ValueError("Нет текста выбранного пункта.")
        used = {
            k
            for b in blocks
            for field in ("selectedFactIds", "selectedActionIds", "selectedQuestionIds")
            for k in b[field]
        }
        if used != set(selection["selectedIds"]):
            raise ValueError("План потерял выбранные источники.")
        if (
            selection["wordBudget"]
            and sum(len(r["text"].split()) for r in answer["recap"])
            > selection["wordBudget"]
        ):
            raise ValueError("Пересказ превышает бюджет слов.")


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
    *,
    goal: Json | None = None,
    analysis: Json | None = None,
) -> Json:
    _check(stop)
    settings = draft_selection.options({} if goal is None else goal)
    if "story" not in memory and (goal is not None or analysis):
        raise ValueError("Для отбора нужна новая версия памяти.")
    changes = draft_selection.author_scenes(story, analysis)
    limits = {
        name: _Budget(models.get(name))
        for name in ("blocks", "scenes", "threads", "plan", "recap")
    }
    with _Stages(stop, Server) as stages:
        selection = None
        if "story" in memory:
            edits = draft_selection.priorities(memory, analysis, changes)
            progress(0, 1)
            offset = 0

            def selecting(current: int, total: int) -> None:
                nonlocal offset
                offset = total
                progress(current, total + 1)

            prepared = prepare_selection(
                story,
                speech,
                memory,
                memory_id,
                stages.use(limits["plan"]),
                stop,
                limits["plan"],
                minutes=settings.get("minutes"),
                theme=settings.get("theme", ""),
                include=tuple(settings.get("includeIds", [])),
                exclude=tuple(settings.get("excludeIds", [])),
                changes=edits,
                word_budget=settings["minutes"] * settings["wordsPerMinute"]
                if "minutes" in settings
                else None,
                progress=selecting,
            )
            assert prepared is not None
            selection = draft_selection.choose(memory, prepared, settings, edits)
        return _generate(
            story,
            speech,
            memory,
            stop,
            (lambda current, total: progress(current + offset, total + offset))
            if selection
            else progress,
            memory_id,
            stages,
            limits,
            selection,
            analysis,
            changes,
        )


def _split_author_block(
    index: int,
    ranges: list[list[int]],
    blocks: list[Json],
    numbers: list[int],
    scenes: list[Json],
    sources: list[list[Json]],
    analysis: Json,
    selection: Json,
) -> None:
    """Делим только ещё не озвученный хвост, между целыми свидетельствами."""
    (number,) = ranges[index]
    pos = number - 1
    scene = numbers[pos] - 1
    local = pos - numbers.index(scene + 1)
    original = blocks[pos]["authorBlock"] - 1
    card = analysis["scenes"][scene]["blocks"][original]
    items = sources[pos]
    middle = len(items) // 2
    halves = [items[:middle], items[middle:]]
    fragments = [
        {**draft_plan.author_block(card, original, rows), **_sources(rows, selection)}
        for rows in halves
    ]
    scenes[scene]["blocks"][local : local + 1] = fragments
    blocks[pos : pos + 1] = fragments
    numbers.insert(pos, scene + 1)
    sources[pos : pos + 1] = halves
    for following in ranges[index + 1 :]:
        following[:] = [n + 1 for n in following]
    ranges[index : index + 1] = [
        [number + i] for i, b in enumerate(fragments) if _chosen(b)
    ]


# @requirement REQ-GEN-008
def _recap_weight(data: Json, plan: str) -> int:
    """Объём пункта и только отобранных источников в его срезе."""
    texts = [plan, *(f["text"] for f in data["facts"])]
    texts.extend(
        e.get("visualNote", e["text"]) for e in data["events"] if "action" in e
    )
    texts.extend(
        s["text"]
        for s in data["speech"]
        if s["segmentId"] in data["selectedQuestionIds"]
    )
    return sum(len(text.split()) for text in texts)


def _generate(
    story: Dialogue,
    speech: Transcript,
    memory: Json,
    stop: Event,
    progress: Callable[[int, int], None],
    memory_id: str,
    stages: _Stages,
    limits: dict[str, _Budget],
    selection: Json | None,
    analysis: Json | None,
    changes: list[Json],
) -> Json:
    windows = timeline(story, speech, memory, memory_id, stop, selection)
    parts = draft_plan.partition(windows, analysis, memory["facts"]) if analysis else []
    batches = (
        [p[2] for p in parts]
        if parts
        else _batches(windows, min(b.available for b in limits.values()) // 2)
    )
    answer: Json = {
        "memoryId": memory_id,
        "facts": deepcopy(memory["facts"]),
        "plan": [],
        "recap": [],
    }
    facts = {f["id"]: f for f in memory["facts"]}
    anchors = draft_plan.owners(analysis, memory["facts"]) if analysis else None
    event_refs = draft_plan.event_sources(memory) if analysis else {}
    catalogue = draft_claims.Sources(memory) if selection else None
    if selection:
        answer["claimsVersion"] = 1
        answer["selection"] = selection
        if analysis:
            answer["analysisId"] = analysis["analysisId"]
    relations = _relation_slices(windows, selection)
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

    def build() -> None:
        window = 0
        if analysis:
            scenes = draft_plan.from_analysis(parts, analysis, changes)
            originals = [b for s in scenes for b in s["blocks"]]
        for n, batch in enumerate(batches, 1):
            groups = (
                [originals[n - 1]]
                if analysis
                else draft_blocks(
                    stages.use(limits["blocks"]), stop, limits["blocks"], batch
                )
            )
            cursor = 0
            for block in groups:
                rows = batch[cursor : cursor + block["itemCount"]]
                if "story" in memory:
                    block.update(_sources(rows, selection))
                cursor += len(rows)
                blocks.append(block)
                details = at_time(rows, block["throughMs"])
                if "story" in memory:
                    for item in details:
                        item["facts"] = [
                            visible_fact(
                                facts[f["id"]],
                                item["timeMs"] if analysis else block["throughMs"],
                                set(f["eventIds"]),
                            )
                            for f in item["facts"]
                        ]
                sources.append(details)
            if selection is None:
                cuts.add(len(blocks))
            elif batch[-1] is windows[window][-1]:
                # Техническая порция и авторский блок не заканчивают пункт.
                cuts.add(len(blocks))
                window += 1
            progress(n, total)
        # Один разговор может пересекать несколько границ знания.
        if not analysis:
            scenes = draft_scenes(
                stages.use(limits["scenes"]),
                stop,
                limits["scenes"],
                blocks,
                sources,
            )
        answer["scenes"] = scenes
        overview = sources
        if anchors is not None and selection:
            overview = draft_plan.structure_sources(scenes, sources, anchors)
            for scene, scope in zip(
                scenes, _scene_scopes(scenes, overview, selection), strict=True
            ):
                scene.update(scope)
        elif "story" in memory:
            for scene in scenes:
                scene.update(_references(scene["blocks"]))
        numbers = [i for i, s in enumerate(scenes, 1) for _ in s["blocks"]]
        progress(size + 1, total)
        structure = draft_structure(
            stages.use(limits["threads"]), stop, limits["threads"], answer, overview
        )
        answer.update(structure)
        for thread in answer["threads"]:
            thread.update(_thread(scenes, thread["sceneIds"]))
        progress(size + 2, total)
        server = stages.use(limits["plan"])
        ends = draft_structure(
            server, stop, limits["plan"], answer, overview, boundaries=True
        )["ends"]
        for i, n in enumerate(numbers, 1):
            if n in ends and (i == len(numbers) or numbers[i] != n):
                cuts.add(i)
        # @requirement REQ-PLT-002
        # Отделяем весь блок только в момент доступности выбранного ID.
        # Границы сцен и более ранние снимки того же факта не меняются.
        included = set(selection["includeIds"]) if selection else set()
        if included:
            for number, block in enumerate(blocks, 1):
                if any(
                    not included.isdisjoint(block[field])
                    for field in (
                        "selectedFactIds",
                        "selectedActionIds",
                        "selectedQuestionIds",
                    )
                ):
                    cuts.update((number - 1, number))
        progress(size + 3, total)
        ranges: list[list[int]] = []
        start = 1
        for end in sorted(cuts):
            ids = [i for i in range(start, end + 1) if _chosen(blocks[i - 1])]
            if ids:
                ranges.append(ids)
            start = end + 1

        def split(index: int) -> None:
            group = ranges[index]
            mid = len(group) // 2
            ranges[index : index + 1] = [group[:mid], group[mid:]]

        # @requirement REQ-FACT-008
        # @requirement REQ-PLT-002
        # После дробления обе стадии продолжаются с конца принятого пересказа.
        # Каждый возврат к плану добавляет границу между целыми блоками.
        weights: list[int] = []
        minimums: list[int] = []
        seen_events: set[str] = set()
        seen_sources: set[str] = set()
        remaining: int | None = selection["wordBudget"] if selection else None
        completed = size + 3
        while len(answer["recap"]) < len(ranges):
            name = "plan" if len(answer["plan"]) < len(ranges) else "recap"
            server = stages.use(limits[name])
            visible, prior = seen_events, seen_sources
            i = len(answer["recap"])
            start = ranges[i - 1][-1] + 1 if i else 1
            pending_weight = sum(weights[i:])
            reserved = sum(minimums[i:])
            while i < len(ranges):
                ids = ranges[i]
                _check(stop)
                end = ids[-1]
                scope = _point(blocks, numbers, ids, anchors)
                rows = [r for j in ids for r in sources[j - 1]]
                rows = at_time(rows, scope["throughMs"])
                shown = visible.union(_union(blocks[start - 1 : end], "eventIds"))
                # Ни заголовки целых сцен, ни тексты блоков из более широкого
                # запроса не могут пронести будущее в текущий фрагмент.
                data: Json = {
                    **scope,
                    "facts": [
                        visible_fact(facts[k], scope["throughMs"], shown)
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
                    data.update(
                        _structure_for_point(
                            answer, scope, not selection and end == len(blocks)
                        )
                    )
                else:
                    _check_scope(answer["plan"][i], scope)
                    data["plan"] = answer["plan"][i]["text"]
                options = None
                previous_claim = None
                word_limit = None
                accepted = prior
                if selection and catalogue:
                    accepted = prior.copy()
                    data = draft_plan.restrict(
                        data,
                        memory["story"],
                        draft_plan.edits_at(scenes, scope, shown, event_refs, prior),
                        selection,
                        accepted,
                    )
                    available = catalogue.at(scope, shown)
                    # @requirement REQ-FACT-008
                    # Единственная опора уже обязательна по схеме parts.
                    # Для нескольких учитываем выбор и в оценке обоих запросов.
                    if included and len(available) > 1:
                        local = [key for key in available if key in included]
                        if local:
                            data["includeIds"] = local
                    supports = [draft_claims.support(row) for row in available.values()]
                    if name == "recap":
                        options = available
                        data["supports"] = supports
                        if i:
                            previous_claim = answer[name][-1]["claims"][-1]
                    if name == "plan" and not fits_passages(
                        data, limits, remaining, supports
                    ):
                        if len(ids) > 1:
                            split(i)
                            continue
                        if analysis and len(rows) > 1:
                            _split_author_block(
                                i,
                                ranges,
                                blocks,
                                numbers,
                                scenes,
                                sources,
                                analysis,
                                selection,
                            )
                            continue
                    if remaining is not None and name == "recap":
                        # @requirement REQ-FACT-008
                        # Резервируем по слову на каждую обязательную часть
                        # следующих абзацев. Только остаток делим по плотности.
                        minimum = minimums[i]
                        reserved -= minimum
                        word_limit = remaining - reserved
                        if word_limit < minimum:
                            if remaining >= len(ranges) - i:
                                raise ValueError(
                                    "Бюджет слов не вмещает отдельные части для выбора автора."
                                )
                            raise ValueError(
                                "Бюджет слов меньше числа абзацев пересказа."
                            )
                        share = (word_limit - minimum) * weights[i] // pending_weight
                        data["targetWords"] = max(
                            minimum, min(weights[i], minimum + share)
                        )
                        pending_weight -= weights[i]
                try:
                    passage = draft_passage(
                        server,
                        stop,
                        name,
                        limits[name],
                        data,
                        options,
                        previous_claim,
                        word_limit=word_limit,
                    )
                except PassageOverload:
                    _check(stop)
                    if not selection or len(ids) == 1:
                        raise
                    split(i)
                    if name == "plan":
                        continue
                    del answer["plan"][i:]
                    del weights[i:]
                    del minimums[i:]
                    break
                visible, prior = shown, accepted
                start = end + 1
                if name == "recap":
                    seen_events, seen_sources = visible, prior
                if remaining is not None:
                    if name == "plan":
                        weights.append(_recap_weight(data, passage["text"]))
                        minimums.append(max(1, len(data.get("includeIds", []))))
                    else:
                        remaining -= len(passage["text"].split())
                answer[name].append({**scope, **passage})
                base = size if name == "plan" else 2 * size
                completed = max(completed, base + 3 + (i + 1) * size // len(ranges))
                progress(completed, total)
                i += 1
                _check(stop)

    build()
    validate_draft(
        answer,
        memory_id,
        memory,
        story,
        speech,
        stop,
        analysis,
        selection and selection["options"],
    )
    _check(stop)
    return answer
