"""Опоры из выбранной хронологии, только на время запроса модели."""

import json
import re

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json

GUIDE = """
Опоры могут быть выборкой. eventId — событие, sourceId — источник: speech дословно
или action по описанию события. speech=null — фраза не вошла, не восстанавливай её.
Роли только для этого источника:
speaker говорит, addressee — адресат, subject — о ком говорят, actor — исполнитель.
Участник: [основание, подтверждён, ID, имя, цитата]. direct подтверждает лишь говорящего,
profile — догадка, narrator — возможный рассказчик, unknown неизвестен. phrase и frame —
гипотезы по словам и кадру. Не повышай уверенность. Упоминание не доказывает действие.
Приоритет у указаний и правок автора, затем у дословной речи и ролей, не у описаний, линий
или плана. Не меняй роли по ним или видимости. Не переноси признание на другого.
Отличай сообщение, подозрение и отрицание от факта. Не выводи метки и основания.
"""

_LABEL = re.compile(
    r"\b(?:[efspр]\d+|eventId|sourceId|faceId|speaker|addressee|subject|actor|"
    r"direct|profile|narrator|unknown|phrase|frame|speech|actions?|evidence|confirmed|"
    r"audit-\d+|roles|basis|eventIds|sceneIds|sourceIds|blockText|edited|changes|versionBlocks|legacy|"
    r"titleParts|summaryParts)\b",
    re.IGNORECASE,
)


def check_text(text: str) -> None:
    if _LABEL.search(text):
        raise ValueError("Служебная метка в тексте.")


def enabled(story: Dialogue) -> bool:
    return story.get("mode") == "characters" and any(
        "roles" in e for e in story["events"]
    )


# @requirement REQ-CAST-012
# @requirement REQ-PLT-006
def sources(story: Dialogue, transcript: Transcript) -> dict[str, list[Json]]:
    if not enabled(story):
        return {}
    if story["transcriptId"] != transcript["transcriptId"]:
        raise ValueError("Чужая расшифровка.")
    speech = {s["segmentId"]: s["text"] for s in transcript["segments"]}
    result = {}
    for event in story["events"]:
        eid = event["eventId"]
        rows: dict[str, Json] = {
            sid: {"eventId": eid, "sourceId": sid, "speech": speech[sid]}
            for sid in event["segmentIds"]
        }
        for role, people in event["roles"].items():
            for p in people:
                key = p["sourceId"]
                if p["basis"] == "frame":
                    rows.setdefault(
                        key, {"eventId": eid, "sourceId": key, "action": event["text"]}
                    )
                rows[key].setdefault(role, []).append(
                    [p["basis"], p["confirmed"], p["faceId"], p["name"], p["quote"]]
                )
        if not any("action" in r for r in rows.values()):
            rows[eid] = {"eventId": eid, "sourceId": eid, "action": event["text"]}
        result[eid] = list(rows.values())
    return result


def encoded(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


# @requirement REQ-PLT-006
def sample(
    groups: dict[int, list[Json]],
    key: str,
    budget: int,
    *,
    detail_budget: int | None = None,
) -> list[Json]:
    """По одной целой опоре на группу за круг, с обоих концов серии."""
    if budget <= 0:
        return []
    numbers = list(groups)
    order = [numbers[i // 2 if not i % 2 else -1 - i // 2] for i in range(len(numbers))]

    # При нехватке места предпочитаем подтверждённый голос фоновому
    # описанию, но показываем отобранные события в исходном порядке.
    def rank(row: Json) -> int:
        if "speaker" in row and row["speaker"][0][1]:
            return 0
        return 1 if "speaker" in row or "actor" in row else 2

    def prepare(i: int, row: Json) -> tuple[Json, int]:
        item = {key: i, **row}
        size = len(encoded(item).encode()) + 1
        if size > budget and row.get("speech"):
            # Не подставляем соседнюю реплику вместо слишком длинной цитаты.
            action = next(
                (
                    r["action"]
                    for r in groups[i]
                    if r.get("eventId") == row["eventId"] and "action" in r
                ),
                None,
            )
            if action:
                item.update(speech=None, action=action)
                size = len(encoded(item).encode()) + 1
        return item, size

    # Резервируем по одной опоре для каждой сцены. Если прямые фразы
    # одновременно не входят, допускаем более короткую альтернативу.
    candidates = {}
    preferred = {}
    minimum = {}
    for i in order:
        rows = [prepare(i, r) for r in groups[i] if "speech" in r or "action" in r]
        indices = [j for j, (_, size) in enumerate(rows) if size <= budget]
        if not indices:
            continue
        candidates[i] = rows
        preferred[i] = min(indices, key=lambda j: (rank(rows[j][0]), rows[j][1]))
        minimum[i] = min(indices, key=lambda j: (rows[j][1], rank(rows[j][0])))
    costs = {i: candidates[i][j][1] for i, j in minimum.items()}
    direct = {
        i: candidates[i][j][1]
        for i, j in preferred.items()
        if rank(candidates[i][j][0]) == 0
    }
    reserve = sum(costs.values())
    if detail_budget is not None:
        # Минимальное представительство сцен важнее расширения описаний.
        budget = min(budget, max(reserve, detail_budget))
    if reserve > budget:
        # Максимум сцен. При равной цене предпочитаем подтверждённый
        # голос, затем сохраняем порядок обхода с двух концов.
        reserve = 0
        for i in sorted(costs, key=lambda i: (costs[i], direct.get(i) != costs[i])):
            size = costs[i]
            if reserve + size <= budget:
                reserve += size
            else:
                del costs[i]
    # Не уменьшая охват, выбираем наименьшую доплату за ещё один голос:
    # в той же сцене или вместо самой дорогой сцены без подтверждения.
    while True:
        background = [
            i for i in reversed(candidates) if i in costs and costs[i] != direct.get(i)
        ]
        if not background:
            break
        victim = max(background, key=costs.__getitem__)
        upgrades = []
        for i, size in direct.items():
            if costs.get(i) == size:
                continue
            remove = i if i in costs else victim
            upgrades.append((size - costs[remove], i, remove))
        if not upgrades:
            break
        extra, add, remove = min(upgrades, key=lambda option: option[0])
        if reserve + extra > budget:
            break
        del costs[remove]
        costs[add] = direct[add]
        reserve += extra
    selected: dict[tuple[int, int], Json] = {}
    used = 0
    queue = []
    for pos, i in enumerate(candidates):
        if i not in costs:
            continue
        rows = candidates[i]
        reserve -= costs[i]
        index = preferred[i]
        if used + rows[index][1] + reserve > budget:
            index = minimum[i]
        item, size = rows[index]
        if used + size <= budget:
            selected[i, index] = item
            used += size
        # После первого круга во всей серии берём подтверждённые
        # реплики прежде предположений и фона коротких сцен.
        counts = [0, 0, 0]
        for j, (row, _) in enumerate(rows):
            if j != index:
                priority = rank(row)
                queue.append((priority, counts[priority], pos, i, j))
                counts[priority] += 1
    for _, _, _, i, index in sorted(queue):
        item, size = candidates[i][index]
        if used + size <= budget:
            selected[i, index] = item
            used += size
    return [selected[k] for k in sorted(selected)]
