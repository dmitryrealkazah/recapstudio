"""Отдельный отчёт по готовому тексту варианта с отбором."""

import re
from collections import Counter
from collections.abc import Callable
from threading import Event

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.audit_model import _Audit
from backend.generation.claim_comparison import details
from backend.generation.dialogue import Json, _Budget, _check, _Stages
from backend.generation.draft_comparison import compare
from backend.generation.draft_plan import owners
from backend.generation.fact_review import (
    _blocks,
    _extract,
    _report,
    _scope,
    _sentences,
)
from backend.generation.facts import _norm
from backend.generation.relations import current_positions
from backend.generation.story_memory import visible_fact
from backend.generation.story_selection import _items
from backend.inference.local_api import Target
from backend.inference.server import Server


class Evidence:
    def __init__(self, memory: Json, blocks: list[tuple[int, Json]], draft: Json):
        self.memory = memory
        self.blocks = blocks
        self.items = {item["id"]: item for item in _items(memory, memory["story"])}
        self.frames = {f["frameId"]: f["timeMs"] for f in memory["story"]["frames"]}
        self.phrases = {s["segmentId"]: s for s in memory["story"]["segments"]}
        self.actions = {a["id"]: a for a in memory["story"]["actions"]}
        self.facts = {f["id"]: f for f in memory["facts"]}
        names = {
            p["id"]: _norm(p["name"])
            for p in memory["story"]["characters"]
            if p["name"]
        }
        counts = Counter(names.values())
        self.names = {
            key: name
            for key, name in names.items()
            if counts[name] == 1 and re.fullmatch("[а-я]+(?: [а-я]+)*", name)
        }
        self.owners = owners(draft, memory["facts"])
        self.relations = {
            key: (i, scene)
            for i, (scene, block) in enumerate(blocks, 1)
            for key in block["factIds"]
            if "relation" in self.facts[key]
        }

    def direct_name(self, row: Json) -> str:
        # Только после visible_fact: кадр говорящего и снимок знания
        # могут стать доступны гораздо позже конца фразы.
        speaker = row["participants"]["speaker"]
        key = speaker["characterId"]
        actor = row["participants"]["actor"]
        phrase = self.phrases[speaker["segmentId"]]
        if (
            speaker["basis"] != "direct"
            or not key
            or key not in self.names
            or row["segmentIds"] != [speaker["segmentId"]]
            or phrase["text"] != row["text"]
            or phrase["speaker"]["basis"] != "direct"
            or phrase["speaker"]["characterId"] != key
            or actor["characterId"] != key
            or actor["basis"] != "direct"
            or actor["segmentId"] != speaker["segmentId"]
            or len(row["knowledge"]) != 1
            or row["knowledge"][0]["characterId"] != key
            or row["knowledge"][0]["kind"] != "suspicion"
        ):
            return ""
        return self.names[key]

    # @requirement REQ-FACT-003
    def pool(self, point: Json) -> list[Json]:
        indices = point["blockIds"]
        through = min(point["throughMs"], self.blocks[indices[-1] - 1][1]["throughMs"])
        shown = {k for _, b in self.blocks[: indices[-1]] for k in b["eventIds"]}
        local = {
            k: self.blocks[i - 1][0]
            for i in indices
            for field in ("factIds", "actionIds", "questionIds")
            for k in self.blocks[i - 1][1][field]
        }
        # Прежнее высказывание об отношении может описывать сохраняющееся
        # знание. Само событие узнавания в новый эпизод не переносится.
        local.update(
            {k: scene for k, (i, scene) in self.relations.items() if i <= indices[-1]}
        )
        pool = []
        for key in sorted(local):
            item = self.items[key]
            if item["at"] > through:
                continue
            if key in self.facts:
                original = self.facts[key]
                row = visible_fact(original, through, shown)
                if "relation" in row:
                    row["holderName"] = original.get("holderName", "")
                if original["knowledge"] and not row["knowledge"]:
                    row["kind"] = "uncertain"
                if row["kind"] == "suspicion" and (name := self.direct_name(row)):
                    row["directName"] = name
            elif key in self.actions:
                action = self.actions[key]
                text = (item.get("visualNote") or item["sources"])[action["eventId"]]
                row = {
                    "id": key,
                    "text": text,
                    "kind": "fact",
                    "category": "action",
                    "roles": {"actor": ", ".join(item["actors"])},
                    "segmentIds": [],
                    "eventIds": [action["eventId"]],
                    "actionFrames": [
                        {"frameId": f, "timeMs": self.frames[f]}
                        for f in action["frameIds"]
                    ],
                }
            else:
                row = {
                    "id": key,
                    "text": item["sources"][key],
                    "kind": "uncertain",
                    "category": "question",
                    "roles": {},
                    "segmentIds": [key],
                    "eventIds": [
                        e["eventId"]
                        for e in self.memory["story"]["events"]
                        if e["eventId"] in shown and key in e["segmentIds"]
                    ],
                }
            pool.append(
                {
                    **row,
                    "availableMs": item["at"],
                    "sceneIds": sorted(self.owners.get(key) or {local[key]}),
                    "lastBlock": indices[-1],
                }
            )
        current_positions(sorted(pool, key=lambda f: self.items[f["id"]]["at"]))
        return pool

    def context(self, claim: Json) -> Json:
        """Для неизвестного памяти утверждения проверяем речь самого блока."""
        scene = claim["sceneIds"][0]
        end, events = claim["limits"][scene]
        ids = dict.fromkeys(
            sid
            for i in claim["blockIds"]
            for sid in self.blocks[i - 1][1]["segmentIds"]
            if self.phrases[sid]["revealedMs"] <= end
        )
        return {"segmentIds": list(ids), "eventIds": list(events)}


def _row(claim: Json, match: Json) -> Json:
    sources = match["sources"]
    row = _report(claim, match)
    if match["status"] == "missing":
        row["reason"] += " " + details(sources[0], {"roles": {}})
    if any(f.get("category") == "action" and f["roles"]["actor"] for f in sources):
        row["reason"] += " Рамка лица не подтверждает личность исполнителя."
    return {
        **row,
        **(
            {"lastBlock": sources[0]["lastBlock"]}
            if match["status"] == "missing"
            else {}
        ),
        "claimScene": claim["sceneIds"][0],
        **(
            {"fragmentProblem": claim["fragmentProblem"]}
            if claim.get("fragmentProblem")
            else {}
        ),
        "addition": match.get("addition", False),
        "coveredIds": match.get("coveredIds", []),
        "actionFrames": list(
            {
                ref["frameId"]: ref
                for f in sources
                for ref in f.get("actionFrames", [])
            }.values()
        ),
    }


# @requirement REQ-FACT-007
# @requirement REQ-FACT-008
def generate(
    story: Dialogue,
    speech: Transcript,
    draft: Json,
    memory: Json,
    target: Target | None,
    stop: Event,
    progress: Callable[[int, int], None],
) -> Json:
    _check(stop)
    if (
        draft["storyDigest"] != memory["storyDigest"]
        or draft["memoryId"] != memory["memoryId"]
    ):
        raise ValueError("Вариант другой истории.")
    sentences = _sentences(draft)
    blocks = _blocks(story, speech, draft)
    for sentence in sentences:
        _scope(sentence, draft, memory, blocks)
    total = 2 * len(sentences)
    progress(0, total)
    claims = []
    budget = _Budget(target)
    with _Stages(stop, Server) as stages:
        audit = _Audit(stages.use(budget), budget, stop)
        for n, batch in audit.batches(
            sentences,
            4,
            lambda _, part, retry: _extract(audit, part, retry, blind=True),
        ):
            claims.extend(batch)
            progress(n, total)
    evidence = Evidence(memory, blocks, draft)
    selection = draft["selection"]
    expected = set(selection["selectedIds"]) | set(selection["mandatoryIds"])
    by_id = {}
    pools = {}
    for p, point in enumerate(draft["recap"], 1):
        _check(stop)
        pool = pools[p] = evidence.pool(point)
        for source in pool:
            key = source["id"]
            if (
                key not in evidence.relations
                or evidence.relations[key][0] in point["blockIds"]
            ):
                through = blocks[source["lastBlock"] - 1][1]["throughMs"]
                by_id[key] = {**source, "availableMs": min(point["throughMs"], through)}
    rows = []
    for n, claim in enumerate(claims, 1):
        _check(stop)
        scene = claim["sceneIds"][0]
        if claim["kind"] == "knowledge" and len(claim["limits"][scene][1]) > 1:
            claim["ambiguous"] = True
        match = compare(claim, pools[claim["paragraph"]])
        end = claim["limits"][scene][0]
        match["coveredIds"] = [
            key for key in match["coveredIds"] if end >= selection["later"].get(key, 0)
        ]
        row = _row(claim, match)
        if match["addition"] and not claim["ambiguous"]:
            row.update(evidence.context(claim))
            row["reason"] += " Источники блока приведены для независимой проверки."
        rows.append(row)
        expected.difference_update(match["coveredIds"])
        progress(len(sentences) + n * len(sentences) // len(claims), total)
    for key in sorted(expected):
        _check(stop)
        source = by_id[key]
        label = "обязательный" if key in selection["mandatoryIds"] else "выбранный"
        rows.append(
            _row(
                {
                    "paragraph": 0,
                    "sentence": 0,
                    "text": "",
                    "claim": source["text"],
                    "sceneIds": source["sceneIds"],
                },
                {
                    "status": "missing",
                    "correction": "",
                    "sources": [source],
                    "reason": f"Не найдено точной передачи: {label} источник {key}.",
                },
            )
        )
    _check(stop)
    return {
        "rows": rows,
        "scenes": [{k: s[k] for k in ("title", "summary")} for s in draft["scenes"]],
        "storyDigest": draft["storyDigest"],
    }
