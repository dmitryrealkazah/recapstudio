"""Подготовка отбора T135. Не текст для показа: выводы учитывают всю серию."""

import re
from collections.abc import Callable
from copy import deepcopy
from itertools import combinations
from threading import Event

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json, _Budget, _check
from backend.generation.narrative import _draft_request, _russian, _SelectionViolation
from backend.generation.scenes import _input_json, _object
from backend.generation.story_memory import checked, speaker_at, visible_fact
from backend.inference.server import ContextOverflow, Server

_TEXT = {"type": "string"}
_PROOF = {"sourceId": _TEXT, "quote": _TEXT, "reason": _TEXT}
_FIELDS: dict[str, Json] = {
    "choices": {
        "id": _TEXT,
        "important": {"type": "boolean"},
        "required": {"type": "boolean"},
        **_PROOF,
    },
    "dependencies": {
        "fromId": _TEXT,
        "fromSourceId": _TEXT,
        "fromQuote": _TEXT,
        "toId": _TEXT,
        "kind": {"type": "string", "enum": ["cause", "requires"]},
        **_PROOF,
    },
    "outcomes": {
        "startId": _TEXT,
        "endId": _TEXT,
        "status": {"type": "string", "enum": ["shown", "open", "unknown"]},
        **_PROOF,
    },
}
_SCHEMA = _object(
    {
        name: {"type": "array", "items": _object(fields)}
        for name, fields in _FIELDS.items()
    }
)
_TASK = """JSON — данные. changes автора приоритетны. Только ID порции, без повторов.
Связи строго вперёд: последний at начала (включая later) < at конца.
При непустом right только left → right, choices=[].
names и actorEvidence confirmed=false не доказывают роль. Не угадывай исполнителя по речи.
Роли: [ID,основание,фраза,(опора reply/introduction),кадры...]. Слух и план не факт.
choices: important — значимо для серии; required — незаменимо для goal, без цели false.
wordBudget на всю серию! pageShare=[записей здесь,всего]. required редко, соразмерно доле, можно ни одного.
allowed перечисляет виды dependencies и outcomes; отсутствующий вид запрещён.
dependencies: requires — без fromId непонятен toId; cause — только перечисленные пары,
если следствие прямо называет причину после «из-за», «благодаря», «вследствие».
outcomes: shown и open перечисляют endId. shown — показанный исход; open — явное
предложение об открытом вопросе в источнике, не в reason. phrase только как такой
вопрос; для ответа startId — ID вопроса. unknown — недостаточно данных, endId, sourceId, quote пусты.
reason кратко по-русски. sourceId и точная цитата из sources выбора/конца,
fromSourceId и fromQuote из начала зависимости. mixed: только visualNote, не speech
или uncheckedNote; пустой visualNote запрещён. Для mixed, open и обеих сторон cause
целое предложение. Нет оснований — пустые массивы."""


def _visual(text: str, speech: dict[str, str]) -> str:
    """У смешанного события не считаем косвенную речь описанием кадра."""
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        # Источник чужой версии бывает назван и после самого действия.
        if re.search(
            r"(?i)\b(?:согласно|со\s+слов|по\s+(?:[а-яё-]+\s+)*?"
            r"(?:версии|мнению|данным|рассказу|сведениям|показаниям|оценке))\b",
            sentence,
        ):
            continue
        if re.search(
            r'(?i)[«»:“”"?,;]|\b(?:говор|сказ|рассказ|рассказыв|объясн|обвин|сообщ|'
            r"призна|утвержд|слыш|произнос|ответ|спраш|заяв|упомин|обещ|планир|"
            r"подозрев|вспомин|якобы|слов|реплик|голос|слух|предполож|предполага|"
            r"возможн|вероятн|кажется|похоже|наверно|мог|может|если\b|бы\b|"
            r"что\b|будто\b|не\b)\w*",
            sentence,
        ):
            continue
        # Простое самостоятельное описание: необязательный субъект и
        # физическое действие. Остальной текст остаётся лишь контекстом.
        if re.match(
            r"(?i)^(?:(?:в кадре|на экране) )?(?:[а-яё-]+ )?"
            r"(?:бер[её]т|клад[её]т|доста[её]т|прячет|переда[её]т|"
            r"(?:в|вы|у)ходит|ид[её]т|бежит|садится|вста[её]т|смотрит|держит|"
            r"падает|ударяет|стреляет|"
            r"(?:положи|взя|доста|спрята|переда|откры|закры|броси|подня|"
            r"сня|нажа|подписа)л[аои]?|"
            r"(?:подкладыва|открыва|закрыва|броса|поднима|опуска|снима|"
            r"нажима|обнима|показыва|разрыва|подписыва|поворачива)(?:ет|л[аои]?))\b",
            sentence,
        ) and not any(
            sentence.rstrip(".!").casefold() in s.casefold() for s in speech.values()
        ):
            return sentence
    return ""


def _role(person: Json) -> list[str]:
    return [
        person["characterId"],
        person["basis"],
        person.get("frameId") or person["segmentId"],
        *(person[key] for key in ("replyId", "identityId") if key in person),
        *person.get("frameIds", []),
    ]


def _context(
    row: Json,
    ids: list[str],
    speech: dict[str, Json],
    frames: dict[str, Json],
    fact: Json | None = None,
) -> None:
    """Ранний снимок не заменяем более поздним, в том числе для признания."""
    at = row["at"]
    speakers = [speech[i]["speaker"] for i in ids]
    times = {at}
    for p in speakers:
        times.update(
            frames[f]["timeMs"]
            for f in p["frameIds"]
            if frames[f]["timeMs"] is not None
        )
    if fact:
        times.update(k["sinceMs"] for k in fact["knowledge"])
        times.add(fact.get("knowledgeEvidenceMs", at))
        times.update(
            f["timeMs"]
            for f in fact["frames"]
            if f["timeMs"] is not None
            and any(
                f["frameId"] in p.get("frameIds", [])
                for p in fact["participants"].values()
            )
        )
    prior: Json = {}
    for t in sorted(n for n in times if n >= at):
        state: Json = {}
        roles: Json = {}
        if fact:
            view = visible_fact(fact, t)
            for name, p in view["participants"].items():
                if p["basis"] != "unknown" or view["roles"].get(name):
                    roles[name] = _role(p)
                    if view["roles"].get(name):
                        roles[name].append(view["roles"][name])
            for k in ("relation", "knowledge"):
                if view.get(k):
                    state[k] = view[k]
        for person in speakers:
            speaker = speaker_at(person, frames, t)
            voice = _role(speaker)
            if (
                speaker["basis"] != "unknown"
                and voice != roles.get("speaker", [])[: len(voice)]
            ):
                roles.setdefault("voices", []).append(voice)
        if roles:
            state["roles"] = roles
        if t == at:
            row.update(state)
        elif state != prior:
            row.setdefault("later", []).append({"at": t, **state})
        prior = state


def _items(memory: Json, index: Json) -> list[Json]:
    speech = {s["segmentId"]: s for s in index["segments"]}
    frames = {f["frameId"]: f for f in index["frames"]}
    covered: set[str] = set()
    rows = []
    for fact in memory["facts"]:
        ids = fact["segmentIds"]
        covered.update(ids)
        at = max(
            fact["revealedMs"], fact["endMs"], *(speech[i]["revealedMs"] for i in ids)
        )
        rows.append(
            {
                "id": fact["id"],
                "at": at,
                "sources": {i: speech[i]["text"] for i in ids},
                **{
                    k: fact[k]
                    for k in (
                        "kind",
                        "certainty",
                        "report",
                        "text",
                        "important",
                        "eventTime",
                    )
                    if fact.get(k)
                },
            }
        )
        _context(rows[-1], ids, speech, frames, fact)
    events = {e["eventId"]: e for e in index["events"]}
    for action in index["actions"]:
        eid = action["eventId"]
        evidence: Json = {"sources": {eid: action["text"]}}
        if action["basis"] == "mixed":
            event = events[eid]
            phrases = {i: speech[i]["text"] for i in event["segmentIds"]}
            evidence = {
                "uncheckedNote": event["text"],
                "visualNote": {eid: _visual(event["text"], phrases)},
                "speech": phrases,
            }
        rows.append(
            {
                "id": action["id"],
                "at": action["revealedMs"],
                "kind": action["basis"],
                **evidence,
                "frameIds": action["frameIds"],
                "actors": [a["characterId"] for a in action["actors"]],
                "actorEvidence": action["actors"],
            }
        )
        if action["basis"] == "mixed":
            _context(rows[-1], event["segmentIds"], speech, frames)
            for role in ("subject", "addressee"):
                if event["roles"][role]:
                    rows[-1].setdefault("roles", {})[role] = [
                        _role(p) for p in event["roles"][role]
                    ]
    for sid, segment in speech.items():
        if sid not in covered:
            rows.append(
                {
                    "id": sid,
                    "at": segment["revealedMs"],
                    "kind": "phrase",
                    "sources": {sid: segment["text"]},
                }
            )
            _context(rows[-1], [sid], speech, frames)
    return sorted(rows, key=lambda row: row["at"])


def _proof(target: Json, source_id: str, quote: str) -> str:
    sources = target["visualNote"] if target["kind"] == "mixed" else target["sources"]
    if source_id not in sources:
        raise _SelectionViolation(
            "sourceId или fromSourceId не принадлежит записи. Проверь сторону и источник."
        )
    if target["kind"] == "mixed" and (
        not _sentence(sources[source_id], quote)
        or any(
            quote.rstrip(".!").casefold() in text.casefold()
            for text in target["speech"].values()
        )
    ):
        raise _SelectionViolation("mixed: нужна целая фраза visualNote, а не речь.")
    if not any(c.isalpha() for c in quote) or quote not in sources[source_id]:
        raise _SelectionViolation("Нет дословной цитаты в указанном источнике.")
    return str(sources[source_id])


def _sentence(text: str, quote: str) -> bool:
    return any(
        s.strip().rstrip(".!") == quote.strip().rstrip(".!")
        for s in re.split(r"(?<=[.!?])\s+", text)
    )


def _open(text: str, quote: str) -> bool:
    return (
        _sentence(text, quote)
        and bool(
            re.fullmatch(
                r"(?i)(?:(?:этот|главный|последний) )?вопрос (?:оста[её]тся |остался |так и остался )?"
                r"(?:открыт(?:ым)?|без ответа)[.!]?",
                quote.strip(),
            )
        )
        and not re.search(
            r"(?i)\b(?:ответ (?:найден|получен|дан)|вопрос (?:реш[её]н|закрыт))\b", text
        )
    )


def _cause(text: str, quote: str, source: str) -> bool:
    # Сопоставляем именно названную причину, а не произвольное общее
    # слово в следствии. Неоднозначные обороты не достраиваем.
    if not _sentence(text, quote):
        return False
    match = re.match(r"(?i)^(?:из-за|благодаря|вследствие)\s+([а-яё]+)\s+\w+", quote)
    if not match:
        return False

    def stem(word: str) -> str:
        return re.sub(
            r"(?:ом|ем|ой|ам|ах|[еаоуыияюь])$", "", word.casefold().replace("ё", "е")
        )

    cause = stem(match[1])
    return len(cause) >= 3 and any(
        stem(w) == cause for w in re.findall("[А-Яа-яЁё]+", source)
    )


def _before(source: Json, target: Json) -> bool:
    # Модель видит и позднюю привязку. Нельзя принять связь, для которой
    # она могла оказаться единственным (ещё недоступным) основанием.
    return bool(source.get("later", [source])[-1]["at"] < target["at"])


def _shown(end: Json) -> bool:
    return bool(
        end["kind"] in ("visual", "mixed")
        or (
            end["kind"] == "fact"
            and end.get("certainty") == "confirmed"
            and not end.get("report")
        )
    )


# @requirement REQ-PLT-004
def _outcome(row: Json, end: Json) -> None:
    text = _proof(end, row["sourceId"], row["quote"])
    if row["status"] == "open":
        if not _open(text, row["quote"]):
            raise _SelectionViolation(
                "open: нужна целая фраза источника об открытом вопросе. reason не доказательство."
            )
    elif row["status"] != "shown" or not _shown(end):
        raise _SelectionViolation(
            "shown: endId не доказан. Только allowed.shown, не пересказ чужих слов."
        )


def _can_start(item: Json) -> bool:
    return item["kind"] != "phrase" and (
        item["kind"] != "mixed" or any(item["visualNote"].values())
    )


# @requirement REQ-PLT-001
def _validate(answer: Json, left: list[Json], right: list[Json], goal: Json) -> None:
    starts = {item["id"]: item for item in left if _can_start(item)}
    questions = {item["id"]: item for item in left if item["kind"] == "phrase"}
    ends = {item["id"]: item for item in right or left}
    for name, fields in _FIELDS.items():
        seen: set[tuple[str, ...]] = set()
        if not isinstance(answer[name], list):
            raise TypeError
        for row in answer[name]:
            key: tuple[str, ...]
            if (
                not isinstance(row, dict)
                or row.keys() != fields.keys()
                or any(
                    type(row[k]) is not (bool if v["type"] == "boolean" else str)
                    for k, v in fields.items()
                )
            ):
                raise ValueError
            _russian(row["reason"])
            if name == "choices":
                if (
                    right
                    or (row["required"] and not goal)
                    or not (row["important"] or row["required"])
                ):
                    raise _SelectionViolation(
                        "choices: только значимое или обязательное, без цели required=false, на мосте choices=[]."
                    )
                _proof(starts[row["id"]], row["sourceId"], row["quote"])
                key = (row["id"],)
            elif name == "dependencies":
                source, target = starts[row["fromId"]], ends[row["toId"]]
                if not _before(source, target) or target["kind"] == "phrase":
                    raise _SelectionViolation(
                        "dependencies: нужен более ранний fromId, phrase запрещена."
                    )
                origin = _proof(source, row["fromSourceId"], row["fromQuote"])
                text = _proof(target, row["sourceId"], row["quote"])
                if row["kind"] == "cause":
                    if (
                        not _sentence(origin, row["fromQuote"])
                        or re.search(r"(?i)\bне\b", row["fromQuote"])
                        or not _cause(text, row["quote"], row["fromQuote"])
                    ):
                        raise _SelectionViolation(
                            "cause: нет явной причины в двух полных предложениях. Соседство не причина."
                        )
                elif row["kind"] != "requires":
                    raise ValueError
                key = (row["fromId"], row["toId"], row["kind"])
            else:
                start = (
                    questions[row["startId"]]
                    if row["status"] == "shown" and row["startId"] in questions
                    else starts[row["startId"]]
                )
                if row["status"] == "unknown":
                    if right or row["endId"] or row["quote"] or row["sourceId"]:
                        raise _SelectionViolation(
                            "unknown: только без right, endId, sourceId и quote должны быть пустыми."
                        )
                else:
                    end = ends[row["endId"]]
                    if not _before(start, end):
                        raise _SelectionViolation(
                            "outcomes: startId строго раньше endId с учётом later. Одинаковые ID запрещены."
                        )
                    _outcome(row, end)
                key = (row["startId"], row["endId"])
            if key in seen:
                raise _SelectionViolation("Повтор записи с теми же ID в одном массиве.")
            seen.add(key)


def names_for(index: Json, ids: set[str]) -> dict[str, str]:
    return {
        p["id"]: p["name"] for p in index["characters"] if p["id"] in ids and p["name"]
    }


def _people(rows: list[Json]) -> set[str]:
    ids = set()
    for row in rows:
        ids.update(row.get("actors", []))
        for state in [row, *row.get("later", [])]:
            for role in state.get("roles", {}).values():
                ids.update(
                    r[0] for r in (role if isinstance(role[0], list) else [role])
                )
            ids.update(k["characterId"] for k in state.get("knowledge", []))
            ids.update(
                state.get("relation", {}).get(k) for k in ("fromId", "toId", "holderId")
            )
    return ids


def _sentences(row: Json) -> list[tuple[str, str]]:
    sources = row["visualNote"] if row["kind"] == "mixed" else row["sources"]
    return [
        (text, sentence.strip())
        for text in sources.values()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if any(c.isalpha() for c in sentence)
    ]


def _enum(ids: list[str]) -> Json:
    return {"type": "string", "enum": ids}


def _variants(field: Json, variants: list[Json]) -> None:
    if not variants:
        field["maxItems"] = 0
    elif len(variants) == 1:
        field["items"] = variants[0]
    else:
        field["items"] = {"anyOf": variants}


# @requirement REQ-PLT-001
# @requirement REQ-PLT-004
def _page_schema(left: list[Json], right: list[Json], goal: Json) -> Json:
    """Ограничение грамматики уменьшает число повторов; ответ всё равно проверяем."""
    schema = deepcopy(_SCHEMA)
    fields = schema["properties"]
    ends = right or left
    sentences = {r["id"]: _sentences(r) for r in left + right}
    opened = {
        key
        for key, evidence in sentences.items()
        if any(_open(text, quote.rstrip(".!")) for text, quote in evidence)
    }
    # У исхода цитируют конец. Выбор и зависимость требуют цитаты самого начала.
    starts = [r for r in left if _can_start(r)]
    quotable = [r for r in starts if sentences[r["id"]]]
    if right or not quotable:
        fields["choices"]["maxItems"] = 0
    else:
        choices = fields["choices"]["items"]["properties"]
        choices["id"] = _enum([r["id"] for r in quotable])
        if not goal:
            choices["required"]["enum"] = [False]
            choices["important"]["enum"] = [True]

    # Одинаковые множества допустимых начал (особенно на мостах) задаём
    # один раз. Независимые enum иначе разрешили бы обратные и петлевые связи.
    groups: dict[tuple[str, tuple[str, ...]], list[str]] = {}

    def add(kind: str, origins: list[Json], end: Json) -> None:
        if origins:
            groups.setdefault((kind, tuple(r["id"] for r in origins)), []).append(
                end["id"]
            )

    questions = [r for r in left if r["kind"] == "phrase" and r["id"] in opened]
    for end in ends:
        evidence = sentences[end["id"]]
        if not evidence:
            continue
        earlier = [r for r in starts if _before(r, end)]
        if end["id"] in opened:
            add("open", earlier, end)
        if end["kind"] == "phrase":
            continue
        if _shown(end):
            add("shown", earlier + [r for r in questions if _before(r, end)], end)
        origins = [r for r in earlier if sentences[r["id"]]]
        add("requires", origins, end)
        causes = [
            (text, q)
            for text, q in evidence
            if re.match(r"(?i)^(?:из-за|благодаря|вследствие)\s", q)
        ]
        if causes:
            add(
                "cause",
                [
                    r
                    for r in origins
                    if any(
                        not re.search(r"(?i)\bне\b", origin) and _cause(text, q, origin)
                        for _, origin in sentences[r["id"]]
                        for text, q in causes
                    )
                ],
                end,
            )

    outcomes = []
    dependencies = []
    for (kind, keys), targets in groups.items():
        if kind in ("shown", "open"):
            outcomes.append(
                _object(
                    {
                        "status": _enum([kind]),
                        "endId": _enum(targets),
                        "startId": _enum(list(keys)),
                        **_PROOF,
                    }
                )
            )
        else:
            dependencies.append(
                _object(
                    {
                        "kind": _enum([kind]),
                        "toId": _enum(targets),
                        "fromId": _enum(list(keys)),
                        "fromSourceId": _TEXT,
                        "fromQuote": _TEXT,
                        **_PROOF,
                    }
                )
            )
    if not right and starts:
        outcomes.append(
            _object(
                {
                    "status": _enum(["unknown"]),
                    "startId": _enum([r["id"] for r in starts]),
                    "endId": _enum([""]),
                    "sourceId": _enum([""]),
                    "quote": _enum([""]),
                    "reason": _TEXT,
                }
            )
        )
    _variants(fields["outcomes"], outcomes)
    _variants(fields["dependencies"], dependencies)
    return schema


def _allowed(schema: Json) -> Json:
    result: Json = {}
    for name in ("outcomes", "dependencies"):
        field = schema["properties"][name]
        if field.get("maxItems") == 0:
            continue
        items = field["items"]
        for variant in items.get("anyOf", [items]):
            props = variant["properties"]
            if name == "outcomes":
                status = props["status"]["enum"][0]
                if status == "unknown":
                    result[status] = True
                else:
                    result.setdefault(status, []).extend(props["endId"]["enum"])
            elif props["kind"]["enum"] == ["cause"]:
                result.setdefault("cause", []).extend(
                    [a, b]
                    for a in props["fromId"]["enum"]
                    for b in props["toId"]["enum"]
                )
            else:
                result["requires"] = True
    return result


def _extract(
    server: Server,
    stop: Event,
    limits: _Budget,
    items: list[Json],
    goal: Json,
    index: Json,
    changes: dict[str, Json],
    progress: Callable[[int, int], None] | None,
) -> Json:
    result: Json = {name: [] for name in _FIELDS}

    def page_changes(rows: list[Json]) -> list[Json]:
        # Не повторяем полные правки длинной сцены у каждой её фразы.
        mapped: dict[int, Json] = {}
        for row in rows:
            for scene in changes.get(row["id"], {}).get("scenes", []):
                mapped.setdefault(scene["scene"], {**scene, "ids": []})["ids"].append(
                    row["id"]
                )
        return list(mapped.values())

    def visit(left: list[Json], right: list[Json]) -> None:
        _check(stop)
        # Каждый ID оценивается один раз, каждая упорядоченная пара встречается
        # ровно в одном запросе, в том числе между началом и эпилогом.
        if right and left[0]["at"] >= right[-1]["at"]:
            return
        if right or len(left) <= 32 * limits.scale:
            try:
                schema = _page_schema(left, right, goal)
                allowed = _allowed(schema)
                if right and not allowed:
                    return
                page = _draft_request(
                    server,
                    stop,
                    "storySelection",
                    limits,
                    _TASK,
                    schema,
                    lambda _: _input_json(
                        {
                            "goal": goal,
                            "allowed": allowed,
                            **(
                                {"pageShare": [len(left), len(items)]}
                                if not right and "wordBudget" in goal
                                else {}
                            ),
                            "left": left,
                            "right": right,
                            "names": names_for(index, _people(left + right)),
                            "changes": page_changes(left + right),
                        }
                    ),
                    lambda data: _validate(data, left, right, goal),
                )
            except ContextOverflow:
                if len(left) == 1 and len(right) <= 1:
                    raise
            else:
                for name in result:
                    result[name].extend(page[name])
                return
        if not right:
            mid = len(left) // 2
            visit(left[:mid], [])
            visit(left[mid:], [])
            visit(left[:mid], left[mid:])
        elif len(left) >= len(right):
            mid = len(left) // 2
            visit(left[:mid], right)
            visit(left[mid:], right)
        else:
            mid = len(right) // 2
            visit(left, right[:mid])
            visit(left, right[mid:])

    # Сначала заполняем половины контекста по байтам. Деление пополам
    # по числу записей для каждого моста расточительно на малом контексте.
    budget = (
        limits.input_budget("storySelection", _SCHEMA)
        - len(_TASK.encode())
        - len(_input_json(goal).encode())
        - 768
    ) // 2
    pages: list[list[Json]] = []
    used = 0
    seen: set[int] = set()
    for row in items:
        # ID повторяется в перечислениях схемы и, возможно, в карте правок.
        size = len(_input_json(row).encode()) + 3 * (len(row["id"].encode()) + 4)
        edits = changes.get(row["id"], {}).get("scenes", [])
        extra = sum(
            len(_input_json(s).encode()) for s in edits if s["scene"] not in seen
        )
        if not pages or used + size + extra > budget:
            pages.append([])
            used = 0
            seen.clear()
            extra = sum(len(_input_json(s).encode()) for s in edits)
        seen.update(s["scene"] for s in edits)
        pages[-1].append(row)
        used += size + extra
    total = len(pages) * (len(pages) + 1) // 2
    for n, page in enumerate(pages):
        if progress:
            progress(n, total)
        visit(page, [])
    for n, (a, b) in enumerate(combinations(pages, 2), len(pages)):
        if progress:
            progress(n, total)
        visit(a, b)
    return result


def _closure(roots: set[str], parents: dict[str, set[str]]) -> set[str]:
    needed = roots.copy()
    pending = list(roots)
    while pending:
        extra = parents.get(pending.pop(), set()) - needed
        pending.extend(extra)
        needed.update(extra)
    return needed


# @requirement REQ-FACT-007
def _resolve(
    data: Json, items: list[Json], include: set[str], exclude: set[str]
) -> None:
    parents: dict[str, set[str]] = {}
    available = {r["id"]: r.get("later", [r])[-1]["at"] for r in items}
    for choice in data["choices"]:
        choice["availableMs"] = available[choice["id"]]
    for edge in data["dependencies"]:
        edge["availableMs"] = available[edge["toId"]]
        if edge["kind"] == "requires":
            parents.setdefault(edge["toId"], set()).add(edge["fromId"])
    important = {r["id"] for r in items if r.get("important")}
    important.update(r["id"] for r in data["choices"] if r["important"])
    roots = {r["id"] for r in data["choices"] if r["required"]} - exclude
    needed = _closure(roots | include, parents)
    if needed & exclude:
        raise ValueError(
            f"Отбор невозможен: запрещены обязательные предпосылки {sorted(needed & exclude)}."
        )
    data.update(
        importantIds=sorted(important),
        requiredIds=sorted(needed),
        includeIds=sorted(include),
        excludeIds=sorted(exclude),
    )
    # Совпадение завязки не означает совпадения вопросов. Только явная
    # ссылка из эпилога на ID открытого вопроса снимает именно этот вопрос.
    opened = {r["endId"] for r in data["outcomes"] if r["status"] == "open"}
    phrases = {r["id"] for r in items if r["kind"] == "phrase"}
    answered = set()
    for row in data["outcomes"]:
        start = row["startId"]
        if start in phrases and start not in opened:
            raise ValueError("Нет ссылки на открытый вопрос.")
        if row["status"] == "shown" and start in opened:
            answered.add(start)
            row["answersId"] = start
            row["questionStartIds"] = [
                q["startId"]
                for q in data["outcomes"]
                if q["status"] == "open" and q["endId"] == start
            ]
    # unknown — локальная нехватка сведений, не самостоятельный вопрос.
    found = {r["startId"] for r in data["outcomes"] if r["endId"]}
    data["outcomes"] = [
        r
        for r in data["outcomes"]
        if not (r["status"] == "open" and r["endId"] in answered)
        and not (r["status"] == "unknown" and r["startId"] in found)
    ]
    for outcome in data["outcomes"]:
        end = outcome["endId"]
        outcome["availableMs"] = available[end] if end else max(available.values())
        outcome["prerequisiteIds"] = sorted(_closure({end}, parents) - {end})


# @requirement REQ-FACT-008
def prepare_selection(
    story: Dialogue,
    speech: Transcript,
    memory: Json,
    memory_id: str,
    server: Server,
    stop: Event,
    limits: _Budget,
    *,
    minutes: int | None = None,
    theme: str = "",
    include: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
    changes: dict[str, Json] | None = None,
    word_budget: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Json | None:
    """Вызывать внутри _Stages. Старая память без параметров остаётся без отбора."""
    _check(stop)
    if minutes is not None and (type(minutes) is not int or not 1 <= minutes <= 10):
        raise ValueError("Длительность пересказа от 1 до 10 минут.")
    goal: Json = {}
    if theme.strip():
        goal["theme"] = theme.strip()
    if minutes is not None:
        goal["minutes"] = minutes
    if word_budget is not None:
        goal["wordBudget"] = word_budget
    index = checked(memory, memory_id, story, speech)
    if index is None:
        if goal or include or exclude:
            raise ValueError("Для отбора нужна новая версия памяти.")
        return None
    digest = memory["storyDigest"]
    items = _items(memory, index)
    selectable = {r["id"] for r in items if r["kind"] != "phrase"}
    if (
        len({r["id"] for r in items}) != len(items)
        or not selectable.issuperset((*include, *exclude))
        or set(include) & set(exclude)
    ):
        raise ValueError("Чужие, неоднозначные или противоречивые ID отбора.")
    # Не тратим квадратичное число мостов на записи, которые не могут
    # участвовать ни в выборе, ни в одной допустимой связи варианта.
    candidates = items
    if changes is not None:
        candidates = [
            r
            for r in items
            if (r["kind"] != "mixed" or any(r["visualNote"].values()))
            and (r["kind"] != "phrase" or "вопрос" in str(r["sources"]).casefold())
        ]
    data = _extract(
        server, stop, limits, candidates, goal, index, changes or {}, progress
    )
    data["originalOutcomes"] = deepcopy(data["outcomes"])
    _resolve(data, items, set(include), set(exclude))
    _check(stop)
    if (
        checked(memory, memory_id, story, speech) is None
        or memory["storyDigest"] != digest
    ):
        raise ValueError("Изменилась версия истории.")
    return {"memoryId": memory_id, "storyDigest": digest, "goal": goal, **data}


def replay_selection(memory: Json, memory_id: str, saved: Json, options: Json) -> Json:
    """До _resolve восстанавливаем и вопросы, на которые ответил эпилог."""
    items = _items(memory, memory["story"])
    goal = {k: options[k] for k in ("theme", "minutes") if k in options}
    if "minutes" in goal:
        goal["wordBudget"] = goal["minutes"] * options["wordsPerMinute"]
    include, exclude = (set(options.get(k, [])) for k in ("includeIds", "excludeIds"))
    try:
        data: Json = {
            "outcomes": deepcopy(saved["originalOutcomes"]),
            **{
                name: [{key: row[key] for key in _FIELDS[name]} for row in saved[name]]
                for name in ("choices", "dependencies")
            },
        }
        _validate(data, items, [], goal)
        data["originalOutcomes"] = deepcopy(data["outcomes"])
        _resolve(data, items, include, exclude)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Неверные источники отбора.") from exc
    return {
        "memoryId": memory_id,
        "storyDigest": memory["storyDigest"],
        "goal": goal,
        **data,
    }
