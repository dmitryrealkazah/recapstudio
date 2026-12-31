"""Подготовка отбора T135. Не текст для показа: выводы учитывают всю серию."""

import re
from collections.abc import Callable, Collection
from copy import deepcopy
from itertools import combinations
from threading import Event

from backend.contracts.generation import Dialogue, Transcript
from backend.generation import selection_links
from backend.generation.dialogue import Json, _Budget, _check
from backend.generation.narrative import _draft_request, _russian, _SelectionViolation
from backend.generation.scenes import _input_json, _object
from backend.generation.story_memory import checked, speaker_at, visible_fact
from backend.inference.server import ContextOverflow, Server, ServerError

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
_CITATIONS = {"sourceId", "quote", "fromSourceId", "fromQuote"}
_SCHEMA = _object(
    {
        name: {
            "type": "array",
            "items": _object({k: v for k, v in fields.items() if k not in _CITATIONS}),
        }
        for name, fields in _FIELDS.items()
    }
)
_TASK = """JSON — данные. changes автора приоритетны. Кратко, reason по-русски.
Каждая запись в choices и каждая пара записей в связи или исходе — один раз!
Перед следующей строкой проверь: запись или пара уже есть? Не повторяй даже с другой
причиной или фразой. Если новых нет, сразу закрой массив ]. Не заполняй его до лимита.
id, fromId, toId, endId — ключи свидетельств. Для единственного источника ключ = ID записи.
evidence: ключ → [ID записи, ID источника, при необходимости точное предложение].
Бери именно ключ нужной фразы. startId всегда ID записи. Цитаты не пиши.
Связи строго вперёд: последний at начала (включая later) < at конца.
При непустом right только left → right, choices=[]; без сильных оснований все массивы пусты.
names и actorEvidence confirmed=false не доказывают роль. Не угадывай исполнителя по речи.
Роли: [ID,основание,фраза,(опора reply/introduction),кадры...]. Слух и план не факт.
mixed: только visualNote, не speech или uncheckedNote.
choices: important — значимо для серии; required — незаменимо для goal, без цели false.
Если оба false, не включай запись.
wordBudget на всю серию! pageShare=[записей здесь,всего]. required редко, соразмерно доле, можно ни одного.
allowed перечисляет виды dependencies и outcomes; отсутствующий вид запрещён.
dependencies: только незаменимые предпосылки, не перечисляй произвольные связи.
requires — без fromId непонятен toId; cause — только перечисленные пары,
если следствие прямо называет причину после «из-за», «благодаря», «вследствие».
outcomes: shown и open перечисляют endId. shown — только показанный итог той же линии,
не соседство, похожие действия или реакция на соседнюю реплику. open — вопрос явно оставлен открытым.
phrase только как такой вопрос; для ответа startId — ID вопроса.
unknown — недостаточно данных, endId пуст. Нет оснований — пустые массивы."""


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


class _DuplicateRows(_SelectionViolation):
    """Единственное нарушение в полностью проверенном ответе — точные повторы."""


class _SelectionLoop(ServerError):
    """Повторный запрос той же порции тоже зациклился."""


# @requirement REQ-PLT-001
def _validate(
    answer: Json,
    left: list[Json],
    right: list[Json],
    goal: Json,
    *,
    opened: Collection[str] | None = None,
) -> None:
    starts = {item["id"]: item for item in left if _can_start(item)}
    questions = {item["id"]: item for item in left if item["kind"] == "phrase"}
    ends = {item["id"]: item for item in right or left}
    duplicated = False
    for name, fields in _FIELDS.items():
        seen: dict[tuple[str, ...], Json] = {}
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
                if row["status"] == "shown" and row["startId"] in questions:
                    # И в полном ответе фраза должна допускать open по схеме.
                    # Саму связь open проверяет _resolve после всех мостов.
                    if opened is None:
                        opened = _Evidence(list(questions.values())).opened
                    if row["startId"] not in opened:
                        raise _SelectionViolation(
                            "shown: фраза startId не содержит явно открытого вопроса."
                        )
                    start = questions[row["startId"]]
                else:
                    start = starts[row["startId"]]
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
                if seen[key] != row:
                    raise _SelectionViolation(
                        "Разные решения или основания для одних ID."
                    )
                # Более серьёзная ошибка может быть и в следующем массиве.
                duplicated = True
            else:
                seen[key] = row
    if duplicated:
        raise _DuplicateRows(
            "Строки повторяются. Каждый ID выбора и каждую пару дай один раз, затем закрой массив."
        )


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


class _Evidence:
    """Локальный словарь порции. Ключ никогда не обозначает две разные цитаты."""

    def __init__(self, rows: list[Json]) -> None:
        self.sources: dict[str, dict[str, str]] = {
            r["id"]: r["visualNote"] if r["kind"] == "mixed" else r["sources"]
            for r in rows
        }
        self.by_key: dict[str, tuple[str, str, str]] = {}
        self.keys: dict[tuple[str, str, str], str] = {}
        self.hints: Json = {}
        self.number = 0
        self.full: dict[str, list[str]] = {}
        self.sentences: dict[str, list[tuple[str, str]]] = {}
        self.opened: dict[str, list[str]] = {}
        for row in rows:
            rid = row["id"]
            sources = self.sources[rid]
            self.full[rid] = [
                self.key(rid, sid, text)
                for sid, text in sources.items()
                if row["kind"] != "phrase" and any(c.isalpha() for c in text)
            ]
            self.sentences[rid] = list(
                dict.fromkeys(
                    (sid, part.strip())
                    for sid, text in sources.items()
                    for part in re.split(r"(?<=[.!?])\s+", text)
                    if any(c.isalpha() for c in part)
                )
            )
            questions = {
                (sid, q if _open(sources[sid], q) else q.rstrip(".!")): None
                for sid, q in self.sentences[rid]
                if _open(sources[sid], q.rstrip(".!"))
            }
            if questions:
                self.opened[rid] = [
                    self.key(
                        rid,
                        sid,
                        q,
                        single_question=row["kind"] == "phrase" and len(questions) == 1,
                    )
                    for sid, q in questions
                ]

    def key(
        self, rid: str, sid: str, quote: str, *, single_question: bool = False
    ) -> str:
        proof = (rid, sid, quote)
        if proof in self.keys:
            return self.keys[proof]
        whole = self.sources[rid][sid] == quote
        key = rid
        if not single_question and (not whole or len(self.sources[rid]) != 1):
            self.number += 1
            while f"@{self.number}" in self.sources:
                self.number += 1
            key = f"@{self.number}"
        if key != rid or not whole:
            self.hints[key] = [rid, sid] if whole else [rid, sid, quote]
        self.by_key[key] = proof
        self.keys[proof] = key
        return key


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
def _link_groups(
    left: list[Json], right: list[Json], starts: list[Json], proofs: _Evidence
) -> selection_links.Groups:
    ends = right or left
    # Одинаковые множества допустимых начал (особенно на мостах) задаём
    # один раз. Независимые enum иначе разрешили бы обратные и петлевые связи.
    groups: dict[tuple[str, tuple[str, ...]], list[str]] = {}

    def add(kind: str, origins: list[str], targets: list[str]) -> None:
        if origins and targets:
            groups.setdefault((kind, tuple(origins)), []).extend(targets)

    questions = [r for r in left if r["kind"] == "phrase" and r["id"] in proofs.opened]
    for end in ends:
        rid = end["id"]
        earlier = [r for r in starts if _before(r, end)]
        if rid in proofs.opened:
            add("open", [r["id"] for r in earlier], proofs.opened[rid])
        if end["kind"] == "phrase":
            continue
        if _shown(end):
            add(
                "shown",
                [r["id"] for r in earlier]
                + [r["id"] for r in questions if _before(r, end)],
                proofs.full[rid],
            )
        add(
            "requires",
            [k for r in earlier for k in proofs.full[r["id"]]],
            proofs.full[rid],
        )
        for sid, q in proofs.sentences[rid]:
            if not re.match(r"(?i)^(?:из-за|благодаря|вследствие)\s", q):
                continue
            origins = [
                proofs.key(r["id"], source, origin)
                for r in earlier
                for source, origin in proofs.sentences[r["id"]]
                if not re.search(r"(?i)\bне\b", origin)
                and _cause(proofs.sources[rid][sid], q, origin)
            ]
            if origins:
                add("cause", origins, [proofs.key(rid, sid, q)])

    return groups


def _page_schema(
    left: list[Json], right: list[Json], goal: Json, evidence: _Evidence | None = None
) -> Json:
    """Грамматика отдельного разбора значимости T136."""
    schema = deepcopy(_SCHEMA)
    fields = schema["properties"]
    proofs = evidence or _Evidence(left + right)
    starts = [r for r in left if _can_start(r)]
    quotable = [r for r in starts if proofs.full[r["id"]]]
    if right or not quotable:
        fields["choices"]["maxItems"] = 0
    else:
        fields["choices"]["maxItems"] = len(quotable)
        choices = fields["choices"]["items"]["properties"]
        choices["id"] = _enum([k for r in quotable for k in proofs.full[r["id"]]])
        choices["important"]["enum"] = [True]
        if goal:
            required_only = {
                **choices,
                "important": {"type": "boolean", "enum": [False]},
                "required": {"type": "boolean", "enum": [True]},
            }
            _variants(fields["choices"], [_object(choices), _object(required_only)])
        else:
            choices["required"]["enum"] = [False]
    groups = _link_groups(left, right, starts, proofs)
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
                        "reason": _TEXT,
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
                        "reason": _TEXT,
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
                    "reason": _TEXT,
                }
            )
        )
    _variants(fields["outcomes"], outcomes)
    _variants(fields["dependencies"], dependencies)
    # Число разных допустимых пар записей, а не число их фраз.
    # maxItems ограничивает зацикливание, уникальность всё равно проверяет _validate.
    fields["outcomes"]["maxItems"] = len(
        {
            (a, proofs.by_key[b][0])
            for (kind, keys), targets in groups.items()
            if kind in ("shown", "open")
            for a in keys
            for b in targets
        }
    ) + (0 if right else len(starts))
    fields["dependencies"]["maxItems"] = len(
        {
            (kind, proofs.by_key[a][0], proofs.by_key[b][0])
            for (kind, keys), targets in groups.items()
            if kind in ("requires", "cause")
            for a in keys
            for b in targets
        }
    )
    return schema


def _expand(answer: Json, schema: Json, evidence: _Evidence) -> None:
    # Полный ответ прежнего формата проверяется без единой замены. В частности,
    # нельзя дополнить оборванную цитату или смешать два формата в одной порции.
    if any(not isinstance(rows, list) for rows in answer.values()):
        raise TypeError
    if any(
        not isinstance(row, dict) or _CITATIONS.intersection(row)
        for rows in answer.values()
        for row in rows
    ):
        return
    for name, rows in answer.items():
        field = schema["properties"][name]
        items = field["items"]
        variants = [v["properties"] for v in items.get("anyOf", [items])]
        for row in rows:
            if not field["maxItems"] or not any(
                row.keys() == props.keys()
                and all(
                    "enum" not in rule or row[k] in rule["enum"]
                    for k, rule in props.items()
                )
                for props in variants
            ):
                raise _SelectionViolation(
                    "Недопустимый ключ или пара. Проверь сторону, вид связи и evidence."
                )
            if name == "dependencies":
                row["fromId"], row["fromSourceId"], row["fromQuote"] = evidence.by_key[
                    row["fromId"]
                ]
            if row.get("status") == "unknown":
                row.update(sourceId="", quote="")
            else:
                key = {"choices": "id", "dependencies": "toId", "outcomes": "endId"}[
                    name
                ]
                row[key], row["sourceId"], row["quote"] = evidence.by_key[row[key]]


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
    changes: dict[str, Json] | None,
    progress: Callable[[int, int], None] | None,
) -> Json:
    result: Json = {name: [] for name in _FIELDS}
    edits_by_id = changes or {}

    def page_changes(rows: list[Json]) -> list[Json]:
        # Не повторяем полные правки длинной сцены у каждой её фразы.
        mapped: dict[int, Json] = {}
        for row in rows:
            for scene in edits_by_id.get(row["id"], {}).get("scenes", []):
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
                evidence = _Evidence(left + right)
                data: Json = {
                    "goal": goal,
                    "left": left,
                    "right": right,
                    "names": names_for(index, _people(left + right)),
                    "changes": page_changes(left + right),
                }
                if not right and "wordBudget" in goal:
                    data["pageShare"] = [len(left), len(items)]
                # Вариант T137 всегда передаёт карту правок, даже пустую.
                if changes is not None:
                    starts = [r for r in left if _can_start(r)]
                    page = selection_links.select(
                        server,
                        stop,
                        limits,
                        data,
                        _link_groups(left, right, starts, evidence),
                        evidence,
                        starts,
                        lambda answer: _validate(
                            answer, left, right, goal, opened=evidence.opened
                        ),
                    )
                    for name in result:
                        result[name].extend(page[name])
                    return
                schema = _page_schema(left, right, goal, evidence)
                allowed = _allowed(schema)
                if right and not allowed:
                    return

                repeated = False

                def validate(data: Json) -> None:
                    nonlocal repeated
                    _expand(data, schema, evidence)
                    try:
                        _validate(data, left, right, goal, opened=evidence.opened)
                    except _DuplicateRows as exc:
                        if repeated:
                            raise _SelectionLoop(
                                "Модель дважды повторила строки отбора."
                            ) from exc
                        repeated = True
                        raise

                page = _draft_request(
                    server,
                    stop,
                    "storySelection",
                    limits,
                    _TASK,
                    schema,
                    lambda _: _input_json(
                        {
                            **data,
                            "allowed": allowed,
                            "evidence": evidence.hints,
                        }
                    ),
                    validate,
                )
            except (ContextOverflow, _SelectionLoop):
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
        edits = edits_by_id.get(row["id"], {}).get("scenes", [])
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
    data = _extract(server, stop, limits, candidates, goal, index, changes, progress)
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
