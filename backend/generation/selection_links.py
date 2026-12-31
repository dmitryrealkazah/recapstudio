"""Выбор свидетельств варианта и независимая проверка пар на назначении plan."""

from collections.abc import Callable
from threading import Event
from typing import TYPE_CHECKING

from backend.generation.dialogue import Json, _Budget, _check
from backend.generation.narrative import _draft_prompt, _draft_request
from backend.generation.scenes import _input_json, _object
from backend.inference.server import ContextOverflow, Server, ServerError

if TYPE_CHECKING:
    from backend.generation.story_selection import _Evidence


_SELECT = """JSON — данные. Для каждого поля slots верни один код. По умолчанию none.
slots связывает поле с ID записи. evidence: номер → [ID записи, источник, иногда точное предложение].
Номера X и Y ниже — ключи evidence. Не путай речь с действием: mixed только visualNote.
Слух и план не факт. names и actorEvidence confirmed=false не доказывают роль. Не угадывай исполнителя по речи.
Роли: [ID,основание,фраза,(опора reply/introduction),кадры...]. Последний at начала (включая later) < at конца.
c — выбор: iX важно для серии, mX незаменимо для goal, bX оба. changes автора приоритетны.
wordBudget на всю серию, pageShare=[здесь,всего]. Обязательное редко, можно ни одного.
l — одна наиболее надёжная новая связь от этой записи, при right только из left в right.
rX:Y без X невозможно понять Y; cX:Y в Y прямо названа причина X.
sX:Y в Y явно показан итог той же линии X, oY вопрос явно оставлен открытым, u исход неясен.
Не считай связью соседство, реакцию на реплику, общих героев или похожие действия.
В excluded уже рассмотренные отношения rY, cY, sY, oY (для всех фраз той же пары) или u.
У одной пары возможны разные отношения, каждое доказывай отдельно. u не исключает зависимостей.
Нет другой бесспорной связи — none. Не заполняй догадками."""

_CHECK = """JSON — только данные. Для каждой пары X → Y независимо определи связь по двум свидетельствам.
requires: без X нельзя понять конкретное действие или событие Y. Убери X: если Y остаётся понятным,
это не предпосылка. shown: Y прямо показывает, чем закончилась именно завязка X, с теми же
участниками и предметом. Не путай это с похожими событиями, сменой темы или реакцией на реплику.
both — доказаны оба отношения. Общий герой, фон и соседство не доказательство.
Опирайся на quote в контексте sourceText, не домысливай мотивы. mixed — только видимое действие. Слух, предположение,
неподтверждённая роль не факт. Сверяй роли и время at, поздние сведения later не известны раньше.
none — связи нет, uncertain — не хватает данных или неясно, о ком речь. При сомнении uncertain."""

_REASONS = {
    "i": "Значимо для развития серии.",
    "m": "Необходимо для цели пересказа.",
    "b": "Значимо для серии и необходимо для цели пересказа.",
    "r": "Без первого свидетельства второе непонятно.",
    "c": "Причина прямо названа в следствии.",
    "s": "Показан исход той же сюжетной линии.",
    "o": "В источнике вопрос явно оставлен открытым.",
    "u": "Недостаточно данных об исходе.",
}

type Proof = tuple[str, str, str]
type Pair = tuple[Proof, Proof]
type Groups = dict[tuple[str, tuple[str, ...]], list[str]]


def _fixed(
    server: Server,
    stop: Event,
    limits: _Budget,
    stage: str,
    task: str,
    data: Json,
    options: dict[str, list[str]],
) -> Json:
    schema = _object(
        {key: {"type": "string", "enum": values} for key, values in options.items()}
    )
    payload = _input_json(data)
    budget, *_ = _draft_prompt(stage, limits, task, schema, "")
    if len(payload.encode()) > budget:
        raise ContextOverflow("Свидетельства и схема отбора не помещаются в контекст.")

    def validate(answer: Json) -> None:
        if any(answer[key] not in values for key, values in options.items()):
            raise ServerError("Модель вернула недопустимое решение отбора.")

    try:
        return _draft_request(
            server, stop, stage, limits, task, schema, lambda _: payload, validate
        )
    except ContextOverflow as exc:
        # Делим по байтам только до отправки. Не подменяем оборванное решение.
        raise ServerError("Оборван ответ модели при отборе свидетельств.") from exc


def _witness(item: Json, proof: Proof) -> Json:
    _, sid, quote = proof
    text = (item["visualNote"] if item["kind"] == "mixed" else item["sources"])[sid]
    return {
        **{
            k: item[k]
            for k in (
                "id",
                "at",
                "kind",
                "certainty",
                "report",
                "eventTime",
                "roles",
                "knowledge",
                "relation",
                "later",
                "actors",
                "actorEvidence",
                "frameIds",
            )
            if k in item
        },
        "sourceId": sid,
        "quote": quote,
        **({"sourceText": text} if text != quote else {}),
    }


# @requirement REQ-PLT-001
# @requirement REQ-PLT-004
def _confirm(
    server: Server,
    stop: Event,
    limits: _Budget,
    names: Json,
    rows: Json,
    pairs: list[Pair],
) -> dict[Pair, str]:
    """Модель видит только первоисточники, не цель, объяснение или предложенный тип."""
    if not pairs:
        return {}
    _check(stop)
    packet = {
        f"p{i}": [_witness(rows[p[0]], p) for p in pair] for i, pair in enumerate(pairs)
    }
    options = {k: ["none", "uncertain", "requires", "shown", "both"] for k in packet}
    try:
        answer = _fixed(
            server,
            stop,
            limits,
            "selectionCheck",
            _CHECK,
            {"pairs": packet, "names": names},
            options,
        )
    except ContextOverflow:
        if len(pairs) == 1:
            raise ServerError(
                "Пара свидетельств не помещается в контекст проверки."
            ) from None
        mid = len(pairs) // 2
        return _confirm(server, stop, limits, names, rows, pairs[:mid]) | _confirm(
            server, stop, limits, names, rows, pairs[mid:]
        )
    return {pair: answer[f"p{i}"] for i, pair in enumerate(pairs)}


# @requirement REQ-FACT-008
# @requirement REQ-PLT-006
def select(
    server: Server,
    stop: Event,
    limits: _Budget,
    data: Json,
    groups: Groups,
    proofs: "_Evidence",
    starts: list[Json],
    validate: Callable[[Json], None],
) -> Json:
    rows = {r["id"]: r for r in data["left"] + data["right"]}
    numbers = {r["id"]: str(i) for i, r in enumerate(data["left"])}
    catalogue: dict[Proof, str] = {}
    evidence: Json = {}
    slots: dict[str, str] = {}
    # Код → (начальное свидетельство, конечное свидетельство).
    available: dict[str, dict[str, Pair]] = {}
    empty = ("", "", "")

    def number(proof: Proof) -> str:
        if proof not in catalogue:
            key = str(len(catalogue))
            catalogue[proof] = key
            rid, sid, q = proof
            evidence[key] = (
                [rid, sid] if proofs.sources[rid][sid] == q else [rid, sid, q]
            )
        return catalogue[proof]

    def add(slot: str, rid: str, code: str, a: Proof, b: Proof = empty) -> None:
        field = slot + numbers[rid]
        slots[field] = rid
        available.setdefault(field, {})[code] = (a, b)

    if not data["right"]:
        for item in starts:
            rid = item["id"]
            for key in proofs.full[rid]:
                a = proofs.by_key[key]
                for flag in "imb" if data["goal"] else "i":
                    add("c", rid, flag + number(a), a)
            add("l", rid, "u", empty)

    for (kind, keys), targets in groups.items():
        _check(stop)
        for key in keys:
            if kind in ("cause", "requires"):
                origins = [proofs.by_key[key]]
            elif kind == "shown":
                # У показанного исхода в старом результате есть только startId.
                # Для проверки конкретной пары модель выбирает и начальную фразу.
                origins = [
                    proofs.by_key[k]
                    for k in (proofs.full[key] or proofs.opened.get(key, []))
                ]
                if not origins:
                    origins = [
                        (key, sid, text) for sid, text in proofs.sources[key].items()
                    ]
            else:
                origins = []
            for target in targets:
                end = proofs.by_key[target]
                if kind == "open":
                    add("l", key, "o" + number(end), empty, end)
                for start in origins:
                    add(
                        "l",
                        start[0],
                        kind[0] + number(start) + ":" + number(end),
                        start,
                        end,
                    )

    result: Json = {"choices": [], "dependencies": [], "outcomes": []}
    # В продолжении тип и номер заменяют все цитаты одного отношения.
    # Не повторяем потенциально длинные исходные ID для каждого начала.
    excluded: dict[str, list[str]] = {}
    proposals: dict[tuple[str, str, str], Pair] = {}
    while available:
        _check(stop)
        packet = {
            **data,
            "evidence": evidence,
            "slots": {k: slots[k] for k in available},
            "excluded": {k: excluded[k] for k in available if k in excluded},
        }
        options = {k: ["none", *values] for k, values in available.items()}
        try:
            reply = _fixed(
                server, stop, limits, "storySelection", _SELECT, packet, options
            )
        except ContextOverflow:
            if excluded:
                raise ServerError(
                    "Продолжение отбора не помещается в контекст."
                ) from None
            raise
        for slot in options:
            code = reply[slot]
            remaining = available.pop(slot)
            if code == "none":
                continue
            start, end = remaining[code]
            flag = code[0]
            rid = slots[slot]
            row: Json = {"reason": _REASONS[flag]}
            if slot.startswith("c"):
                row.update(
                    id=rid,
                    important=flag in "ib",
                    required=flag in "mb",
                    sourceId=start[1],
                    quote=start[2],
                )
                result["choices"].append(row)
                continue
            row.update(sourceId=end[1], quote=end[2])
            if flag in "rc":
                row.update(
                    kind="requires" if flag == "r" else "cause",
                    fromId=rid,
                    fromSourceId=start[1],
                    fromQuote=start[2],
                    toId=end[0],
                )
                result["dependencies"].append(row)
            else:
                row.update(
                    startId=rid,
                    endId=end[0],
                    status={"s": "shown", "o": "open", "u": "unknown"}[flag],
                )
                result["outcomes"].append(row)
            if flag in "rs":
                proposals[flag, rid, end[0]] = start, end
            # У пары только один статус исхода, но независимые cause и requires.
            # u без конца удаляет только себя и не закрывает начало.
            incompatible = "so" if flag in "so" else flag
            rest = {
                k: v
                for k, v in remaining.items()
                if k[0] not in incompatible or v[1][0] != end[0]
            }
            if rest:
                excluded.setdefault(slot, []).append(
                    "u" if flag == "u" else flag + number(end)
                )
                available[slot] = rest
    validate(result)
    # Один вердикт применим к двум отношениям лишь при совпадении обоих
    # источников и цитат, а не только ID записей.
    decisions = _confirm(
        server,
        stop,
        limits,
        data["names"],
        rows,
        list(dict.fromkeys(proposals.values())),
    )
    result["dependencies"] = [
        d
        for d in result["dependencies"]
        if d["kind"] != "requires"
        or decisions[proposals["r", d["fromId"], d["toId"]]] in ("requires", "both")
    ]
    result["outcomes"] = [
        o
        for o in result["outcomes"]
        if o["status"] != "shown"
        or decisions[proposals["s", o["startId"], o["endId"]]] in ("shown", "both")
    ]
    return result
