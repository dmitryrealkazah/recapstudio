"""Одно высказывание о связи — одно свидетельство, не итоговая истина о паре."""

import re

from backend.generation.dialogue import Json
from backend.generation.fact_roles import PEOPLE, Sources

_KIN = r"отец|мать|брат|сестра|сын|дочь|муж|жена"
_BODY = rf"(?P<who>[а-яё]+)\s+(?:[—–-]\s+)?(?P<no>не\s+)?(?P<kin>{_KIN})\s+(?P<target>[а-яё]+)"
_MENTION = re.compile(r"\b" + _BODY + r"\b", re.IGNORECASE)
_SOURCE = re.compile(
    r"\s*(?:(?:теперь\s+)?я\s+(?:(?P<still>вс[её]\s+ещ[её]|по-прежнему)\s+)?"
    r"(?P<verb>подозреваю|заподозрила?|верю|считаю|знаю|узнала?|поняла?)\s*,?\s+что\s+)?"
    + _BODY
    + r"[.!]?\s*",
    re.IGNORECASE,
)
_CLAIM = re.compile(
    r"\s*(?:(?:теперь\s+)?(?P<holder>[а-яё]+)\s+(?:(?P<still>вс[её]\s+ещ[её]|по-прежнему)\s+)?"
    r"(?P<verb>подозревает|подозревала?|заподозрила?|верит|верила?|считает|считала?|"
    r"знает|знала?|узнала?|поняла?|признал(?:а|ся|ась)?|отрицает|отрицала?)\s*,?\s+что\s+)?"
    + _BODY
    + r"[.!]?\s*",
    re.IGNORECASE,
)


def _status(statement: re.Match[str]) -> str:
    verb = (statement["verb"] or "").casefold()
    if "подозр" in verb:
        return "suspicion"
    if verb.startswith(("вер", "счит")):
        return "belief"
    if verb.startswith("призн"):
        return "admission"
    if verb.startswith("отриц"):
        return "denial"
    if verb:
        return "knowledge"
    if statement["no"]:
        return "denial"
    return "admission" if statement["who"].casefold() == "я" else "report"


def _name(value: str) -> str:
    return value.casefold().replace("ё", "е")


def _position(status: str, holder: str, end: int) -> Json:
    mental = holder and status in ("knowledge", "suspicion", "belief")
    certainty = {"suspicion": "uncertain", "admission": "admission"}
    return {
        "kind": status if mental else "uncertain",
        "knownBy": ["я"] if mental else [],
        "knowledge": [
            {"person": "я", "characterId": holder, "kind": status, "sinceMs": end}
        ]
        if mental
        else [],
        "certainty": certainty.get(status, "reported"),
    }


def _target(links: Sources, value: str) -> str:
    """Только однозначный родительный падеж, не произвольное совпадение основ."""
    word = _name(value)
    candidates = set(links.aliases.get(word, ()))
    if word.endswith("а"):
        candidates.update(links.aliases.get(word[:-1], ()))
    if word.endswith("я"):
        for ending in ("й", "ь"):
            candidates.update(links.aliases.get(word[:-1] + ending, ()))
    if len(candidates) != 1:
        return ""
    gid = candidates.pop()
    name = _name(links.names[gid])
    if not re.fullmatch("[а-я]{2,}", name):
        return ""
    if name.endswith("а"):
        form = name[:-1] + ("и" if name[-2] in "гкхжчшщ" else "ы")
    elif name.endswith(("я", "й", "ь")):
        form = name[:-1] + ("и" if name.endswith("я") else "я")
    else:
        form = name + "а"
    return gid if word == form else ""


# @requirement REQ-FACT-001
def relation_fact(links: Sources, key: str) -> Json | None:
    segment = links.segments[key]
    text = segment["text"]
    statement = _SOURCE.fullmatch(text)
    mention = statement or _MENTION.search(text)
    if not mention:
        return None
    who, target = mention["who"], mention["target"]
    # «Мой отец болен» и «Его мать пришла» — не утверждения о родстве.
    if _name(who) in (
        "мой",
        "моя",
        "его",
        "ее",
        "наш",
        "наша",
        "их",
        "твой",
        "твоя",
        "ваш",
        "ваша",
    ):
        return None
    self_report = _name(who) == "я"
    dest = _target(links, target)
    # В «Сегодня отец пришёл» третье слово — глагол, а не имя.
    # Совпадение формы всей строки само по себе этого не исключает.
    if not dest and not target.istitle():
        return None
    roles = dict.fromkeys((*PEOPLE, "action", "state"), "")
    if statement:
        roles["state"] = (
            ("не " if statement["no"] else "") + statement["kin"] + " " + target
        )
    fact: Json = {
        "text": text,
        "kind": "uncertain",
        "important": False,
        "roles": roles,
        "knownBy": [],
        "segmentIds": [key],
        "eventIds": list(links.events.get(key, [])),
        "startMs": segment["startMs"],
        "endMs": segment["endMs"],
    }
    links.bind(
        fact,
        {
            **dict.fromkeys(PEOPLE, ""),
            "speaker": key,
            "time": "",
            "certainty": "uncertain",
        },
    )
    # Вопрос, чужая цитата, отрицание знания или дополнительная оговорка:
    # сохраняем фразу, но не её предположительный разбор моделью.
    if not statement:
        return fact
    speaker = fact["participants"]["speaker"]
    holder = speaker["characterId"] if speaker["basis"] == "direct" else ""
    source = holder if self_report else links.named(who)
    if (
        not source
        or not dest
        or source == dest
        or (not self_report and _name(links.names[source]) != _name(who))
    ):
        return fact
    status = _status(statement)
    fact["relationTarget"] = {
        "characterId": dest,
        "basis": "phrase",
        "segmentId": key,
        "quote": target,
    }
    fact["relation"] = {
        "fromId": source,
        "toId": dest,
        "predicate": statement["kin"].casefold(),
        "negated": bool(statement["no"]),
        "status": status,
        "holderId": holder,
    }
    roles["subject"] = who
    fact["participants"]["subject"] = {
        **(
            speaker
            if self_report
            else {"characterId": source, "basis": "phrase", "segmentId": key}
        ),
        "quote": who,
    }
    if holder:
        # Служит только локальному сравнению пересказа, не входит в запрос модели.
        name = links.names[holder]
        if name and links.named(name) == holder:
            fact["holderName"] = name
    fact.update(_position(status, holder, fact["endMs"]))
    return fact


def check_relation(fact: Json, text: str) -> None:
    link = fact["relation"]
    statement = _SOURCE.fullmatch(text)
    speaker = fact["participants"]["speaker"]
    holder = speaker["characterId"] if speaker["basis"] == "direct" else ""
    subject = fact["participants"]["subject"]
    status = link["status"]
    position = _position(status, holder, fact["endMs"])
    if (
        not statement
        or fact["text"] != text
        or len(fact["segmentIds"]) != 1
        or link["predicate"] != statement["kin"].casefold()
        or link["negated"] is not bool(statement["no"])
        or status != _status(statement)
        or fact["revealedMs"] != fact["endMs"]
        or any(fact[k] != value for k, value in position.items())
        or link["holderId"] != holder
        or not link["fromId"]
        or not link["toId"]
        or link["fromId"] == link["toId"]
        or fact.get("relationTarget")
        != {
            "characterId": link["toId"],
            "basis": "phrase",
            "segmentId": fact["segmentIds"][0],
            "quote": statement["target"],
        }
        or subject["characterId"] != link["fromId"]
        or subject["quote"] != statement["who"]
        or (_name(statement["who"]) == "я" and holder != link["fromId"])
    ):
        raise ValueError("Связь не соответствует исходной фразе.")


def current_positions(pool: list[Json]) -> None:
    """Помечаем только внутри среза проверки. Одновременные реплики не упорядочиваем."""
    latest: dict[tuple[str, ...], Json] = {}
    for fact in pool:
        link = fact.get("relation")
        if not link or not link["holderId"]:
            continue
        key = tuple(link[k] for k in ("fromId", "predicate", "toId", "holderId"))
        prior = latest.get(key)
        if prior:
            prior["current"] = False
        fact["current"] = not prior or fact["availableMs"] > prior["availableMs"]
        latest[key] = fact


# @requirement REQ-FACT-002
def matches_relation(claim: Json, fact: Json, *, same_episode: bool = True) -> bool:
    """Сверяем всё предложение: извлечение могло потерять отрицание или «подозревает»."""
    link = fact["relation"]
    source = _SOURCE.fullmatch(fact["text"])
    row = _CLAIM.fullmatch(claim["claim"])
    if not source or not row or not row["holder"] or not link["holderId"]:
        return False
    # «Верю» не указывает, что герой верил и раньше.
    if row["still"] and not source["still"]:
        return False
    status = link["status"]
    # «Узнал» — переход именно здесь. «Знает» допускает прежнюю опору,
    # пока тот же человек не выразил другую позицию по той же связи.
    verb = row["verb"].casefold()
    transition = ("узнал", "понял", "заподозрил")
    if verb.startswith(transition) and not (source["verb"] or "").casefold().startswith(
        transition
    ):
        return False
    standing = verb in ("знает", "верит", "считает", "подозревает")
    if not same_episode and not standing:
        return False
    if standing and not fact.get("current", True):
        return False
    holder = _name(fact.get("holderName", ""))
    who = holder if _name(source["who"]) == "я" else _name(source["who"])
    roles = claim["roles"]
    return (
        _CLAIM.fullmatch(claim.get("text", "")) is not None
        and _name(claim["claim"]).strip(" .!") == _name(claim["text"]).strip(" .!")
        and not claim.get("fragmentProblem")
        and status == _status(row)
        and claim["kind"] == ("fact" if status in ("admission", "denial") else status)
        and _name(row["holder"]) == holder
        and all(not roles[k] or _name(roles[k]) == holder for k in ("actor", "speaker"))
        and not roles["addressee"]
        and _name(row["who"]) == who
        and _name(row["target"]) == _name(source["target"])
        and row["kin"].casefold() == link["predicate"]
        and (bool(row["no"]) ^ (status == "denial")) == link["negated"]
    )
