"""Оценка уже разобранного утверждения. Номеров и вердикта модели здесь нет."""

import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import pairwise

from backend.generation.dialogue import Json
from backend.generation.fact_draft import _LABELS
from backend.generation.fact_roles import PEOPLE
from backend.generation.facts import _addressed, _known, _norm, differences
from backend.generation.relations import matches_relation

ROLES = {
    "speaker": "говорящий",
    "addressee": "адресат",
    "actor": "исполнитель",
    "subject": "предмет",
    "action": "действие",
    "state": "состояние",
}


def established(fact: Json) -> bool:
    return bool(
        fact["kind"] == "fact" and fact.get("certainty", "confirmed") == "confirmed"
    )


def literal_key(text: str) -> str:
    """Вопросительный знак и слова отрицания остаются частью утверждения."""
    return " ".join(text.casefold().replace("ё", "е").split()).rstrip(".!…,;: ")


def _recipient_case(a: str, b: str, text: str, fact: Json) -> bool:
    # Только при дословном совпадении: в одной роли именительный,
    # в другой — винительный из самого сообщения. Не ищем имена по основе.
    people = fact.get("participants", {})
    recipient = people.get("addressee", {})
    if recipient.get("characterId") and any(
        p.get("characterId") == recipient["characterId"]
        for role, p in people.items()
        if role != "addressee"
    ):
        return False
    if recipient.get("quote") and _norm(recipient["quote"]) not in (a, b):
        return False
    words = text.split()
    for name, form in ((a, b), (b, a)):
        if (
            not re.fullmatch("[а-я]{3,}", name)
            or name in words
            or words.count(form) != 1
        ):
            continue
        if name.endswith(("а", "я")):
            return form == name[:-1] + ("у" if name.endswith("а") else "ю")
        if name.endswith(("й", "ь")):
            return form == name[:-1] + "я"
        return bool(re.search("[бвгджзклмнпрстфхцчшщ]$", name)) and form == name + "а"
    return False


def _values(row: Json) -> dict[str, str]:
    return {k: _norm(row["roles"].get(k) or "") for k in ROLES}


def _pair(fact: Json, claim: Json) -> tuple[dict[str, str], dict[str, str]]:
    a, b = _values(fact), _values(claim)
    # Не достраиваем недостающие роли по соседним. Убираем лишь лишнюю
    # копию из разбора пересказа, если у неё нет одноимённой роли в памяти.
    for role, original in (
        ("subject", "addressee"),
        ("actor", "speaker"),
        ("speaker", "actor"),
    ):
        if not a[role] and a[original] and b[role] == b[original]:
            b[role] = ""
    return a, b


_PREPOSITIONS = {
    "из",
    "в",
    "во",
    "на",
    "с",
    "со",
    "от",
    "до",
    "к",
    "у",
    "за",
    "для",
    "о",
    "об",
    "обо",
    "про",
    "через",
    "после",
    "перед",
}


def _bindings(words: list[str]) -> Counter[tuple[str, str]]:
    # Перестановка целых оборотов безобидна, обмен их объектами — нет.
    return Counter(
        (prep, obj) for prep, obj in pairwise(words) if prep in _PREPOSITIONS
    )


def _keeps_groups(source: list[str], text: list[str]) -> bool:
    # При переносе «в город Баку» недостаточно оставить рядом «в город».
    # Если граница оборота неясна, не подтверждаем перестановку по набору слов.
    starts = [i for i, word in enumerate(source) if word in _PREPOSITIONS]
    for start, end in pairwise([*starts, len(source)]):
        group = source[start:end]
        if group[0] in text and not any(
            text[i : i + len(group)] == group
            for i, word in enumerate(text)
            if word == group[0]
        ):
            return False
    return True


def _supported_words(claim: Json, fact: Json) -> bool:
    # Совпадения заполненных ролей недостаточно: при разборе могли пропасть
    # тема предупреждения, время, причина или ещё один предмет.
    def words(text: str) -> list[str]:
        return ["позже" if w == "потом" else w for w in _norm(text).split()]

    text = words(claim.get("claim", ""))
    source = words(fact.get("text", ""))
    return (
        bool(text)
        and Counter(text) <= Counter(source)
        and _bindings(text) <= _bindings(source)
        and _keeps_groups(source, text)
    )


def _circumstances(text: str, roles: dict[str, str]) -> Counter[str]:
    # Из сравнения обстоятельств исключаем только уже сопоставленные роли,
    # отрицание и различие рода прошедшего времени («сказал»/«сказала»).
    names = {word for k in PEOPLE for word in roles[k].split()}
    state = roles["state"].split()
    return Counter(
        word[:-1] if word.endswith("ла") else word
        for word in _norm(text).split()
        if word != "не"
        and word not in state
        and not any(_addressed(name, word) for name in names)
    )


def _mention_scope(claim: Json, fact: Json) -> bool:
    if in_episode(claim, fact):
        return True
    # Только для упоминания, не для подтверждения. Соседняя сцена того же
    # абзаца допустима при двойной ссылке из абзаца и выбранного блока.
    return (
        "throughMs" in claim
        and "blockIds" in claim
        and fact["id"] in claim.get("factIds", [])
        and any(fact["id"] in ids for ids in claim.get("scopeFacts", {}).values())
        and max(fact["endMs"], fact.get("revealedMs", 0), fact.get("availableMs", 0))
        <= claim["throughMs"]
    )


def _quote_size(claim: Json, fact: Json) -> int:
    if fact["kind"] != "uncertain" or not _mention_scope(claim, fact):
        return 0
    if "?" in claim.get("claim", "") or "?" in fact.get("text", ""):
        return 0
    text = _norm(claim.get("claim", "")).split()
    source = _norm(fact.get("text", "")).split()
    if len(text) < 2:
        return 0
    a, b = _values(fact), _values(claim)
    if any(a[k] and b[k] and a[k] != b[k] for k in ("speaker", "actor", "addressee")):
        return 0
    match = SequenceMatcher(None, text, source, autojunk=False).find_longest_match()
    if ("не" in source[: match.b]) != ("не" in text[: match.a]):
        return 0
    if match.size == len(text):
        return match.size
    # Общий хвост без действующего лица («…закрыла все окна в доме»)
    # не отличает одно сообщение от другого. Ищем самостоятельную фразу.
    if match.size < 4:
        return 0
    leads = set()
    for raw, index in ((claim["claim"], match.a), (fact["text"], match.b)):
        words = list(re.finditer(r"\w+", raw))
        end = index + match.size
        if end < len(words) and not re.search(
            r"[.!?;…]", raw[words[end - 1].end() : words[end].start()]
        ):
            return 0
        if index:
            previous = {_norm(w.group()) for w in words[max(0, index - 2) : index]}
            if not words[index].group()[0].isupper() and (
                words[index - 1].group()[0].isupper()
                or previous.isdisjoint({"что", "будто", "якобы"})
            ):
                return 0
            lead = words[0].group()
            if lead[0].isupper() and _norm(lead) not in {
                "он",
                "она",
                "они",
                "я",
                "мы",
                "возможно",
            }:
                leads.add(_norm(lead))
    if len(leads) > 1:
        return 0
    return match.size


def in_episode(claim: Json, fact: Json) -> bool:
    if (
        "scopeFacts" in claim
        and fact["id"] in claim["scopeFacts"][claim["sceneIds"][0]]
    ):
        return True
    if "relation" in fact and "blockIds" in claim and "factIds" in claim:
        # Раскрытие внутри длинного события получает собственный блок
        # ещё до появления самого события в плане.
        return False
    if (
        claim.get("sceneIds")
        and fact.get("sceneIds")
        and set(claim["sceneIds"]).isdisjoint(fact["sceneIds"])
    ):
        return False
    if "blockIds" in claim and fact.get("eventIds"):
        return not set(fact["eventIds"]).isdisjoint(
            claim["limits"][claim["sceneIds"][0]][1]
        )
    return True


def local_candidates(claim: Json, pool: list[Json]) -> list[Json]:
    """Проверяем оба направления, даже если модель предложила только одно."""
    result = []
    for fact in pool:
        if _quote_size(claim, fact):
            result.append(fact)
            continue
        here = in_episode(claim, fact)
        if "relation" in fact:
            if fact["relation"]["predicate"] in _norm(
                claim.get("claim", "")
            ).split() and (here or matches_relation(claim, fact, same_episode=False)):
                result.append(fact)
            continue
        if not here:
            continue
        a, b = _pair(fact, claim)
        if not b["action"] and not b["state"]:
            continue
        if a["action"].removeprefix("не ") != b["action"].removeprefix("не "):
            continue
        delta = {d["role"] for d in differences(a, b)}
        if a["subject"] != b["subject"] and "subject" not in delta:
            continue
        if (
            b["subject"]
            or delta
            or (
                all(not value or a[k] == value for k, value in b.items())
                and _supported_words(claim, fact)
            )
        ):
            result.append(fact)
    return result


def details(fact: Json, claim: Json) -> str:
    parts = []
    if link := fact.get("relation"):
        label = {
            **_LABELS,
            "admission": "признание",
            "denial": "отрицание",
            "report": "сообщение",
        }[link["status"]]
        parts.append(
            f"{link['fromId']} → {link['toId']}: "
            f"{'не ' if link['negated'] else ''}{link['predicate']}; "
            f"{label} · {link['holderId'] or 'говорящий не установлен'}"
        )
    for k, label in ROLES.items():
        a = fact["roles"].get(k) or "—"
        b = claim["roles"].get(k) or "—"
        if a == b == "—":
            continue
        basis = fact.get("participants", {}).get(k, {})
        anchor = " ".join(
            basis[key]
            for key in (
                "characterId",
                "basis",
                "segmentId",
                "replyId",
                "identityId",
                "quote",
                "reason",
            )
            if basis.get(key)
        )
        parts.append(
            f"{label}: «{a}»" + (f" ({anchor})" if anchor else "") + f" / «{b}»"
        )
    if "certainty" in fact:
        parts.append(f"достоверность: {fact['certainty']}")
    if "revealedMs" in fact:
        parts.append(f"раскрыто с {fact['revealedMs']} мс")
    for item in fact.get("knowledge", []):
        parts.append(
            f"{item['person']}: {_LABELS[item['kind']]} с {item['sinceMs']} мс"
        )
    if "knowledge" not in fact and fact.get("knownBy"):
        parts.append("известно: " + ", ".join(fact["knownBy"]))
    return "; ".join(parts)


def _knows(fact: Json, who: str) -> bool:
    if fact["kind"] not in ("knowledge", "fact") or not who:
        return False
    return any(_norm(name) == who for name in fact.get("knownBy", []))


def _unclear_identity(fact: Json, roles: set[str], delta: set[str]) -> bool:
    people = fact.get("participants", {})
    for key in roles.intersection(PEOPLE):
        person = people.get(key, {})
        if person.get("basis") in ("profile", "voice", "narrator") or (
            person.get("basis") == "unknown" and key != "subject"
        ):
            return True
        # Две формы имени с одной привязкой не доказывают перестановку.
        if (
            key in delta
            and person.get("characterId")
            and any(
                p.get("characterId") == person["characterId"]
                for other, p in people.items()
                if other != key and (other in delta or other == "addressee")
            )
        ):
            return True
    return False


# @requirement REQ-FACT-002
def _judge(claim: Json, fact: Json) -> tuple[str, str]:
    if "relation" in fact:
        if matches_relation(claim, fact, same_episode=in_episode(claim, fact)):
            return (
                "confirmed",
                "Совпадают участники, направление и статус свидетельства.",
            )
        return (
            "uncertain",
            "Не подтверждены направление связи, статус или момент раскрытия этому герою.",
        )
    a, b = _pair(fact, claim)
    text = _norm(claim.get("claim", ""))
    literal = bool(text) and literal_key(claim["claim"]) == literal_key(
        fact.get("text", "")
    )
    kind = claim["kind"]
    if "?" in claim.get("claim", "") or "?" in fact.get("text", ""):
        return "uncertain", "Вопрос не устанавливает факт."
    if (
        kind == "uncertain"
        or fact["kind"] == "uncertain"
        or (fact.get("certainty") == "uncertain" and kind != "suspicion")
        or (fact["kind"] == "fact" and not established(fact))
    ):
        return "uncertain", "Свидетельство или утверждение не установлено."
    if kind == "knowledge":
        if not _knows(fact, b["actor"] or b["speaker"]):
            return "uncertain", "Нет свидетельства знания этого героя к этому моменту."
    elif kind != fact["kind"]:
        return (
            "uncertain",
            f"{_LABELS[fact['kind']].capitalize()} не доказывает {_LABELS[kind]}.",
        )
    delta = {d["role"] for d in differences(a, b)}
    if kind != "knowledge" and not in_episode(claim, fact):
        return "uncertain", "Свидетельство из другой сцены или блока."
    compared = {k for k in ROLES if b[k]}
    if _unclear_identity(fact, compared | {k for k in PEOPLE if a[k]}, delta):
        return "uncertain", "Не установлены участники или предмет действия."
    if any(
        ("не" in _norm(row.get(key, "")).split())
        != ("не" in " ".join(values.values()).split())
        for row, key, values in ((claim, "claim", b), (fact, "text", a))
    ):
        return "uncertain", "Разбор не согласуется с отрицанием."
    duplicate_subject = bool(
        a["actor"]
        and a["actor"] == b["actor"]
        and a["subject"] == a["actor"]
        and a["action"] == b["action"]
    )
    if (
        literal
        and not delta
        and not any(
            b[k]
            and a[k] != b[k]
            and not (k == "subject" and duplicate_subject)
            and not (
                k == "addressee"
                and kind == "fact"
                and established(fact)
                and a["action"] == b["action"]
                and all(a[role] == b[role] for role in ("speaker", "actor"))
                and _recipient_case(a[k], b[k], text, fact)
            )
            for k in ROLES
        )
    ):
        return "confirmed", "Формулировка совпадает дословно."
    if not (b["action"] or b["state"]) or not (a["action"] or a["state"]):
        return "uncertain", "Не установлено действие или состояние."
    if any(not _known(b[k]) or not _known(a[k]) for k in compared):
        return "uncertain", "Не заполнена или не установлена сравниваемая роль."
    if any(a[k] != b[k] and k not in delta for k in compared):
        return (
            "uncertain",
            "Не доказано совпадение эпизода, действия, состояния или лица.",
        )
    if any(a[k] and not b[k] for k in ("actor", "subject", "action", "state")):
        return "uncertain", "Недостаточно сведений о предмете, действии или состоянии."
    if not compared.intersection(PEOPLE):
        return "uncertain", "Не установлены участники или предмет действия."
    if literal:
        return "uncertain", "Разбор не согласуется с текстом."
    if delta:
        source = _norm(fact["text"])
        if (
            (
                delta.intersection(PEOPLE)
                and ("не" in source.split() or "не" in text.split())
            )
            or _bindings(text.split()) != _bindings(source.split())
            or not _keeps_groups(source.split(), text.split())
            or _circumstances(text, b) != _circumstances(source, a)
        ):
            return (
                "uncertain",
                "Не доказано совпадение направления, предмета или времени события.",
            )
        if kind == "fact" and established(fact):
            return "conflict", "Прямое расхождение: " + ", ".join(
                ROLES[k] for k in ROLES if k in delta
            ) + "."
        return "uncertain", "Расхождение не подтверждено установленным фактом."
    if not _supported_words(claim, fact):
        return (
            "uncertain",
            "Не все подробности утверждения подтверждены текстом свидетельства.",
        )
    return "confirmed", "Сравниваемые значения совпадают."


# @requirement REQ-FACT-007
def evaluate(claim: Json, selected: list[Json]) -> Json:
    decisive: list[tuple[str, Json]] = []
    mentions: list[tuple[int, Json]] = []
    roles = _values(claim)
    if roles["subject"]:
        # У одного говорящего могут быть сообщения на разные темы.
        # Не приписываем к выбранному эпизоду основания соседнего сообщения.
        related = [
            f
            for f in selected
            if "relation" in f
            or _quote_size(claim, f)
            or literal_key(f.get("text", "")) == literal_key(claim.get("claim", ""))
            or not _values(f)["subject"]
            or _values(f)["subject"] == roles["subject"]
            or any(
                d["role"] == "subject" for d in differences(f["roles"], claim["roles"])
            )
        ]
        if any(_values(f)["subject"] for f in related):
            selected = related
    reasons = []
    for fact in selected:
        status, reason = _judge(claim, fact)
        if status != "uncertain":
            decisive.append((status, fact))
        elif size := _quote_size(claim, fact):
            mentions.append((size, fact))
        elif (
            fact["kind"] == "uncertain"
            and in_episode(claim, fact)
            and "?" not in claim.get("claim", "")
            and "?" not in fact.get("text", "")
            and _values(fact) == roles
            and ("не" in _norm(fact["text"]).split())
            == ("не" in _norm(claim["claim"]).split())
            and roles["subject"]
            and (roles["action"] or roles["state"])
            and _supported_words(claim, fact)
        ):
            mentions.append((1, fact))
        values = details(fact, claim)
        reasons.append(
            f"{fact.get('id', '')}: {reason}"
            + (f" Память / текст: {values}." if values else "")
        )
    if not selected:
        values = details({"roles": {}}, claim)
        reasons.append(
            "Подходящих свидетельств не найдено."
            + (f" Память / текст: {values}." if values else "")
        )
    status = "uncertain"
    if claim.get("ambiguous"):
        reasons.insert(0, "Не удалось установить момент утверждения.")
    elif len({s for s, _ in decisive}) > 1:
        reasons.insert(0, "Свидетельства расходятся.")
    elif decisive:
        status = decisive[0][0]
    covered = [f for _, f in decisive] if status != "uncertain" else []
    if mentions:
        # Общая часть нескольких важных свидетельств не отличает ни одно.
        best = max(size for size, _ in mentions)
        unique = [f for size, f in mentions if size == best]
        if len(unique) == 1:
            covered.extend(unique)
    return {
        "status": status,
        "reason": " ".join(reasons),
        "correction": decisive[0][1]["text"] if status == "conflict" else "",
        "sources": selected,
        "covered": covered,
    }
