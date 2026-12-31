"""Сверка среза варианта. Решения отбора не участвуют в поиске совпадений."""

import re

from backend.generation.claim_comparison import (
    _judge,
    _pair,
    details,
    in_episode,
    literal_key,
)
from backend.generation.dialogue import Json
from backend.generation.draft_claims import _PERSONAL_PRONOUNS
from backend.generation.fact_draft import _LABELS
from backend.generation.fact_roles import _QUOTED, _SELF_REPORT
from backend.generation.facts import _addressed, _norm

# Только взаимозаменяемые глаголы. Не удаляем другие слова, включая
# обстоятельства, направление и отрицание, ради совпадения ролей.
_VERBS = {
    "сообщить": r"сообщи(?:ть|л[аои]?)|сказа(?:ть|л[аои]?)|рассказа(?:ть|л[аои]?)",
    "предупредить": r"предупреди(?:ть|л[аои]?)|предостере(?:чь|г[аои]?)",
    "достать": r"доста(?:ть|л[аои]?|ет)|выну(?:ть|л[аои]?)|вынимает|извле(?:чь|к|кла|кает)",
    "открыть": r"откры(?:ть|л[аои]?|вает)|отвор(?:ить|ил[аои]?|яет)",
    "закрыть": r"закры(?:ть|л[аои]?|вает)",
    "положить": r"положи(?:ть|л[аои]?)|кладет",
    "взять": r"взя(?:ть|л[аои]?)|берет",
    "спрятать": r"спрята(?:ть|л[аои]?)|прячет",
    "передать": r"переда(?:ть|л[аои]?|ет)|вручи(?:ть|л[аои]?)",
    "подложить": r"подложи(?:ть|л[аои]?)|подкладывает",
    "подозревать": r"подозрева(?:ть|л[аои]?|ет)|предполага(?:ть|л[аои]?|ет)",
}


def _verb(word: str) -> str | None:
    return next(
        (key for key, pattern in _VERBS.items() if re.fullmatch(pattern, word)), None
    )


def same_verb(word: str, action: str) -> bool:
    verb = _verb(word)
    return verb is not None and verb == _verb(action)


def _words(text: str) -> list[str]:
    return [_verb(w) or w for w in _norm(text).split()]


def _question(claim: Json, source: Json) -> tuple[str, bool]:
    text = literal_key(claim["claim"])
    question = literal_key(source["text"].split("?")[0])
    if "?" not in source["text"]:
        return "Открытый вопрос не устанавливает ответ.", (
            text == question and bool(claim["roles"]["subject"])
        )
    direct = text == question + "?" or text == literal_key(source["text"])
    # «Кто отправитель?» → «Отправитель неизвестен». Само по себе
    # «Вопрос остаётся открытым» не передаёт предмет вопроса.
    subject = question.removeprefix("кто ").removeprefix("что ")
    indirect = subject != question and any(
        text in (f"{subject} {word}", f"{word}, {question}", f"{word} {subject}")
        for word in ("неизвестен", "неизвестна", "неизвестно", "неизвестны")
    )
    return "Вопрос не устанавливает ответ.", direct or indirect


def _visual(claim: Json, source: Json) -> tuple[str, str, bool]:
    roles = claim["roles"]
    actor = _norm(roles["actor"])
    neutral = actor in {
        "мужчина",
        "женщина",
        "человек",
        "девушка",
        "парень",
        "ребёнок",
        "ребенок",
    }
    if (actor and not neutral) or roles["speaker"] or roles["addressee"]:
        return "uncertain", "Кадр не устанавливает указанного участника.", False
    if claim["kind"] != "fact" or "?" in claim["claim"]:
        return "uncertain", "Не совпадает статус видимого действия.", False
    left, right = _words(source["text"]), _words(claim["claim"])
    if left[:2] in (["в", "кадре"], ["на", "экране"]):
        left = left[2:]
    if actor and actor not in left:
        return "uncertain", "В описании нет такого исполнителя.", False
    action = _words(roles["action"].removeprefix("не "))
    if (
        action
        and action[0] in _VERBS
        and left[:1] == action
        and right == ["не", *left]
        and roles["action"].startswith("не ")
    ):
        return "conflict", "В тексте отрицается видимое действие.", False
    # Без синтаксического разбора перестановка может обменять определения
    # двух предметов. Сохраняем порядок даже после нормализации глаголов.
    if left != right:
        return (
            "uncertain",
            "Действие или его предмет переданы не полностью либо изменены.",
            False,
        )
    return "confirmed", "Совпадает описание видимого действия.", True


# После _norm «ё» уже приведено к «е». «Меня» разрешаем только при
# отдельной проверке предлога и согласования в _attributed_suspicion.
_UNRESOLVED = (_PERSONAL_PRONOUNS - {"меня"}) | {
    "себя",
    "себе",
    "собой",
    "собою",
    "что",
    "кто",
}
_POSSESSIVE = re.compile(
    r"(?:(?:ни)?ч(?:ей|ь(?:я|е|ю|и|его|ему|ей|ею|ем|им|их|ими))|"
    r"(?:мо|тво|сво)(?:й|я|е|ю|и)|(?:наш|ваш)(?:а|е|у|и)?|"
    r"(?:мо|тво|сво|наш|ваш)(?:его|ему|ей|ею|ем|им|их|ими))"
)


# @requirement REQ-FACT-008
def _attributed_suspicion(claim: Json, source: Json) -> bool:
    """Только пересказ прямой реплики, не доказательство её содержания."""
    name = source.get("directName")
    if not name or source["kind"] != "suspicion" or claim["kind"] != "suspicion":
        return False
    statement = _SELF_REPORT.fullmatch(source["text"])
    if (
        not statement
        or statement["verb"].casefold() != "подозреваю"
        or source.get("report")
        or _QUOTED.search(source["text"])
        # При сверке токенов кавычки и двоеточие могли исчезнуть из ответа.
        or any(
            _QUOTED.search(text) or re.search(r"[?;]", text)
            for text in (claim["text"], claim["claim"])
        )
    ):
        return False
    a, b = _pair(source, claim)
    if (
        a["speaker"] not in {"я", "говорящий"}
        or a["actor"] != a["speaker"]
        or a["action"] != "подозревать"
        or b["actor"] != name
        or b["speaker"] not in ("", name)
        or a["addressee"]
        or b["addressee"]
        or a["state"]
        or b["state"]
    ):
        return False
    reported = re.fullmatch(
        re.escape(name) + r" (подозревала?|подозревает|заподозрила?) что (.+)",
        _norm(claim["claim"]),
    )
    if not reported:
        return False
    verb = reported[1]
    expected = "заподозрить" if verb.startswith("за") else a["action"]
    if b["action"] != expected:
        return False
    body = _norm(source["text"]).partition(" что ")[2]
    if (
        not body
        or a["subject"] not in ("", body)
        or b["subject"] not in ("", reported[2], "что " + reported[2])
    ):
        return False
    # Не разрешаем конкурирующие местоимения, вложенную речь или
    # неизвестный род по имени. В прошедшем времени род задаёт сказуемое.
    if any(w in _UNRESOLVED or _POSSESSIVE.fullmatch(w) for w in body.split()):
        return False
    if "меня" in body.split():
        pronoun = {
            "подозревала": "нее",
            "подозревал": "него",
            "заподозрила": "нее",
            "заподозрил": "него",
        }.get(verb)
        original_body = re.split(r"(?i)\bчто\b", source["text"], maxsplit=1)[-1]
        if (
            not pronoun
            or body.split().count("меня") != 1
            or re.search(r"[А-ЯЁ,]", original_body)
        ):
            return False
        body = re.sub(r"\b(от|у|без|для|из за) меня\b", rf"\1 {pronoun}", body)
        if "меня" in body.split():
            return False
    return body == reported[2]


def _fact(claim: Json, source: Json) -> tuple[str, str, bool]:
    if "relation" in source:
        status, reason = _judge(claim, source)
        return status, reason, status == "confirmed"
    if not in_episode(claim, source):
        return "uncertain", "Свидетельство другого эпизода.", False
    if _attributed_suspicion(claim, source):
        return (
            "uncertain",
            "Передано подозрение говорящего, а не знание или установленный факт.",
            True,
        )
    a, b = _pair(source, claim)
    if a["addressee"] and _addressed(a["addressee"], b["addressee"]):
        a["addressee"] = b["addressee"]
    for roles in (a, b):
        roles["action"] = " ".join(_words(roles["action"]))
    left, right = _words(source["text"]), _words(claim["claim"])
    equivalent = left == right and a == b
    if "?" in source["text"] or "?" in claim["claim"]:
        return (
            "uncertain",
            "Вопрос не устанавливает факт.",
            equivalent and literal_key(source["text"]) == literal_key(claim["claim"]),
        )
    if source.get("report"):
        marker = (
            r"\bобвин\w*"
            if source["report"] == "accusation"
            else r"\b(слух\w*|якобы|поговар\w*|говорят|будто)\b"
        )
        if not re.search(marker, _norm(claim["claim"])):
            return "uncertain", "Не передан статус сообщения.", False
    # Сравниваем также остаток после разбора: роли могут не содержать
    # второго предмета или обстоятельства. Не превращаем совпадение
    # неуверенных сообщений в доказательство самого события.
    status, reason = _judge(
        {**claim, "roles": b, "claim": " ".join(right)},
        {**source, "roles": a, "text": " ".join(left)},
    )
    if status == "confirmed" and not equivalent:
        return "uncertain", "Не все роли или подробности совпадают.", False
    covered = (
        equivalent
        and claim["kind"] == source["kind"]
        and (
            status == "confirmed"
            or source["kind"] == "uncertain"
            or source.get("certainty") != "confirmed"
        )
    )
    return status, reason, covered


def _related(claim: Json, source: Json) -> bool:
    words = set(_words(claim["claim"]))
    if link := source.get("relation"):
        return link["predicate"] in words
    if "category" not in source:
        a, b = _pair(source, claim)
        if any(a[k] and a[k] == b[k] for k in ("action", "subject", "state")):
            return True
        # Имя героя само по себе не связывает два разных действия.
        for role in ("actor", "speaker", "addressee"):
            words.difference_update(a[role].split())
    common = words.intersection(_words(source["text"]))
    return bool(
        common
        - {
            "и",
            "в",
            "на",
            "к",
            "о",
            "не",
            "а",
            "что",
            "он",
            "она",
            "это",
            "кто",
            "вопрос",
        }
    )


# @requirement REQ-FACT-002
# @requirement REQ-FACT-007
def compare(claim: Json, pool: list[Json]) -> Json:
    reasons = [f"В тексте: {_LABELS[claim['kind']]}.", details({"roles": {}}, claim)]
    candidates = []
    for source in pool:
        if not _related(claim, source):
            continue
        category = source.get("category")
        if category == "question":
            reason, covered = _question(claim, source)
            status = "uncertain"
        elif category == "action":
            status, reason, covered = _visual(claim, source)
        else:
            status, reason, covered = _fact(claim, source)
        candidates.append((source, status, reason, covered))
    matches = [item for item in candidates if item[3] or item[1] == "conflict"]
    # Два сообщения одному и другому адресату могут быть совместимы.
    # Одно упоминание не засчитываем за несколько эпизодов.
    chosen = matches if any(item[3] for item in matches) else candidates
    status = "uncertain"
    used = []
    if claim["ambiguous"] or claim["fragmentProblem"]:
        reasons.append("Не установлен момент или граница утверждения.")
    elif len(chosen) == 1:
        source, status, _, covered = chosen[0]
        if covered:
            used.append(source["id"])
    elif any(item[1] == "conflict" for item in chosen) and any(
        item[3] for item in chosen
    ):
        reasons.append("Свидетельства одного эпизода противоречат друг другу.")
    elif chosen:
        reasons.append("Несколько возможных свидетельств.")
    else:
        reasons.append("Возможное добавление: в срезе нет подходящих оснований.")
    for source, _, reason, _ in chosen:
        reasons.append(
            f"{source['id']}: {reason} Память / текст: {details(source, claim)}."
        )
    return {
        "status": status,
        "reason": " ".join(filter(None, reasons)),
        "addition": not chosen,
        "sources": [c[0] for c in chosen],
        "coveredIds": used,
        "correction": "",
    }
