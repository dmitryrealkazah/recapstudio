"""Связи факта с первоисточниками. Модель не назначает ID персонажей и кадров."""

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.characters import Annotations
from backend.generation.dialogue import Json
from backend.generation.voice_profiles import repeated

PEOPLE = ("speaker", "addressee", "actor", "subject")
CERTAINTY = ("reported", "admission", "confirmed", "uncertain")
_FIRST = {"я", "меня", "мне", "мной", "мною"}
_QUOTED = re.compile(r"""[«»„“”‟‘’‹›"'`:]|[—–]\s*я\b""", re.IGNORECASE)
_SUBORDINATE = re.compile(r"\b(?:что|чтобы|будто|как)\b", re.IGNORECASE)
_ACTIONS = {
    "подозреваю": "подозревать",
    "знаю": "знать",
    "узнал": "узнать",
    "узнала": "узнать",
    "понял": "понять",
    "поняла": "понять",
}
_SELF_REPORT = re.compile(
    r"\s*(?:(?:но|а|и)\s+)?(?:вот\s+)?(?:(?:теперь\s+)?(?P<person>я)\s+)?"
    r"(?P<verb>подозреваю|знаю|узнала?|поняла?)\s*,?\s+что\s+\w[^.?!…;\n]*[.!]?\s*",
    re.IGNORECASE,
)
_NARRATED = re.compile(
    r"\s*(?:он понял|она поняла)\s*,?\s+(?:что|кто|как|почему|где|когда)\s+"
    r"(?P<body>\w[^.?!…;\n]*)[.!]?\s*",
    re.IGNORECASE,
)


class InvalidFact(ValueError):
    """Причина для диагностики, без содержимого ответа или расшифровки."""


@dataclass(frozen=True)
class FrameGrid:
    count: int
    step: int
    profiles: bool

    def supports(
        self, index: int, segment: Segment, time: Callable[[str], int]
    ) -> bool:
        # speakers._inspect: нужны как минимум две пары целиком в реплике.
        radius = (7 if self.profiles else 4) * self.step
        times = (
            time(f"f{i}")
            for i in range(index - radius, index + radius + 1, self.step)
            if 0 <= i < self.count
        )
        return (
            sum(
                segment["startMs"] <= a < b < segment["endMs"]
                for a, b in pairwise(times)
            )
            >= 2
        )


def _talknet_window(
    index: int, segment: Segment, time: Callable[[str], int], grid: FrameGrid | None
) -> bool:
    # active_faces._batches: якорь допускается и в паузе, но в его окне
    # ±26 кадров должен быть хотя бы один тик речи на сетке 40 мс.
    left = max(segment["startMs"], time(f"f{max(0, index - 26)}"))
    right = segment["endMs"] - 39
    if not grid or index + 27 < grid.count:
        right = min(right, time(f"f{index + 27}"))
    return (left + 39) // 40 * 40 < right


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold().replace("ё", "е")))


def _contains(text: str, phrase: str) -> bool:
    return bool(_words(phrase)) and f" {_words(phrase)} " in f" {_words(text)} "


def _address(text: str, value: str) -> bool:
    return bool(re.search(rf"(?i)(?:^|[,!?.]\s*){re.escape(value)}\s*[,!?.]", text))


# @requirement REQ-CAST-012
def possible_introduction(text: str, value: str) -> bool:
    # В расшифровке «Имя, это мой ...» запятая могла заменить тире.
    return bool(
        value
        and re.search(
            rf"(?i)(?:^|[.!?…])[\s—–-]*{re.escape(value)}\s*[,—–-]\s*"
            r"это\s+(?:мой|моя|мо[её]|наш|наша|наше)\b",
            text,
        )
    )


def _quoted_first(value: str, text: str) -> bool:
    return _words(value) in _FIRST and bool(_QUOTED.search(text))


def _predicate(clause: str, predicate: str) -> bool:
    if _contains(clause, predicate):
        return True
    # Инфинитив в action и личная форма в свидетельстве: «звонить» / «звонила».
    for token in _words(predicate).split()[:1]:
        stem = token.removesuffix("ся").removesuffix("ть")
        if len(stem) >= 4 and any(w.startswith(stem) for w in clause.split()):
            return True
        # Короткую основу сверяем только с целой формой: «знаю», но не «знаком».
        if len(stem) == 3 and token.endswith(("ать", "ять", "еть")):
            endings = ("ю", "ешь", "ет", "ем", "ете", "ют", "л", "ла", "ло", "ли")
            return any(
                w.startswith(stem) and w[len(stem) :] in endings for w in clause.split()
            )
    return False


_NEGATED_AUXILIARY = re.compile(
    r"\bне (?:буд(?:у|ешь|ет|ем|ете|ут)|стал[аои]?|с?мог(?:ла|ло|ли|у|ут)?|с?мож(?:ешь|ет|ем|ете))"
    r"(?: (?:мне|тебе|ему|ей|нам|вам|им|меня|тебя|его|ее|нас|вас|их))?$"
)


def action_polarity(text: str, action: str) -> bool | None:
    """Отрицание выбранного действия, включая связку с вспомогательным глаголом."""
    verb = _words(action).removeprefix("не ").split()
    if not verb:
        return None
    found = []
    for clause in re.split(r"[,;:.!?…]", text):
        words = _words(clause).split()
        for i, word in enumerate(words):
            if _predicate(word, verb[0]):
                direct = i > 0 and words[i - 1] == "не"
                if "не" in words[:i] and re.search(r"(?:ть|ти|чь)(?:ся|сь)?$", word):
                    # Лишь тесная связка «не буду [вам] мешать». Через
                    # другое действие отрицание не переносим. Двойное
                    # отрицание «не мог не признаться» не интерпретируем.
                    prefix = " ".join(words[: i - 1] if direct else words[:i])
                    auxiliary = bool(_NEGATED_AUXILIARY.search(prefix))
                    if direct == auxiliary:
                        return None
                    found.append(True)
                else:
                    found.append(direct)
    return found[0] if len(found) == 1 else None


def _unique(ids: list[str]) -> None:
    if len(set(ids)) != len(ids) or any(not key.strip() for key in ids):
        raise ValueError("Пустая или повторная ссылка в источниках памяти.")


class Sources:
    # @requirement REQ-FACT-008
    def __init__(
        self,
        story: Dialogue,
        speech: Transcript,
        speakers: Json | None,
        faces: Annotations,
        frame_time: Callable[[str], int] | None,
        grid: FrameGrid | None = None,
    ) -> None:
        _unique([s["segmentId"] for s in speech["segments"]])
        self.segments = {s["segmentId"]: s for s in speech["segments"]}
        self.order = list(self.segments)
        self.positions = {key: i for i, key in enumerate(self.order)}
        if story.get("streamIndex", speech["streamIndex"]) != speech["streamIndex"]:
            raise ValueError("Другая дорожка хронологии.")
        self.names = {f["id"]: f["name"] for group in faces.values() for f in group}
        self.aliases: dict[str, set[str]] = defaultdict(set)
        for gid, name in self.names.items():
            word = _words(name)
            if not word:
                continue
            self.aliases[word].add(gid)
            if word.endswith(("а", "я")) and " " not in word:
                endings = (
                    ("ы", "и", "е", "у", "ой")
                    if word.endswith("а")
                    else ("и", "е", "ю", "ей")
                )
                for ending in endings:
                    self.aliases[word[:-1] + ending].add(gid)
        self.events: dict[str, list[str]] = defaultdict(list)
        self.frames: dict[str, dict[str, int | None]] = defaultdict(dict)
        self.event_frames: dict[str, dict[str, int]] = {}
        embedded: dict[str, Json] = {}
        _unique([e["eventId"] for e in story["events"]])
        for event in story["events"]:
            ids = event["segmentIds"]
            _unique(ids)
            if not set(ids) <= self.segments.keys():
                raise ValueError("Нет фразы события в расшифровке.")
            frames = event.get("frames", [])
            _unique([f["frameId"] for f in frames])
            self.event_frames[event["eventId"]] = {
                f["frameId"]: f["timeMs"] for f in frames
            }
            for frame in frames:
                if frame_time and frame_time(frame["frameId"]) != frame["timeMs"]:
                    raise ValueError("Время кадра события не соответствует MKV.")
            for key in ids:
                self.events[key].append(event["eventId"])
            if speakers is None or speakers.get("fromCast"):
                for row in event.get("speakers", []):
                    key = row["segmentId"]
                    if key not in ids or embedded.setdefault(key, dict(row)) != row:
                        raise ValueError("Несовместимые источники речи события.")
                _unique([r["segmentId"] for r in event.get("speakers", [])])

        # Выбранный вариант заменяет карту целиком, даже если у него нет faceId.
        hints = (
            speakers["speakers"] if speakers is not None else list(embedded.values())
        )
        _unique([h["segmentId"] for h in hints])
        self.hints: dict[str, Json] = {h["segmentId"]: h for h in hints}
        if (
            speakers is not None
            and (not hints or any("startMs" in h or "basis" in h for h in hints))
            and (
                list(self.hints) != self.order
                or any(not {"startMs", "endMs"} <= h.keys() for h in hints)
            )
        ):
            raise ValueError("Неполная карта голосов.")
        if (
            speakers
            and speakers.get("fromCast")
            and any(self.hints.get(key) != row for key, row in embedded.items())
        ):
            raise ValueError("Источники речи хронологии и каталога различаются.")
        self._voices(
            faces,
            frame_time,
            speakers is not None and not speakers.get("fromCast"),
            grid,
        )

    # @requirement REQ-FACT-006
    def _voices(
        self,
        faces: Annotations,
        frame_time: Callable[[str], int] | None,
        selected: bool,
        grid: FrameGrid | None,
    ) -> None:
        direct: dict[tuple[str, str], list[Json]] = defaultdict(list)
        profiles: set[tuple[str, str]] = set()
        groups = {f"f{i}": {f["id"] for f in group} for i, group in faces.items()}
        for key, hint in self.hints.items():
            segment = self.segments.get(key)
            basis = hint.get("basis")
            if not segment or any(
                hint.get(k) != v for k, v in segment.items() if basis or k in hint
            ):
                raise ValueError("Источник голоса не соответствует расшифровке.")
            frames = hint.get("frameIds", [])
            _unique(frames)
            for frame in frames:
                if frame not in groups:
                    raise ValueError("Нет кадра голоса в каталоге.")
                self.frames[key][frame] = frame_time(frame) if frame_time else None
                if frame_time:
                    index = int(frame[1:])
                    valid = (
                        grid.supports(index, segment, frame_time)
                        if grid and not basis
                        else _talknet_window(index, segment, frame_time, grid)
                    )
                    if not valid:
                        raise ValueError("Кадр голоса вне окна исходной фразы.")
            gid = hint.get("faceId")
            if basis in ("direct", "profile"):
                if (
                    not isinstance(gid, str)
                    or gid not in self.names
                    or hint.get("status", "candidate") != "candidate"
                ):
                    raise ValueError("Нет говорящего в каталоге.")
                pair = (hint.get("voice", ""), gid)
                if basis == "direct":
                    if hint.get("observedFaceId", gid) != gid or not any(
                        gid in groups[f] for f in frames
                    ):
                        raise ValueError("Нет опорного кадра говорящего.")
                    direct[pair].append(hint)
                elif selected:
                    profiles.add(pair)
            elif (
                gid
                or basis not in (None, "narrator", "unknown")
                or (basis and hint.get("status", basis) != basis)
            ):
                raise ValueError("Неверное основание привязки голоса.")
        if any(not pair[0] or not repeated(direct[pair]) for pair in profiles):
            raise ValueError("Нет независимых опор голосового профиля.")

    def named(self, value: str) -> str:
        ids = self.aliases.get(_words(value), set())
        return next(iter(ids)) if len(ids) == 1 else ""

    def _supported(self, role: str, text: str, roles: Json, kind: str) -> bool:
        value = roles[role]
        word = _words(value)
        if not _contains(text, value) or _quoted_first(value, text):
            return False
        if role == "addressee":
            return word not in _FIRST and not possible_introduction(text, value)
        if _address(text, value):
            return False
        state = roles.get("state") if role == "subject" else ""
        if (role == "actor" or state) and word in (
            "мне",
            "меня",
            "мной",
            "мною",
            "тебе",
            "тебя",
            "тобой",
        ):
            return False
        # При пересказе внешняя и вложенная реплики могут иметь разных
        # участников. Совпадения имени где-либо в сегменте уже недостаточно.
        competitors = {
            _words(token)
            for i, token in enumerate(re.findall(r"\w+", text))
            if (
                _words(token) in {"я", "ты", "он", "она", "они", "мы", "вы"}
                or _words(token) in self.aliases
                or (i and token.istitle())
            )
            and not _address(text, token)
        }
        gid = self.named(value)
        if (
            gid
            and word != _words(self.names[gid])
            and (role == "actor" or state or competitors - {word})
        ):
            return False
        # Исполнитель вложенного действия может быть назван нарицательным
        # («отец»), даже когда второй кандидат не распознан.
        parts = _SUBORDINATE.split(text)
        if not competitors - {word} and not (role == "actor" and len(parts) > 1):
            return True
        clauses = [
            _words(part)
            for sentence in parts
            for part in re.split(r"[,;:.!?…]", sentence)
            if _words(part)
        ]
        predicate = state or roles.get("action", "")
        linked = [c for c in clauses if _predicate(c, predicate)]
        # Предмет подозрения может быть подлежащим придаточного, а не
        # участником главной части с глаголом «подозревать».
        if (
            role == "subject"
            and kind == "suspicion"
            and not state
            and len(parts) == 2
            and len(linked) == 1
            and _contains(parts[0], linked[0])
            and _words(parts[1]).startswith(word + " ")
        ):
            return True
        if len(linked) != 1 or not _contains(linked[0], value):
            return False
        clause = linked[0]
        if (role == "actor" or state) and any(
            _contains(clause, other) for other in competitors - {word}
        ):
            # Внутри одной части с несколькими кандидатами оставляем
            # только однозначную связку «участник + сказуемое».
            candidates = {
                name
                for name, verb in pairwise(clause.split())
                if name in competitors and _predicate(verb, predicate)
            }
            return candidates == {word}
        return True

    def speaker(self, key: str) -> Json:
        hint = self.hints.get(key, {})
        return {
            "characterId": hint.get("faceId", ""),
            "basis": hint.get(
                "basis", "narrator" if hint.get("status") == "narrator" else "unknown"
            ),
            "segmentId": key,
            "reason": hint.get("reason", ""),
            "frameIds": hint.get("frameIds", []),
        }

    def _person(self, role: str, value: str, key: str, ids: list[str]) -> Json:
        hint = self.hints.get(key, {})
        basis = hint.get("basis")
        text = self.segments[key]["text"]
        if role == "speaker":
            return self.speaker(key)
        unknown = {"characterId": "", "basis": "unknown", "segmentId": key}
        if not value:
            return unknown
        # «Я» относится к автору этой фразы, а не к пересказчику другой.
        word = _words(value)
        if word in _FIRST:
            if basis != "direct":
                return unknown
            return {**self._person("speaker", "", key, ids), "quote": value}
        if word in ("ты", "тебя", "тебе", "тобой"):
            # Не считаем следующего говорящего адресатом без явного ответа.
            i = self.positions[key] + 1
            if "?" not in text or i == len(self.order) or self.order[i] not in ids:
                return unknown
            reply = self.order[i]
            answer = self.segments[reply]["text"]
            if (
                self.hints.get(reply, {}).get("basis") == "direct"
                and self.hints[reply]["faceId"] != hint.get("faceId")
                and re.match(r"(?i)^\s*да[, ]+\s*я\b", answer)
                and (set(_words(answer).split()) & set(_words(text).split()))
                - {"да", "я", "и", "не"}
            ):
                return {
                    **unknown,
                    "basis": "reply",
                    "characterId": self.hints[reply]["faceId"],
                    "quote": value,
                    "replyId": reply,
                    "frameIds": self.hints[reply]["frameIds"],
                }
            return unknown
        if word == _words(text):
            return unknown
        address = _address(text, value)
        if role == "addressee" and not address:
            return unknown
        gid = self.named(value)
        if not gid:
            # «Я отец» в собственной реплике: имя в каталоге не требуется.
            if (
                basis == "direct"
                and role == "subject"
                and re.match(
                    rf"(?i)^\s*(?:да,\s*)?я\s+(?:это\s+)?{re.escape(value)}[.!]?\s*$",
                    text,
                )
            ):
                return {**self._person("speaker", "", key, ids), "quote": value}
            # Без имени в каталоге разрешаем только явное представление самого
            # участника в уже процитированной реплике, не соседство лиц или голосов.
            if word not in self.aliases and value[0].isupper():
                named = {}
                for sid in ids:
                    source = self.hints.get(sid, {})
                    if (
                        self.segments[sid]["endMs"] <= self.segments[key]["startMs"]
                        and source.get("basis") == "direct"
                        and re.fullmatch(
                            rf"(?i)меня зовут {re.escape(value)}[.!]?",
                            self.segments[sid]["text"],
                        )
                    ):
                        named[source["faceId"]] = sid
                if len(named) == 1:
                    person, sid = next(iter(named.items()))
                    if not self.names[person]:
                        return {
                            **unknown,
                            "characterId": person,
                            "basis": "introduction",
                            "quote": value,
                            "identityId": sid,
                            "frameIds": self.hints[sid]["frameIds"],
                        }
            return unknown
        if role == "actor" and word != _words(self.names[gid]):
            return unknown
        return {**unknown, "basis": "phrase", "characterId": gid, "quote": value}

    # @requirement REQ-FACT-001
    def _event_time(self, ids: list[str], quote: str) -> Json | None:
        if not quote:
            return None
        # Указание времени может начинать реплику, продолженную в другой
        # фразе. Не склеиваем границы и не нормализуем сам первоисточник.
        pattern = re.compile(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", re.IGNORECASE)
        result = None
        for key in ids:
            for match in pattern.finditer(self.segments[key]["text"]):
                if result is not None:
                    raise InvalidFact("неоднозначная цитата времени в segmentIds")
                result = {"segmentId": key, "text": match[0]}
        if result is None or not _words(quote):
            raise InvalidFact("нет дословной цитаты времени в segmentIds")
        return result

    def _repeated_actor(self, actor: Json, body: str, action: str) -> bool:
        # Повторённое имя и сказуемое сохраняют опору на исходную фразу.
        # Два «я» из разных реплик такого соответствия не дают.
        if actor["basis"] not in ("phrase", "introduction"):
            return False
        subject_verb = re.compile(
            rf"(?<!\w){re.escape(_words(actor['quote']))}\s+(\w+)"
        )
        original = self.segments[actor["segmentId"]]["text"]
        for text in (original, body):
            pair = subject_verb.search(text.casefold().replace("ё", "е"))
            if not pair or not _predicate(pair[1], action):
                return False
        return True

    # @requirement REQ-FACT-001
    # @requirement REQ-FACT-006
    def _mental_statement(
        self, fact: Json, people: Json, claimed_kind: str, conflict: bool
    ) -> str | None:
        """Восстанавливаем только прямо произнесённое, без сведений из ответа модели."""
        speaker = people["speaker"]
        key = speaker["segmentId"]
        if claimed_kind not in (
            "knowledge",
            "suspicion",
        ) or "basis" not in self.hints.get(key, {}):
            return None
        text = self.segments[key]["text"]
        roles = fact["roles"]
        if (
            claimed_kind == "knowledge"
            and not _QUOTED.search(text)
            and (narrated := _NARRATED.fullmatch(text))
        ):
            # Рассказчик не становится героем. Соседнее представление не
            # разрешает местоимение внутри повествования.
            fact.update(text=text, kind="knowledge", knownBy=[])
            # Неизвестен узнавший, а не обязательно исполнитель действия
            # в придаточном. Оставляем его собственную проверенную опору.
            roles["speaker"] = ""
            body = _words(narrated["body"])
            embedded = _predicate(body, roles["action"])
            if not embedded:
                roles["action"] = "понять"
            if not _contains(body, roles["state"]):
                roles["state"] = ""
            for role in ("actor", "subject", "addressee"):
                if (
                    role == "actor"
                    and embedded
                    and people[role]["segmentId"] != key
                    and self._repeated_actor(
                        people[role], narrated["body"], roles["action"]
                    )
                ):
                    continue
                if (
                    people[role]["segmentId"] != key
                    or not _contains(body, roles[role])
                    or (role == "actor" and not embedded)
                ):
                    roles[role] = ""
                    people[role] = self._person(role, "", key, fact["segmentIds"])
            return "reported"
        match = _SELF_REPORT.fullmatch(text)
        if not match or _QUOTED.search(text) or speaker["basis"] != "direct":
            # Не допустить и обратного пути через предложенные моделью «я»
            # в knownBy и actor при вопросе, отрицании или пересказе.
            unsafe = (
                speaker["basis"] != "direct"
                or _QUOTED.search(text)
                or re.search(r"(?i)\?|\b(?:что|ли|не)\b", text)
            )
            local_actor = (
                people["actor"]["segmentId"] == key and _words(roles["actor"]) in _FIRST
            )
            if (
                unsafe
                and _ACTIONS.keys() & set(_words(text).split())
                and (
                    any(_words(value) in _FIRST for value in fact["knownBy"])
                    or local_actor
                )
            ):
                if local_actor:
                    roles["actor"] = ""
                    people["actor"] = self._person("actor", "", key, fact["segmentIds"])
                fact.update(text=text, kind="uncertain", knownBy=[])
                return "uncertain"
            return None
        if conflict or len(fact["segmentIds"]) != 1:
            return None
        verb = match["verb"].casefold()
        if not match["person"] and verb != "подозреваю":
            return None
        if (verb == "подозреваю") != (claimed_kind == "suspicion"):
            fact.update(text=text, kind="uncertain", knownBy=[])
            return "uncertain"
        person = match["person"] or "говорящий"
        fact.update(text=text, kind=claimed_kind, knownBy=[person])
        roles["speaker"] = person
        # У уже разобранного вложенного действия свой исполнитель.
        if not roles["actor"] or _words(roles["actor"]) == "я":
            roles.update(actor=person, action=_ACTIONS[verb])
            people["actor"] = {**speaker, "quote": match["verb"]}
        return "uncertain" if claimed_kind == "suspicion" else "reported"

    # @requirement REQ-FACT-001
    def direct_suspicion(self, ids: list[str]) -> bool:
        if len(ids) != 1 or self.hints.get(ids[0], {}).get("basis") != "direct":
            return False
        text = self.segments[ids[0]]["text"]
        statement = _SELF_REPORT.fullmatch(text)
        return (
            statement is not None
            and statement["verb"].casefold() == "подозреваю"
            and not _QUOTED.search(text)
        )

    # @requirement REQ-FACT-001
    # @requirement REQ-FACT-003
    def bind(
        self,
        fact: Json,
        evidence: Json,
        *,
        claimed_kind: str | None = None,
        check_suspicion: bool = False,
    ) -> None:
        ids = fact["segmentIds"]
        if evidence.keys() != {*PEOPLE, "time", "certainty"} or any(
            not isinstance(v, str) for v in evidence.values()
        ):
            raise InvalidFact("неверные поля evidence")
        key = evidence["speaker"]
        if key not in ids or any(
            evidence[r] and evidence[r] not in ids for r in PEOPLE
        ):
            raise InvalidFact("ссылка роли в evidence отсутствует в segmentIds")
        certainty = evidence["certainty"]
        if certainty not in CERTAINTY:
            raise InvalidFact("неверная достоверность в evidence")
        if fact["kind"] == "suspicion":
            certainty = "uncertain"
        elif fact["kind"] == "fact" and certainty != "confirmed":
            fact["kind"] = "uncertain"
        elif fact["kind"] == "uncertain" and certainty == "confirmed":
            certainty = "uncertain"
        event_time = self._event_time(ids, evidence["time"])
        text = self.segments[key]["text"]
        roles = fact["roles"]
        people = {}
        conflict = False
        for role in PEOPLE:
            anchor = evidence[role]
            if (
                role != "speaker"
                and roles[role]
                and (
                    not anchor
                    or not self._supported(
                        role, self.segments[anchor]["text"], roles, fact["kind"]
                    )
                )
            ):
                conflict = True
                roles[role] = ""
            people[role] = self._person(role, roles[role], anchor or key, ids)
        speaker = people["speaker"]
        # Упоминание имени, даже дословное, не доказывает авторство.
        introduced = re.search(
            rf"(?i)\b(?:я|меня зовут)\s+{re.escape(roles['speaker'])}\b",
            self.segments[key]["text"],
        )
        if _words(roles["speaker"]) == "я":
            direct = (
                speaker["basis"] == "direct"
                and _contains(text, "я")
                and not _quoted_first("я", text)
            )
        else:
            direct = (
                speaker["basis"] == "direct"
                and self.named(roles["speaker"]) == speaker["characterId"]
            )
        if (
            roles["speaker"]
            and not direct
            and not (
                introduced
                and speaker["basis"] == "unknown"
                and not _QUOTED.search(text)
            )
        ):
            roles["speaker"] = ""
            conflict = True
        conflict = conflict or any(
            _quoted_first(value, text) for value in fact["knownBy"]
        )
        if conflict:
            fact["text"] = " ".join(self.segments[s]["text"] for s in ids)
            fact["kind"] = certainty = "uncertain"
            fact["knownBy"] = []
        # После проверки всех ссылок оставляем только саму реплику и
        # прямую артикуляцию. Имя, предмет, время события и оценку важности
        # из недостоверного разбора не используем.
        if check_suspicion and (claimed_kind is None or conflict):
            roles.update(dict.fromkeys(roles, ""))
            for role in PEOPLE:
                if role != "speaker":
                    people[role] = self._person(role, "", key, ids)
            fact.update(important=False, knownBy=[], text=text)
            event_time = None
            claimed_kind = "suspicion"
            conflict = False
        if claimed_kind:
            certainty = (
                self._mental_statement(fact, people, claimed_kind, conflict)
                or certainty
            )
        knowledge = []
        for value in dict.fromkeys(fact["knownBy"]):
            # «Я» в knownBy относится только к сообщающей реплике, а не
            # к одноимённой роли из другого свидетельства этого факта.
            if _words(value) in _FIRST:
                matches = set()
                if (
                    speaker["basis"] == "direct"
                    and _contains(text, value)
                    and not _quoted_first(value, text)
                ):
                    matches.add(speaker["characterId"])
            else:
                matches = {
                    p["characterId"]
                    for role, p in people.items()
                    if p["basis"] not in ("profile", "unknown", "narrator")
                    and _words(roles[role]) == _words(value)
                }
            knowledge.append(
                {
                    "person": value,
                    "characterId": next(iter(matches)) if len(matches) == 1 else "",
                    "sinceMs": fact["endMs"],
                    "kind": fact["kind"],
                }
            )
        frames = {fid: ms for s in ids for fid, ms in self.frames[s].items()}
        for event_id in fact["eventIds"]:
            frames.update(self.event_frames[event_id])
        fact.update(
            participants=people,
            certainty=certainty,
            knowledge=knowledge,
            revealedMs=fact["endMs"],
            eventTime=event_time,
            frames=[
                {
                    "frameId": fid,
                    "timeMs": ms,
                    "segmentIds": [s for s in ids if fid in self.frames[s]],
                    "eventIds": [
                        e for e in fact["eventIds"] if fid in self.event_frames[e]
                    ],
                }
                for fid, ms in frames.items()
            ],
        )
