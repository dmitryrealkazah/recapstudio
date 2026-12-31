"""Опоры частей абзаца. Текст даёт модель, срез и границы — приложение."""

import json
import re

from backend.generation.dialogue import Json
from backend.generation.fact_roles import action_polarity
from backend.generation.story_memory import speaker_at, visible_fact


# @requirement REQ-FACT-001
# @requirement REQ-PLT-006
class Sources:
    def __init__(self, memory: Json):
        story = memory["story"]
        self.facts = {f["id"]: f for f in memory["facts"]}
        self.actions = {a["id"]: a for a in story["actions"]}
        self.frames = {f["frameId"]: f for f in story["frames"]}
        self.speakers = {s["segmentId"]: s["speaker"] for s in story["segments"]}
        self.events: dict[str, list[str]] = {}
        for event in story["events"]:
            for sid in event["segmentIds"]:
                self.events.setdefault(sid, []).append(event["eventId"])
        self.releases = {s["segmentId"]: s["revealedMs"] for s in story["segments"]}

    def at(self, point: Json, shown: set[str]) -> dict[str, Json]:
        through = point["throughMs"]
        options: dict[str, Json] = {}
        for key in point["selectedFactIds"]:
            f = visible_fact(self.facts[key], through, shown)
            if self.facts[key]["knowledge"] and not f["knowledge"]:
                f["kind"] = "uncertain"
            # Кадры события не доказывают содержание речи.
            refs = list(
                dict.fromkeys(
                    i
                    for role in ("speaker", "addressee", "subject", "actor")
                    for i in f["participants"][role].get("frameIds", [])
                )
            )
            options[key] = {
                "_at": max(
                    f["endMs"],
                    *(self.releases[i] for i in f["segmentIds"]),
                    *(k["sinceMs"] for k in f["knowledge"]),
                    *(self.frames[i]["timeMs"] for i in refs),
                ),
                "segmentIds": f["segmentIds"],
                "eventIds": f["eventIds"],
                "frameIds": refs,
                "status": {
                    k: f[k]
                    for k in (
                        "kind",
                        "certainty",
                        "report",
                        "relation",
                        "roles",
                        "participants",
                        "knowledge",
                    )
                    if k in f
                },
            }
        for key in point["selectedActionIds"]:
            a = self.actions[key]
            if (
                a["eventId"] not in shown
                or a["revealedMs"] > through
                or not a["frameIds"]
            ):
                raise ValueError("Нет видимого основания действия.")
            if a["basis"] == "mixed" and not a["actors"]:
                raise ValueError("У смешанного события нет опоры исполнителя.")
            options[key] = {
                "_at": a["revealedMs"],
                "segmentIds": [],
                "eventIds": [a["eventId"]],
                "frameIds": a["frameIds"],
                "status": {"kind": a["basis"], "actors": a["actors"]},
            }
        for key in point["selectedQuestionIds"]:
            speaker = speaker_at(self.speakers[key], self.frames, through)
            options[key] = {
                "_at": self.releases[key],
                "segmentIds": [key],
                "frameIds": speaker.get("frameIds", []),
                "eventIds": [i for i in self.events.get(key, []) if i in shown],
                "status": {"kind": "question", "speaker": speaker},
            }
        for key, row in options.items():
            if row["_at"] > through:
                raise ValueError("Источник ещё не раскрыт.")
            row["sourceId"] = key
            row["frames"] = []
            for fid in row["frameIds"]:
                ms = self.frames[fid]["timeMs"]
                if ms is None or ms > through:
                    raise ValueError("Кадр ещё не раскрыт.")
                row["frames"].append({"frameId": fid, "timeMs": ms})
                row["_at"] = max(row["_at"], ms)
        return dict(sorted(options.items(), key=lambda item: item[1]["_at"]))


def support(row: Json) -> Json:
    return {k: row[k] for k in ("sourceId", "segmentIds", "frameIds")}


_PERSONAL_PRONOUNS = (
    {"я", "меня", "мне", "мной", "мною", "ты", "тебя", "тебе", "тобой", "тобою"}
    | {"мы", "нас", "нам", "нами", "вы", "вас", "вам", "вами"}
    | {"он", "оно", "его", "него", "ему", "нему", "им", "ним", "нем"}
    | {"она", "ее", "нее", "ей", "ней", "ею", "нею"}
    | {"они", "их", "них", "ими", "ними"}
)


def _actors(status: Json) -> set[tuple[str, str]]:
    if "actors" in status:
        return {("id", a["characterId"]) for a in status["actors"] if a["characterId"]}
    if "participants" in status:
        if actor := status["participants"]["actor"]["characterId"]:
            return {("id", actor)}
        name = status["roles"].get("actor", "").strip().casefold()
        if name and name.replace("ё", "е") not in _PERSONAL_PRONOUNS:
            return {("name", name)}
    return set()


class ClaimOrderError(ValueError):
    """Опора следующей части раскрыта раньше предыдущей."""


class ClaimFormError(ValueError):
    """Нарушена форма одного утверждения, а не его привязка или статус."""


class AmbiguousPronoun(ClaimFormError):
    """Местоимение не подтверждено общим исполнителем двух утверждений."""


# @requirement REQ-GEN-011
def _check_text(text: str, status: Json, previous: Json | None) -> None:
    if not re.search("[А-Яа-яЁё]", text) or re.search(r'[.!?][»”"]?\s+\S', text):
        raise ClaimFormError("Ожидается одно утверждение.")
    if (
        previous
        and re.match(r"(?i)^(?:(?:а|и|но|затем|потом)\s+)*(?:он|она|они|оно)\b", text)
        and (not (actors := _actors(status)) or actors != _actors(previous["status"]))
    ):
        raise AmbiguousPronoun("При смене исполнителя нельзя продолжать местоимением.")
    check_status(text, status)


# @requirement REQ-FACT-008
def check_status(text: str, status: Json) -> None:
    """Проверка статуса и отрицания не зависит от формы и перехода между частями."""
    markers = {
        "rumor": r"(?i)\b(?:слух\w*|якобы|поговар\w*|говорят|будто)\b",
        "accusation": r"(?i)\bобвин\w*\b",
    }
    if (report := status.get("report")) and not re.search(markers[report], text):
        raise ValueError("Потерян статус сообщения.")
    action = status.get("roles", {}).get("action", "")
    if action:
        polarity = action_polarity(text, action)
        if polarity is not None and polarity != action.lower().startswith("не "):
            raise ValueError("Изменилось отрицание действия.")


# @requirement REQ-PLT-002
# @requirement REQ-FACT-008
def assemble(
    parts: list[Json], options: dict[str, Json], previous: Json | None
) -> Json:
    if not isinstance(parts, list) or not parts:
        raise ValueError("Нет утверждений.")
    claims = []
    paragraph = ""
    last = -1
    for part in parts:
        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
            raise TypeError("Нет текста утверждения.")
        source = options.get(part.get("sourceId", ""))
        raw = part["text"]
        if not source or set(part) != {"text", "sourceId"}:
            raise ValueError("Чужая опора утверждения.")
        details = source.copy()
        at = details.pop("_at")
        if at < last:
            raise ClaimOrderError("Нарушена последовательность раскрытия утверждений.")
        last = at
        text = raw.strip()
        _check_text(text, source["status"], previous)
        if paragraph:
            paragraph += " "
        start = len(paragraph)
        paragraph += text
        # Полуоткрытый интервал в кодовых точках; в JS — Array.from(text).
        previous = {**details, "text": text, "start": start, "end": len(paragraph)}
        claims.append(previous)
    return {"text": paragraph, "claims": claims}


def validate(point: Json, options: dict[str, Json], previous: Json | None) -> None:
    actual = {k: point[k] for k in ("text", "claims")}
    parts = [{"text": c["text"], "sourceId": c["sourceId"]} for c in point["claims"]]
    expected = assemble(parts, options, previous)
    if json.dumps(expected, sort_keys=True) != json.dumps(actual, sort_keys=True):
        raise ValueError("Изменились границы или опоры утверждения.")
