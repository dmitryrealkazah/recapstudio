"""Каталог из кэша и журнал решений для точного набора обнаружений."""

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any

from backend.cache.files import Files, _header, _owned, project_lock
from backend.contracts.generation import Segment, SpeechSource, Transcript
from backend.generation.transcription import _film_info
from backend.project import ProjectFile

_VERSION = "yunet-sface-v1"
type Face = dict[str, Any]
type Fields = dict[str, object]


def _encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def film_key(project: ProjectFile) -> str:
    film = project.draft.film
    if film is None or not film.is_file():
        raise ValueError("Укажите доступный MKV")
    info, changed = _film_info(film)
    identity = (
        _VERSION,
        project.project_id.hex,
        str(film),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        changed,
    )
    return "cast-" + sha256(_encode(identity)).hexdigest()


def save(
    project: ProjectFile,
    key: str,
    faces: list[Face],
    stop: Event,
    publish: Callable[[Path, Path], None],
) -> None:
    if key != film_key(project):
        raise ValueError("MKV изменился")
    files = Files(project)
    files.index()
    seen: set[str] = set()
    rows = []
    for item in faces:
        if stop.is_set():
            raise InterruptedError("Запись каталога отменена")
        face = {
            k: item[k]
            for k in ("faceId", "groupId", "frame", "timeMs", "box", "quality", "jpeg")
        }
        if (
            not re.fullmatch(r"P[0-9]+", face["groupId"])
            or not re.fullmatch(r"f[0-9]+:[0-9]+", face["faceId"])
            or not face["faceId"].startswith(f"f{face['frame']}:")
            or face["faceId"] in seen
        ):
            raise ValueError("Неверный или повторный идентификатор лица")
        seen.add(face["faceId"])
        rows.append(face)
    rows.sort(key=lambda f: (f["timeMs"], f["faceId"]))

    def checked(tmp: Path, path: Path) -> None:
        if key != film_key(project):
            raise ValueError("MKV изменился")
        publish(tmp, path)

    files.put(key, _encode(rows), stop=stop, publish=checked)


def _sample(face: Face) -> Face:
    return {k: face[k] for k in ("faceId", "timeMs", "jpeg")}


def _name(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value.isprintable()
        or "<" in value
        or ">" in value
    ):
        raise ValueError("Недопустимое имя персонажа")
    return value.strip()


@dataclass
class _Group:
    id: str
    name: str = ""
    excluded: bool = False
    faces: dict[str, Face] = field(default_factory=dict)
    manual_name: bool = False
    evidence: list[Face] = field(default_factory=list)

    def clear_analysis(self) -> None:
        if not self.manual_name:
            self.name = ""
        self.evidence = []

    def ordered(self) -> list[Face]:
        return sorted(self.faces.values(), key=lambda f: (f["timeMs"], f["faceId"]))

    def summary(self) -> dict[str, Any]:
        rows = self.ordered()
        # По лучшему образцу из каждой части хронологического ряда.
        n = len(rows)
        parts = min(n, 5)
        samples = []
        for i in range(parts):
            chunk = rows[i * n // parts : (i + 1) * n // parts]
            samples.append(_sample(max(chunk, key=lambda f: f["quality"])))
        return {
            "id": self.id,
            "name": self.name,
            **({"autoName": True} if self.name and not self.manual_name else {}),
            **({"evidence": self.evidence} if self.evidence else {}),
            "excluded": self.excluded,
            "firstMs": rows[0]["timeMs"],
            "count": n,
            "samples": samples,
        }


def _journal(path: Path) -> bytes:
    try:
        if _owned(path, path.name) is None:
            raise ValueError(f"Не подтверждена принадлежность файла: {path}")
        data = path.read_bytes()
    except FileNotFoundError:
        return b""
    header = _header(path.name)
    body = data[len(header) + 32 :]
    if not body or data != header + sha256(header + body).digest() + body:
        raise ValueError(f"Повреждены правки персонажей: {path}")
    return body


@dataclass
class _Cast:
    path: Path
    journal: bytes
    groups: dict[str, _Group] = field(default_factory=dict)
    last_id: int = 0
    manual: bool = False
    suggestions: list[Face] = field(default_factory=list)
    profiles: bool = False
    dialogues: Face | None = None

    @property
    def can_regroup(self) -> bool:
        return (
            len(self.groups) > 1
            and not self.manual
            and not any(g.name or g.evidence for g in self.groups.values())
        )

    @property
    def version(self) -> str:
        return sha256(self.path.name.encode() + self.journal).hexdigest()

    def catalog(self) -> dict[str, Any]:
        groups = [g.summary() for g in self.groups.values()]
        groups.sort(key=lambda g: (-g["count"], g["firstMs"], g["id"]))
        # @requirement REQ-CAST-010
        extra: dict[str, Any] = {}
        if self.dialogues:
            speakers = [
                dict(row, name=self.group(row["faceId"]).name if row["faceId"] else "")
                for row in self.dialogues["speakers"]
            ]
            extra["dialogues"] = dict(self.dialogues, speakers=speakers)
        return {
            **extra,
            "castId": self.version,
            "groups": groups,
            **({"suggestions": self.suggestions} if self.suggestions else {}),
            **({"canRegroup": self.can_regroup} if groups else {}),
        }

    def group(self, value: object) -> _Group:
        if not isinstance(value, str) or value not in self.groups:
            raise ValueError("Неизвестный персонаж")
        return self.groups[value]

    # @requirement REQ-CAST-011
    def clear_dialogues(self) -> None:
        self.dialogues = None
        for pair in self.suggestions:
            pair.pop("voiceSupport", None)

    # @requirement REQ-CAST-011
    def respect_manual_names(self, suggestions: list[Face]) -> None:
        for pair in suggestions:
            if not pair.get("voiceSupport"):
                continue
            left = self.group(pair["id"])
            right = self.group(pair["targetId"])
            if (
                left.manual_name
                and right.manual_name
                and left.name
                and right.name
                and left.name.casefold() != right.name.casefold()
            ):
                pair.pop("voiceSupport")

    # @requirement REQ-CAST-009
    def invalidate(self, changed: set[str]) -> None:
        self.suggestions = [
            pair
            for pair in self.suggestions
            if pair["id"] not in changed and pair["targetId"] not in changed
        ]
        # Профиль может опираться на третью группу вне сцены знакомства.
        for group in self.groups.values():
            if (
                self.profiles
                or self.dialogues is not None
                or group.id in changed
                or any(
                    not changed.isdisjoint(row.get("conflictingIds", []))
                    for row in group.evidence
                )
                or any(
                    row[role] in changed
                    for row in group.evidence
                    for role in ("speaker", "addressee", "subject")
                )
            ):
                group.clear_analysis()
        self.clear_dialogues()

    # @requirement REQ-CAST-004
    def apply(self, fields: Fields, *, automatic: bool = False) -> None:
        if not automatic:
            self.manual = True
        args = fields.copy()
        source = self.group(args.pop("id", None))
        action = args.pop("action", None)
        if action == "rename":
            source.name = _name(args.pop("name", None))
            source.manual_name = True
            source.evidence = []
            self.respect_manual_names(self.suggestions)
        elif action == "exclude":
            excluded = args.pop("excluded", None)
            if not isinstance(excluded, bool):
                raise ValueError("Укажите, исключён ли персонаж")
            if source.excluded != excluded:
                self.invalidate({source.id})
                source.excluded = excluded
        elif action in ("merge", "move", "split"):
            ids = list(source.faces) if action == "merge" else args.pop("faceIds", None)
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(i, str) and i in source.faces for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("Неверный выбор лиц")
            if action == "split":
                if len(ids) == len(source.faces):
                    raise ValueError("Оставьте хотя бы одно лицо в исходной группе")
                self.last_id += 1
                target = _Group(f"P{self.last_id:03}")
                self.groups[target.id] = target
            else:
                target = self.group(args.pop("targetId", None))
                if source is target:
                    raise ValueError("Выберите другого персонажа")
            # @requirement REQ-CAST-008
            if not automatic:
                self.invalidate({source.id, target.id})
            if source.manual_name and not source.name:
                target.manual_name = True
            for i in ids:
                target.faces[i] = source.faces.pop(i)
                target.faces[i]["groupId"] = target.id
            if not source.faces:
                del self.groups[source.id]
        else:
            raise ValueError("Неизвестная правка персонажа")
        if args:
            raise ValueError("Лишние параметры правки")

    # @requirement REQ-CAST-009
    def replay(self, operation: dict[str, Any]) -> None:
        if "names" in operation:
            self.clear_dialogues()
            self.dialogues = operation.get("dialogues")
            if self.dialogues:
                supported = {tuple(pair) for pair in operation["voiceSupport"]}
                for pair in self.suggestions:
                    if (pair["id"], pair["targetId"]) in supported:
                        pair["voiceSupport"] = True
                self.respect_manual_names(self.suggestions)
            self.profiles = operation.get("profiles", False)
            for gid, decision in operation["names"].items():
                group = self.group(gid)
                group.name = decision["name"]
                group.evidence = []
                for item in decision["evidence"]:
                    row = item.copy()
                    row["jpeg"] = group.faces[row.pop("faceId")]["jpeg"]
                    group.evidence.append(row)
        elif "regroup" in operation:
            self.clear_dialogues()
            for source, target in operation["regroup"]:
                self.apply(
                    {"action": "merge", "id": source, "targetId": target},
                    automatic=True,
                )
            # @requirement REQ-CAST-002
            self.suggestions = operation.get("suggestions", [])
            for pair in self.suggestions:
                if self.group(pair["id"]) is self.group(pair["targetId"]):
                    raise ValueError("Предложение относится к одной группе")
        else:
            self.apply(operation)


# @requirement REQ-CAST-005
def _snapshot(project: ProjectFile) -> tuple[_Cast, list[Face]] | None:
    if project.draft.film is None or not project.draft.film.is_file():
        return None
    key = film_key(project)
    files = Files(project)
    files.index()
    data = files.get(key)
    if data is None:
        return None
    # Кодирование миниатюры и оценка качества меняют образцы, но не
    # принадлежность обнаружения. Порядок строк нормализован в save.
    faces: list[Face] = json.loads(data)
    digest = sha256(key.encode())
    for face in faces:
        digest.update(
            _encode([face[k] for k in ("groupId", "faceId", "frame", "timeMs", "box")])
        )
    path = project.path.with_name(
        f"recap-{project.project_id.hex}-cast-{digest.hexdigest()}.edits"
    )
    for source in (project.draft.film, project.draft.csv):
        if source is not None and source.resolve() == path:
            raise ValueError("Файл правок совпадает с исходником")
    if key != film_key(project):
        return None
    return _Cast(path, _journal(path)), faces


def _load(project: ProjectFile) -> _Cast | None:
    snapshot = _snapshot(project)
    if snapshot is None:
        return None
    result, faces = snapshot
    for face in faces:
        gid = face["groupId"]
        if gid not in result.groups:
            result.groups[gid] = _Group(gid)
            result.last_id = max(result.last_id, int(gid[1:]))
        result.groups[gid].faces[face["faceId"]] = face
    if result.journal:
        for operation in json.loads(result.journal):
            result.replay(operation)
    return result


# @requirement REQ-CAST-003
def catalog(project: ProjectFile) -> dict[str, Any] | None:
    result = _load(project)
    return result.catalog() if result else None


def cast_id(project: ProjectFile) -> str | None:
    snapshot = _snapshot(project)
    return snapshot[0].version if snapshot else None


def _current(project: ProjectFile, version: object) -> _Cast:
    result = _load(project)
    if not result or version != result.version:
        raise ValueError("Каталог устарел, обновите персонажей")
    return result


def page(project: ProjectFile, fields: Fields) -> dict[str, Any]:
    result = _current(project, fields.get("castId"))
    offset = fields.get("offset")
    if (
        type(offset) is not int
        or offset < 0
        or set(fields) != {"castId", "id", "offset"}
    ):
        raise ValueError("Неверные параметры страницы")
    rows = result.group(fields["id"]).ordered()
    return {
        "faces": [_sample(f) for f in rows[offset : offset + 48]],
        "total": len(rows),
    }


_edit_lock = project_lock


def edit(project: ProjectFile, fields: Fields) -> dict[str, Any]:
    with _edit_lock(project):
        operation = fields.copy()
        result = _current(project, operation.pop("castId", None))
        result.apply(operation)
        _append(project, result, operation)
        return result.catalog()


def _append(
    project: ProjectFile,
    result: _Cast,
    operation: Fields,
    publish: Callable[[Path, Path], None] | None = None,
) -> None:
    history = json.loads(result.journal or b"[]")
    history.append(operation)
    body = _encode(history)
    path = result.path
    header = _header(path.name)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "decisions"
        tmp.write_bytes(header + sha256(header + body).digest() + body)
        if cast_id(project) != result.version:
            raise ValueError("Каталог устарел, обновите персонажей")
        if publish:
            publish(tmp, path)
        elif result.journal:
            os.replace(tmp, path)
        elif os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    result.journal = body


# @requirement REQ-CAST-007
# @requirement REQ-CAST-008
def _decisions(result: _Cast, names: dict[str, Face]) -> dict[str, Face]:
    changes = {}
    if names.keys() - result.groups.keys():
        raise ValueError("Неизвестный персонаж")
    for gid, group in result.groups.items():
        if group.manual_name:
            continue
        empty: Face = {"name": "", "evidence": []}
        decision = empty if group.excluded else names.get(gid, empty)
        name = _name(decision["name"])
        if name == group.name and decision["evidence"] == group.evidence:
            continue
        refs = []
        samples = {(f"f{f['frame']}", f["jpeg"]): fid for fid, f in group.faces.items()}
        for item in decision["evidence"]:
            row = item.copy()
            fid = samples.get((row["frameId"], row.pop("jpeg")))
            if fid is None:
                raise ValueError("Кадр основания не принадлежит персонажу")
            refs.append(dict(row, faceId=fid))
        changes[gid] = {"name": name, "evidence": refs}
    return changes


# @requirement REQ-CAST-005
def automate(
    project: ProjectFile,
    version: str,
    publish: Callable[[Path, Path], None],
    *,
    names: dict[str, Face] | None = None,
    merges: list[tuple[str, str]] | None = None,
    suggestions: list[Face] | None = None,
    profiles: bool = False,
    dialogues: Face | None = None,
) -> None:
    with _edit_lock(project):
        result = _current(project, version)
        if merges is not None:
            if not result.can_regroup:
                raise ValueError(
                    "Повторное сопоставление недоступно для этого каталога"
                )
            if (
                not result.dialogues
                and not merges
                and (suggestions or []) == result.suggestions
            ):
                return
            operation: Fields = {"regroup": merges}
            if suggestions:
                operation["suggestions"] = suggestions
        elif names is not None:
            changes = _decisions(result, names)
            if dialogues and suggestions:
                suggestions = [pair.copy() for pair in suggestions]
                result.respect_manual_names(suggestions)
            if (
                not changes
                and dialogues == result.dialogues
                and (dialogues is None or suggestions == result.suggestions)
                and (
                    profiles == result.profiles
                    or not any(g.evidence for g in result.groups.values())
                )
            ):
                return
            operation = {"names": changes, "profiles": profiles}
            if dialogues:
                operation["dialogues"] = dialogues
                operation["voiceSupport"] = [
                    [pair["id"], pair["targetId"]]
                    for pair in suggestions or []
                    if pair.get("voiceSupport")
                ]
        else:
            return
        result.replay(operation)
        _append(project, result, operation, publish)


# @requirement REQ-CAST-006
def annotations(project: ProjectFile) -> tuple[str, dict[int, list[Face]]]:
    return _annotations(_load(project))


def _annotations(result: _Cast | None) -> tuple[str, dict[int, list[Face]]]:
    if not result:
        raise ValueError("Сначала распознайте персонажей")
    frames: dict[int, list[Face]] = {}
    for group in result.groups.values():
        if not group.excluded:
            for face in group.faces.values():
                frames.setdefault(face["frame"], []).append(
                    {"id": group.id, "name": group.name, "box": face["box"]}
                )
    if not frames:
        raise ValueError("Нет персонажей для пересказа")
    return result.version, frames


@dataclass(frozen=True)
class StorySpeech:
    model: str
    sources: dict[str, SpeechSource]


# @requirement REQ-CAST-010
def direct_face(row: Face, frame_groups: dict[str, set[str]]) -> str:
    """Одна проверка прямой опоры для имён и последующего восстановления сюжета."""
    gid = row.get("faceId")
    if (
        isinstance(gid, str)
        and gid
        and row.get("basis") == "direct"
        and row.get("status") == "candidate"
        and row.get("observedFaceId", gid) == gid
        and any(gid in frame_groups.get(key, set()) for key in row.get("frameIds", []))
    ):
        return gid
    return ""


# @requirement REQ-FACT-012
# @requirement REQ-FACT-013
def _source(
    result: _Cast, segment: Segment, row: Face, frame_groups: dict[str, set[str]]
) -> SpeechSource | None:
    if any(row.get(k) != v for k, v in segment.items()):
        return None
    reason = row.get("reason")
    frames = row.get("frameIds")
    if (
        not isinstance(reason, str)
        or not isinstance(frames, list)
        or not all(isinstance(key, str) for key in frames)
    ):
        return None
    basis = row.get("basis")
    gid = row.get("faceId")
    name = ""
    if basis in ("direct", "profile"):
        group = result.groups.get(gid) if isinstance(gid, str) else None
        if not group or group.excluded or row.get("status") != "candidate":
            return None
        if basis == "direct" and not direct_face(row, frame_groups):
            return None
        name = group.name
    elif basis not in ("unknown", "narrator") or gid or row.get("status") != basis:
        return None
    return SpeechSource(
        **segment,
        basis=basis,
        faceId=gid or "",
        name=name,
        reason=reason,
        frameIds=frames,
    )


# @requirement REQ-CAST-010
# @requirement REQ-FACT-010
def story_sources(
    project: ProjectFile, speech: Transcript
) -> tuple[tuple[str, dict[int, list[Face]]], StorySpeech | None]:
    # Один снимок лиц и журнала: замена MKV или состава обнаружений меняет путь
    # журнала, правки групп отзывают dialogues, а переименование меняет только имя.
    result = _load(project)
    catalog = _annotations(result)
    saved = result.dialogues if result else None
    # У старых записей дорожка задана UUID расшифровки: read_transcript_by_id
    # проверяет ключ MKV, дорожки и модели перед передачей speech.
    if (
        not result
        or not saved
        or type(speech.get("streamIndex")) is not int
        or saved.get("transcriptId") != speech["transcriptId"]
        or saved.get("streamIndex", speech["streamIndex"]) != speech["streamIndex"]
        or saved.get("voiceModel") not in ("tracks", "community")
    ):
        return catalog, None
    rows = saved.get("speakers")
    if not isinstance(rows, list) or len(rows) != len(speech["segments"]):
        return catalog, None
    sources = {}
    direct: dict[tuple[str, str], list[Face]] = {}
    profiles: set[tuple[str, str]] = set()
    frame_groups = {
        f"f{i}": {face["id"] for face in faces} for i, faces in catalog[1].items()
    }
    for segment, row in zip(speech["segments"], rows, strict=True):
        # Профиль опирается на другие фразы, нельзя смешивать версии по частям.
        if not isinstance(row, dict) or not (
            source := _source(result, segment, row, frame_groups)
        ):
            return catalog, None
        sources[segment["segmentId"]] = source
        voice = row.get("voice")
        if source["basis"] == "profile" and (not isinstance(voice, str) or not voice):
            return catalog, None
        if isinstance(voice, str) and voice:
            pair = (voice, source["faceId"])
            if source["basis"] == "direct":
                direct.setdefault(pair, []).append(row)
            elif source["basis"] == "profile":
                profiles.add(pair)
    if profiles:
        from backend.generation.voice_profiles import repeated

        # Проверяем только опоры уже принятого переноса. Выбросы с observedFaceId
        # и basis=unknown не подтверждают и не отменяют решение всей дорожки.
        if any(not repeated(direct.get(pair, [])) for pair in profiles):
            return catalog, None
    return catalog, StorySpeech(saved["voiceModel"], sources)
