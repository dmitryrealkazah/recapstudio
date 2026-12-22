"""История по опубликованным отчётам, без обращения к исходникам проекта."""

import json
import re
import stat
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from backend.contracts import AnalysisSettings, ModelVersion
from backend.project import ProjectFile, validate_settings

_BUILD_ID = re.compile("[0-9a-f]{32}")


def _directory(path: Path) -> bool:
    return not path.is_junction() and stat.S_ISDIR(path.lstat().st_mode)


def _exports(project: ProjectFile) -> Path:
    root = project.path.parent
    path = root / "exports"
    if not _directory(root) or not _directory(path):
        raise ValueError("Ожидался каталог сборок проекта без ссылок")
    return path


def _file(path: Path) -> Path:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Ожидался файл версии без ссылок: {path.name}")
    return path


# @requirement REQ-OUT-008
def _timeline(path: Path, subtitles: bool) -> str | None:
    if not subtitles:
        return str(_file(path / "timeline.xml"))
    copies = (_file(p) for p in path.iterdir() if p.suffix.lower() == ".drt")
    latest = max(copies, key=lambda p: (p.lstat().st_mtime_ns, p.name), default=None)
    return str(latest) if latest else None


# @requirement REQ-HIST-002
# @requirement REQ-OUT-013
def _issue(row: dict[str, Any]) -> dict[str, object]:
    kind = row["kind"]
    if kind not in ("gap", "identity", "shortened", "subtitle"):
        raise ValueError("Неизвестный вид замечания")
    reason = row["reason"]
    # @requirement REQ-OUT-010
    if kind == "shortened":
        reason = (
            f"{reason}. Цель: {row['target_seconds']} с, "
            f"фактически: {row['actual_seconds']} с"
        )
    # @requirement REQ-OUT-004
    # @requirement REQ-OUT-006
    return {
        "kind": kind,
        "phraseId": row["phrase_id"],
        "startFrame": row["timeline"]["start"],
        "endFrame": row["timeline"]["end"],
        # @requirement REQ-HIST-003
        "startTimecode": row["start_timecode"],
        "endTimecode": row["end_timecode"],
        "reason": reason,
    }


# @requirement REQ-HIST-005
def _search_passes(data: dict[str, Any]) -> list[list[int]]:
    value = data.get("search_passes", [])
    if value == []:
        return []
    radii = (15, 30, 60, 120)
    if not isinstance(value, list) or len(value) > len(radii):
        raise ValueError("Неверные данные проходов поиска")
    phrases = data.get("phrases")
    if not isinstance(phrases, list):
        raise TypeError("Нет списка реплик для проверки проходов поиска")
    previous = len(phrases)
    for index, pair in enumerate(value):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or type(pair[0]) is not int
            or pair[0] != radii[index]
            or type(pair[1]) is not int
            or not 0 < pair[1] <= previous
            or (index == 0 and pair[1] != previous)
        ):
            raise ValueError("Неверный радиус или число реплик прохода поиска")
        previous = pair[1]
    return value


def _read(path: Path) -> tuple[datetime, dict[str, object]]:
    if not _BUILD_ID.fullmatch(path.name) or not _directory(path):
        raise ValueError("Неверная папка сборки")
    report = _file(path / "report.json")
    data = json.loads(report.read_text(encoding="utf-8"))
    if data["build_id"] != path.name:
        raise ValueError("Подменён отчёт сборки")
    published = datetime.fromisoformat(data["published_at_iso"])
    if published.tzinfo is None:
        raise ValueError("Нет часового пояса публикации")
    rate = data["fps"]
    fps = Fraction(rate["numerator"], rate["denominator"])
    if fps <= 0:
        raise ValueError("Неверная частота кадров")
    # @requirement REQ-HIST-006
    mode = data.get("mode", "narration")
    track_label = None
    if mode == "subtitles":
        duration = float(data["duration_frames"] / fps)
        _file(path / "captions.srt")
        track = data["audio_track"]
        if track is not None:
            _file(path / "film.wav")
            fields = (f"№{track['index']}", track["language"], track["title"])
            track_label = " · ".join(filter(None, fields))
    elif mode == "narration":
        duration = data["duration_samples"] / data["sample_rate_hz"]
        _file(path / "narration.wav")
    else:
        raise ValueError("Неизвестный режим сборки")
    if duration <= 0:
        raise ValueError("Неверная длительность сборки")
    # @requirement REQ-HIST-005
    settings = {**data["analysis"]}
    model = ModelVersion(**settings.pop("model"))
    validate_settings(AnalysisSettings(model=model, **settings))
    result = {
        "buildId": path.name,
        "publishedAt": data["published_at_iso"],
        "folder": str(path),
        "mode": mode,
        "durationSeconds": duration,
        "fps": str(fps),
        # @requirement REQ-HIST-004
        "totalMs": data["total_ms"],
        "stageMs": dict(data["stage_ms"]),
        "cachedPhrases": data["cached_phrases"],
        "qwenRequests": data["qwen_requests"],
        "gapFrames": data["gap_frames"],
        # @requirement REQ-HIST-005
        "radiusSeconds": data["radius_seconds"],
        "searchPasses": _search_passes(data),
        "analysis": data["analysis"],
        "readingSpeed": data["reading_speed"] if mode == "subtitles" else None,
        "lineLimit": data["line_limit"] if mode == "subtitles" else None,
        "audioTrack": track_label,
        "issues": [_issue(row) for row in data["issues"]],
        "timelineFile": _timeline(path, mode == "subtitles"),
    }
    json.dumps(result, allow_nan=False)
    return published, result


_INVALID = (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError)


# @requirement REQ-HIST-001
def folder(project: ProjectFile, build_id: str) -> Path:
    try:
        if not _BUILD_ID.fullmatch(build_id):
            raise ValueError
        path = _exports(project) / build_id
        _read(path)
        return path
    except _INVALID as exc:
        raise ValueError("Опубликованная сборка не найдена или повреждена") from exc


# @requirement REQ-HIST-001
def versions(project: ProjectFile) -> list[dict[str, object]]:
    try:
        exports = _exports(project)
    except (FileNotFoundError, ValueError):
        return []
    rows = []
    for path in exports.iterdir():
        try:
            rows.append(_read(path))
        except _INVALID:
            # Повреждение одной версии не скрывает остальные.
            continue
    rows.sort(key=lambda pair: pair[0], reverse=True)
    return [result for _, result in rows]
