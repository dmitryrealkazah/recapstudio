"""Подтверждение полной сетки PTS перед анализом фильма."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from threading import Event

from backend.cache.files import Files
from backend.project import AdmittedVideo, Film, ProjectFile, video

# Менять версию вместе с правилами проверки в video.py.
_DETECTOR = "ffprobe-packet-pts-v1"
_FORMAT = "sorted-json-integers-v1"


# @requirement REQ-CACHE-003
def _key(film: Film) -> str:
    inputs = (_FORMAT, _DETECTOR, "count_packets", "half-tick", asdict(film))
    data = json.dumps(inputs, sort_keys=True, default=str).encode()
    return "pts-" + sha256(data).hexdigest()


def _check(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Проверка видео отменена")


# @requirement REQ-PRJ-003
# @requirement REQ-CACHE-007
def admit(project: ProjectFile, stop: Event) -> AdmittedVideo:
    _check(stop)
    path = project.draft.film
    if path is None:
        raise ValueError("Выберите MKV для сборки")
    files = Files(project)
    files.index()
    pending: str | None = None

    def read_pts(path: Path, film: Film) -> tuple[int, ...]:
        nonlocal pending
        _check(stop)
        key = _key(film)
        raw = files.get(key)
        if raw is not None:
            try:
                values = json.loads(raw)
                if isinstance(values, list):
                    pts = video._validate_pts(film, values)
                    if tuple(values) == pts:
                        _check(stop)
                        return pts
            except (ValueError, RecursionError):
                pass
        pending = key
        pts = video._read_pts(path, film, stop)
        _check(stop)
        return pts

    result = video._admit_video(path, read_pts, stop=stop)
    _check(stop)
    if pending is not None:
        files.put(pending, json.dumps(result.pts).encode(), stop=stop)
    _check(stop)
    return result
