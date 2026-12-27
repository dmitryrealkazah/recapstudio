"""Сопоставление сохранённых появлений одновременно по двум моделям."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from backend.cast.detect import Vector, _overlap
from backend.cast.regroup import Face, _features, _merges, _samples

type Pair = tuple[str, str]
type Views = tuple[Vector, Vector]


@dataclass
class _Transitions:
    best: float = 0
    first_track: str | None = None
    first_ms: int = 0
    repeated: bool = False

    def add(
        self, track: str, time_ms: int, stable: bool, joint: float, weaker: float
    ) -> None:
        self.best = max(self.best, joint + 0.05 * stable)
        if not stable or weaker < 0.36 or joint < 0.41:
            return
        # Границы приходят по времени. Чередование ID внутри одного трека
        # и несколько разрывов на соседних кадрах не независимы.
        if self.first_track is None:
            self.first_track, self.first_ms = track, time_ms
        elif track != self.first_track and time_ms - self.first_ms >= 1000:
            self.repeated = True


def _boundaries(
    frames: dict[int, list[Face]], seen: dict[str, set[int]], check: Callable[[], None]
) -> tuple[list[tuple[Face, Face, bool, str]], set[str]]:
    # Продолжение трека должно быть однозначным в обе стороны. При пересечении
    # рамок двух героев не даём бонус даже ближайшему из них.
    links: list[tuple[Face, Face]] = []
    starts: set[str] = set()
    ends: set[str] = set()
    tracks: dict[str, str] = {}
    internal = {key: 0 for key in seen}
    for first, second in pairwise(sorted(frames)):
        check()
        matches = []
        for a in frames[first]:
            for b in frames[second]:
                check()
                if (
                    0 < b["timeMs"] - a["timeMs"] <= 250
                    and _overlap(a["box"], b["box"]) >= 0.5
                ):
                    matches.append((a, b))
        for a, b in matches:
            if any((u is a) != (v is b) for u, v in matches):
                continue
            origin: str = a["faceId"]
            tracks[b["faceId"]] = tracks.get(origin, origin)
            x, y = a["groupId"], b["groupId"]
            if x == y:
                internal[x] += 1
                starts.add(a["faceId"])
                ends.add(b["faceId"])
            elif seen[x].isdisjoint(seen[y]):
                links.append((a, b))
    whole = {key for key, count in internal.items() if count + 1 == len(seen[key])}
    return [
        (a, b, a["faceId"] in ends or b["faceId"] in starts, tracks[b["faceId"]])
        for a, b in links
    ], whole


def _joint(s: Vector, m: Vector) -> Vector:
    # Оба сходства относятся к одной и той же паре ракурсов. Ограничиваем
    # вклад сильной модели, чтобы она не перекрыла несогласие второй.
    return np.asarray(np.minimum((s + m) * 0.5, np.minimum(s, m) + 0.10), np.float32)


def _evidence(
    left: Views, right: Views, boundary: float, reliable: bool
) -> tuple[float, bool, str] | None:
    scores = _joint(left[0] @ right[0].T, left[1] @ right[1].T)
    peak = float(scores.max())
    if max(boundary, peak) < 0.33:
        return None
    best = [scores.max(axis=i) for i in (0, 1)]
    # Для разных планов ищем хотя бы два подтверждения с каждой доступной
    # стороны. Медиана защищает от случайного совпадения в длинной группе.
    repeated = min(float(np.sort(v)[-min(2, len(v))]) for v in best)
    coverage = min(float(np.median(v)) for v in best)
    score = 0.5 * peak + 0.3 * repeated + 0.2 * coverage
    single = min(scores.shape) == 1
    confident = (
        reliable
        and coverage >= 0.30
        and repeated >= 0.37
        and score >= (0.48 if single else 0.42)
    )
    reason = "Сходство по SFace и MobileFaceNet"
    if boundary >= 0.33:
        reason = "Соседние рамки и сходство по двум моделям"
        score = max(score, boundary)
        confident |= boundary >= 0.43 and coverage >= 0.27 and repeated >= 0.27
    elif repeated >= 0.37 and not single:
        reason = "Несколько сходных образцов по двум моделям"
    return min(score, 1.0), confident, reason


def _resolve(
    candidates: dict[Pair, tuple[float, bool, str]],
    seen: dict[str, set[int]],
    transitions: dict[Pair, _Transitions],
    large: set[str],
    short_tracks: set[str],
    check: Callable[[], None],
) -> tuple[list[Pair], list[dict[str, Any]]]:
    # Учитываем и менее качественных конкурентов, не разрешая им самим
    # стать звеном автоматического объединения.
    neighbors: dict[str, dict[str, float]] = {key: {} for key in seen}
    strong: dict[str, set[str]] = {key: set() for key in seen}
    for (a, b), (score, confident, _) in candidates.items():
        check()
        neighbors[a][b] = neighbors[b][a] = score
        if confident:
            strong[a].add(b)
            strong[b].add(a)
    edges = []
    ranked = candidates.copy()
    restricted = []
    for pair, (score, confident, _) in candidates.items():
        check()
        a, b = pair
        signal = transitions.get(pair)
        repeated = signal is not None and signal.repeated
        stable = signal is not None and signal.first_track is not None
        if stable:
            # Бонус только для очереди ручной проверки, не для конкуренции.
            reason = (
                "Сходство по двум моделям на разных треках"
                if repeated
                else "Устойчивое продолжение трека по двум моделям"
            )
            ranked[pair] = (
                min(1.0, score + (0.12 if repeated else 0.07)),
                confident,
                reason,
            )
        if not confident and not repeated:
            continue
        # Не расширяем исходное множество совместимых конкурентов. При
        # слабой медиане не вытесняем даже менее близкую уверенную пару.
        if any(
            other != y
            and other not in strong[y]
            and (weight >= score - 0.04 or (not confident and other in strong[x]))
            for x, y in ((a, b), (b, a))
            for other, weight in neighbors[x].items()
        ):
            continue
        edges.append((score, a, b))
        continuous = stable and a in short_tracks and b in short_tracks
        if a not in large and b not in large and not repeated and not continuous:
            restricted.append(pair)
    merges = _merges(edges, check)
    roots = dict(merges)
    # Отменяем компоненту целиком: исключение слабого ребра до разрешения
    # конфликтов могло бы незаметно сделать другой выбор однозначным.
    rejected = {
        roots.get(a, a) for a, b in restricted if roots.get(a, a) == roots.get(b, b)
    }
    merges = [(a, b) for a, b in merges if b not in rejected]
    roots = dict(merges)
    for source, target in merges:
        seen[target].update(seen[source])
    suggestions: list[dict[str, Any]] = []
    used: set[Pair] = set()
    for a, b in sorted(ranked, key=lambda pair: -ranked[pair][0]):
        check()
        target, source = sorted((roots.get(a, a), roots.get(b, b)))
        if (source, target) in used or not seen[source].isdisjoint(seen[target]):
            continue
        score, _, reason = ranked[a, b]
        used.add((source, target))
        suggestions.append(
            {"id": source, "targetId": target, "score": score, "reason": reason}
        )
        if len(suggestions) == 30:
            break
    return merges, suggestions


# @requirement REQ-CAST-002
# @requirement REQ-CAST-005
def compare(
    groups: dict[str, list[Face]],
    sface: tuple[Path, Path],
    mobile: Path,
    stop: Event,
    progress: Callable[[int, int], None],
) -> tuple[list[Pair], list[dict[str, Any]]]:
    """Вернуть решения по ID, не меняя каталог и не сохраняя признаки."""

    def check() -> None:
        if stop.is_set():
            raise InterruptedError("Повторное сопоставление отменено")

    check()
    ids = sorted(key for key, rows in groups.items() if rows)
    if len(ids) < 2:
        return [], []
    frames: dict[int, list[Face]] = {}
    seen: dict[str, set[int]] = {}
    samples: dict[str, list[Face]] = {}
    needed: dict[str, Face] = {}
    reliable: set[str] = set()
    large: set[str] = set()
    short: set[str] = set()
    for key in ids:
        rows = sorted(groups[key], key=lambda f: f["frame"])
        if rows[-1]["timeMs"] - rows[0]["timeMs"] <= 2000:
            short.add(key)
        seen[key] = {row["frame"] for row in rows}
        for row in rows:
            check()
            frames.setdefault(row["frame"], []).append(row)
        good = [row for row in rows if row["quality"] >= 0.1]
        if good:
            reliable.add(key)
        if any(row["quality"] >= 0.15 for row in good):
            large.add(key)
        samples[key] = _samples(good or rows)
        needed.update((row["faceId"], row) for row in samples[key])
    links, whole = _boundaries(frames, seen, check)
    for a, b, _, _ in links:
        needed[a["faceId"]] = a
        needed[b["faceId"]] = b

    count = 2 * len(needed)
    total = count + len(ids)
    progress(0, total)
    check()
    cv = import_module("cv2")
    cv.setNumThreads(2)

    def extract(paths: tuple[Path, Path] | Path, offset: int) -> dict[str, Vector]:
        vectors = {}
        for row, vector in _features(cv, paths, iter(needed.values()), check):
            vectors[row["faceId"]] = vector
            progress(offset + len(vectors), total)
            check()
        return vectors

    s = extract(sface, 0)
    m = extract(mobile, len(needed))
    views: dict[str, Views] = {}
    for key, sample in samples.items():
        check()
        views[key] = (
            np.stack([s[row["faceId"]] for row in sample]),
            np.stack([m[row["faceId"]] for row in sample]),
        )
    adjacent: dict[Pair, _Transitions] = {}
    for a, b, stable, track in links:
        check()
        u, v = a["faceId"], b["faceId"]
        x, y = sorted((a["groupId"], b["groupId"]))
        sf, mf = s[u] @ s[v], m[u] @ m[v]
        adjacent.setdefault((x, y), _Transitions()).add(
            track, a["timeMs"], stable, float(_joint(sf, mf)), float(min(sf, mf))
        )
    candidates = {}
    for i, x in enumerate(ids):
        for y in ids[i + 1 :]:
            check()
            if not seen[x].isdisjoint(seen[y]):
                continue
            evidence = _evidence(
                views[x],
                views[y],
                adjacent[x, y].best if (x, y) in adjacent else 0,
                x in reliable and y in reliable,
            )
            if evidence and evidence[0] >= 0.33:
                candidates[x, y] = evidence
        if i + 1 < len(ids):
            progress(count + i + 1, total)
    result = _resolve(candidates, seen, adjacent, large, short & whole, check)
    check()
    progress(total, total)
    check()
    return result
