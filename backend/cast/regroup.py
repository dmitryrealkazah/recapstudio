"""Повторное сопоставление выровненных лиц без чтения кадров фильма."""

from base64 import b64decode
from collections.abc import Callable, Iterator
from importlib import import_module
from itertools import batched, pairwise
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from backend.cast.detect import Vector, _overlap
from backend.project import ProjectFile

type Face = dict[str, Any]


def _image(cv: Any, face: Face) -> Any:
    data = np.frombuffer(b64decode(face["jpeg"], validate=True), np.uint8)
    image = cv.imdecode(data, cv.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError("Не удалось прочитать миниатюру лица")
    return image


def _feature(cv: Any, model: Any, face: Face) -> Vector:
    vector = np.array(model.feature(_image(cv, face)), dtype=np.float32).reshape(-1)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length == 0:
        raise ValueError("SFace не вернул признаки лица")
    return vector / length


# @requirement REQ-CAST-002
def _mobile_features(
    cv: Any, path: Path, faces: Iterator[Face], check: Callable[[], None]
) -> Iterator[tuple[Face, Vector]]:
    try:
        ort = import_module("onnxruntime")
    except ImportError as exc:
        raise ValueError("Для MobileFaceNet установите зависимости speech") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    for pair in batched(faces, 2):
        inputs: dict[str, Vector] = {}
        for i, face in enumerate(pair, 1):
            check()
            image = _image(cv, face)
            if image.shape != (112, 112, 3):
                raise ValueError("Для MobileFaceNet нужно выровненное лицо 112×112")
            rgb = image[:, :, ::-1].transpose(2, 0, 1)
            tensor = np.ascontiguousarray(rgb[None], np.float32)
            tensor /= 255
            inputs[f"img{i}"] = tensor
        # У последнего одиночного лица дублируем вход, но не результат.
        if len(pair) == 1:
            inputs["img2"] = inputs["img1"]
        check()
        (output,) = session.run(["embeddings"], inputs)
        check()
        vectors = np.asarray(output, dtype=np.float32)
        if vectors.shape != (2, 128):
            raise ValueError("Неверная форма признаков MobileFaceNet")
        for face, vector in zip(pair, vectors[: len(pair)], strict=True):
            check()
            length = np.linalg.norm(vector)
            if not np.isfinite(length) or length == 0:
                raise ValueError("MobileFaceNet не вернул признаки лица")
            yield face, vector / length


def _features(
    cv: Any,
    paths: tuple[Path, Path] | Path,
    faces: Iterator[Face],
    check: Callable[[], None],
) -> Iterator[tuple[Face, Vector]]:
    check()
    if isinstance(paths, Path):
        yield from _mobile_features(cv, paths, faces, check)
        return
    model = cv.FaceRecognizerSF.create(
        framework="onnx",
        bufferModel=np.frombuffer(paths[1].read_bytes(), np.uint8),
        bufferConfig=b"",
    )
    for row in faces:
        check()
        yield row, _feature(cv, model, row)


def _samples(rows: list[Face]) -> list[Face]:
    # Не даём длинному непрерывному появлению вытеснить все прочие ракурсы.
    n = len(rows)
    parts = min(n, 12)
    return [
        max(rows[i * n // parts : (i + 1) * n // parts], key=lambda f: f["quality"])
        for i in range(parts)
    ]


def _score(left: Vector, right: Vector, adjacent: float) -> float:
    # Каждый образец ищет свой ракурс в другой группе. Одного удачного
    # совпадения недостаточно, если остальные образцы противоречат ему.
    if len(left) == len(right) == 1:
        similarity = float(left[0] @ right[0])
        return similarity if adjacent or similarity >= 0.55 else 0
    scores = left @ right.T
    best = [scores.max(axis=i) for i in (0, 1)]
    if any(np.count_nonzero(matches >= 0.38) <= len(matches) // 2 for matches in best):
        return 0
    support = min(float(matches.mean()) for matches in best)
    if support < 0.38:
        return 0
    if adjacent:
        return max(support, adjacent)
    return support if support >= (0.55 if min(scores.shape) == 1 else 0.46) else 0


# @requirement REQ-CAST-002
def _merges(
    edges: list[tuple[float, str, str]], check: Callable[[], None]
) -> list[tuple[str, str]]:
    # Полная связь: каждая исходная группа должна иметь собственное
    # подтверждение со всеми участниками другой компоненты. В частности,
    # отсутствие ребра из-за общего кадра нельзя обойти цепочкой слияний.
    candidates: dict[str, dict[str, float]] = {}
    for score, a, b in edges:
        check()
        candidates.setdefault(a, {})[b] = score
        candidates.setdefault(b, {})[a] = score
    # Не выбираем по порядку ID между почти равными, но несовместимыми
    # кандидатами (например, двумя похожими героями в одном кадре).
    neighbors: dict[str, set[str]] = {key: set() for key in candidates}
    for score, a, b in edges:
        check()
        if any(
            other != y and weight >= score - 0.03 and other not in candidates[y]
            for x, y in ((a, b), (b, a))
            for other, weight in candidates[x].items()
        ):
            continue
        neighbors[a].add(b)
        neighbors[b].add(a)
    members = {key: {key} for key in neighbors}
    for _, a, b in sorted(edges, reverse=True):
        check()
        left, right = members[a], members[b]
        if left is right or not all(right <= neighbors[key] for key in left):
            continue
        combined = left | right
        for key in combined:
            members[key] = combined
    return [
        (key, min(component))
        for key, component in sorted(members.items())
        if key != min(component)
    ]


# @requirement REQ-CAST-002
# @requirement REQ-CAST-005
def regroup(
    project: ProjectFile,
    groups: dict[str, list[dict[str, Any]]],
    paths: tuple[Path, Path] | Path,
    stop: Event,
    progress: Callable[[int, int], None],
) -> list[tuple[str, str]]:
    """Вернуть только ID; проверка версии и решений автора остаётся у store."""

    def check() -> None:
        if stop.is_set():
            raise InterruptedError("Повторное сопоставление отменено")

    check()
    ids = sorted(key for key, rows in groups.items() if rows)
    if len(ids) < 2:
        return []
    frames: dict[int, list[Face]] = {}
    seen: dict[str, set[int]] = {}
    selected: dict[str, list[Face]] = {}
    needed: dict[str, Face] = {}
    reliable: set[str] = set()
    for key in ids:
        check()
        rows = sorted(groups[key], key=lambda f: f["frame"])
        seen[key] = {row["frame"] for row in rows}
        for row in rows:
            check()
            frames.setdefault(row["frame"], []).append(row)
        selected[key] = _samples(rows)
        needed.update((row["faceId"], row) for row in selected[key])
        # Уверенность детектора × корень из доли кадра, занятой лицом.
        if any(row["quality"] >= 0.1 for row in selected[key]):
            reliable.add(key)

    # Соседство проверяем по всей сетке, а не только по лучшим ракурсам.
    pairs: list[tuple[Face, Face]] = []
    for first, second in pairwise(sorted(frames)):
        check()
        for a in frames[first]:
            for b in frames[second]:
                check()
                if (
                    a["groupId"] == b["groupId"]
                    or not 0 < b["timeMs"] - a["timeMs"] <= 250
                    or _overlap(a["box"], b["box"]) < 0.5
                    or not seen[a["groupId"]].isdisjoint(seen[b["groupId"]])
                ):
                    continue
                pairs.append((a, b))
                needed[a["faceId"]] = a
                needed[b["faceId"]] = b

    count = len(needed)
    total = count + len(ids)
    progress(0, total)
    check()
    cv = import_module("cv2")
    cv.setNumThreads(2)
    features: dict[str, Vector] = {}
    for row, vector in _features(cv, paths, iter(needed.values()), check):
        features[row["faceId"]] = vector
        progress(len(features), total)
    samples: dict[str, Vector] = {}
    for key, sample in selected.items():
        check()
        samples[key] = np.stack([features[row["faceId"]] for row in sample])

    adjacent: dict[tuple[str, str], float] = {}
    for a, b in pairs:
        check()
        similarity = float(features[a["faceId"]] @ features[b["faceId"]])
        if similarity >= 0.43:
            x, y = sorted((a["groupId"], b["groupId"]))
            adjacent[x, y] = max(adjacent.get((x, y), 0), similarity)

    edges = []
    for i, x in enumerate(ids):
        check()
        for y in ids[i + 1 :]:
            check()
            if seen[x].isdisjoint(seen[y]):
                score = _score(samples[x], samples[y], adjacent.get((x, y), 0))
                if score:
                    edges.append((score, x, y))
        if i + 1 < len(ids):
            progress(count + i + 1, total)
    check()
    # Не убираем конкурентов до разрешения неоднозначности. Качество
    # может только отменить уже выбранную компоненту, не создать новую.
    chosen = _merges(edges, check)
    roots = dict(chosen)
    rejected: set[str] = set()
    # Благодаря полной связи в edges есть каждая пара внутри компоненты,
    # в том числе пары, не содержащие её итоговый ID.
    for _, x, y in edges:
        check()
        root = roots.get(x, x)
        if root != roots.get(y, y):
            continue
        if (x not in reliable or y not in reliable) and (x, y) not in adjacent:
            rejected.add(root)
    result = [(source, root) for source, root in chosen if root not in rejected]
    check()
    progress(total, total)
    check()
    return result
