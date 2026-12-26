"""Детали спорного события из исходных, а не размеченных кадров."""

from base64 import b64encode
from contextlib import closing
from dataclasses import dataclass
from math import ceil, cos, floor, radians, sin, ulp
from threading import Event
from typing import TYPE_CHECKING

from backend.generation.detail_ocr import recognize
from backend.generation.dialogue import Json, _check
from backend.generation.story_frames import _time_ms
from backend.project import ProjectFile
from backend.project.admission import admit
from backend.shots import _THRESHOLD, _check_film, _difference
from backend.shots.decode import decode

if TYPE_CHECKING:
    from cv2.typing import MatLike


def _validate(region: Json) -> None:
    if (
        set(region) == {"x", "y", "width", "height"}
        and all(type(v) in (float, int) and 0 <= v <= 1 for v in region.values())
        and 0 < region["width"]
        and region["x"] + region["width"] <= 1
        and 0 < region["height"]
        and region["y"] + region["height"] <= 1
    ):
        return
    raise ValueError("Укажите непустую область внутри кадра.")


def _snap(pixel: float) -> float:
    # Сложение координат и масштабирование могут сдвинуть целую границу.
    nearest = round(pixel)
    return nearest if abs(pixel - nearest) <= 2 * ulp(pixel) else pixel


def _lines(gray: "MatLike") -> tuple[int, int] | None:
    """Ищем рядом несколько плотных строк из мелких пятен сходной высоты."""
    import cv2
    import numpy as np

    scale = min(1.0, 1600 / max(gray.shape[:2]))
    if scale < 1:
        h, w = gray.shape[:2]
        gray = cv2.resize(
            gray,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 17, 10
    )
    _, _, stats, centers = cv2.connectedComponentsWithStats(ink)
    widths, heights, areas = stats[1:, 2:].T
    letters = (
        (widths >= 2)
        & (widths <= heights * 2)
        & (areas >= 5)
        & (areas < widths * heights * 0.95)
    )
    best = 0.0
    point = None
    # Для каждой полосы ищем параллельную в 1–3 высотах буквы.
    parallel = np.ones((13, 1), np.uint8)
    parallel[5:8] = 0
    for size in (5, 10, 20, 40):
        x, y = centers[1:][
            letters & (heights >= size * 0.6) & (heights <= size * 1.5)
        ].T
        if len(x) < 10:
            continue
        # Поворачиваем только центры символов, не растровое изображение.
        # Шаг сетки — половина высоты буквы.
        for angle in range(-60, 61, 5):
            c, s = cos(radians(angle)), sin(radians(angle))
            u = np.rint((x * c + y * s) * 2 / size).astype(np.int32)
            v = np.rint((y * c - x * s) * 2 / size).astype(np.int32)
            u -= u.min()
            v -= v.min()
            grid = np.zeros((v.max() + 1, u.max() + 1), np.uint8)
            grid[v, u] = 1
            rows = cv2.boxFilter(
                grid,
                cv2.CV_32F,
                (25, 1),
                normalize=False,
                borderType=cv2.BORDER_CONSTANT,
            )
            # В двух соседних полосах не должна продолжаться сплошная фактура.
            bands = cv2.boxFilter(
                rows, -1, (1, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
            )
            rows[(rows < 5) | (bands > rows * 1.6)] = 0
            neighbors = cv2.dilate(rows, parallel, borderValue=0)
            pairs = rows * neighbors * grid
            # Центрируем окно на группе строк, а не на крайней букве.
            grouped = cv2.boxFilter(
                pairs,
                -1,
                (37, 21),
                normalize=False,
                borderType=cv2.BORDER_CONSTANT,
            )
            scores = grouped[v, u]
            i = scores.argmax()
            if scores[i] > best:
                group = (
                    (abs(u - u[i]) <= 18) & (abs(v - v[i]) <= 10) & (pairs[v, u] > 0)
                )
                if group.sum() < 6:
                    continue
                best = float(scores[i])
                point = (
                    round(float(x[group].mean()) / scale),
                    round(float(y[group].mean()) / scale),
                )
    return point


@dataclass
class _Candidate:
    thumbnail: bytes
    printed: bool
    sharpness: float
    bounds: Json
    png: bytes
    shot: int = 0


def _crop(png: bytes, region: Json | None) -> _Candidate:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Не удалось прочитать исходный кадр.")
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    focus = _lines(gray) if region is None else None
    dx, dy = max(1, w // 2), max(1, h // 2)
    if focus is not None:
        x = max(0, min(w - dx, focus[0] - dx // 2))
        y = max(0, min(h - dy, focus[1] - dy // 2))
        right, bottom = x + dx, y + dy
    elif region is None:
        # Сдвигаем окно в четверть площади к наиболее контрастным границам.
        edges = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S))
        integral = cv2.integral(edges, sdepth=cv2.CV_64F)

        def score(point: tuple[int, int]) -> float:
            x, y = point
            return float(
                integral[y + dy, x + dx]
                - integral[y, x + dx]
                - integral[y + dy, x]
                + integral[y, x]
            )

        points = (
            (round(i * (w - dx) / 8), round(j * (h - dy) / 8))
            for i in range(9)
            for j in range(9)
        )
        x, y = max(points, key=score)
        right, bottom = x + dx, y + dy
    else:
        x, y = floor(_snap(region["x"] * w)), floor(_snap(region["y"] * h))
        right = ceil(_snap((region["x"] + region["width"]) * w))
        bottom = ceil(_snap((region["y"] + region["height"]) * h))
        if right <= x or bottom <= y:
            raise ValueError("Область слишком мала.")
        # При ручном выборе строки влияют только на порядок кадров.
        focus = _lines(gray[y:bottom, x:right])
    sharpness = float(cv2.Laplacian(gray[y:bottom, x:right], cv2.CV_32F).var())
    dx, dy = right - x, bottom - y
    scale = 1024 / max(dx, dy)
    enlarged = cv2.resize(
        image[y:bottom, x:right],
        (max(1, round(dx * scale)), max(1, round(dy * scale))),
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )
    ok, encoded = cv2.imencode(".png", enlarged)
    if not ok:
        raise ValueError("Не удалось подготовить деталь кадра.")
    bounds = {"x": x / w, "y": y / h, "width": dx / w, "height": dy / h}
    thumbnail = cv2.resize(image, (32, 18), interpolation=cv2.INTER_AREA).tobytes()
    return _Candidate(
        thumbnail, focus is not None, sharpness, bounds, encoded.tobytes()
    )


def _reading(crops: list[Json], images: list[bytes], stop: Event) -> tuple[str, str]:
    try:
        texts = [" ".join(s.split()) for s in recognize(images, stop)]
    except OSError as exc:
        _check(stop)
        return "unavailable", f"Распознавание недоступно: {exc}"
    _check(stop)
    for crop, text in zip(crops, texts, strict=True):
        crop["ocr"] = text
    if len(set(texts) - {""}) > 1:
        return "uncertain", "Чтения на разных кадрах расходятся."
    if not all(any(c.isalnum() for c in text) for text in texts):
        return "uncertain", "Не на всех кадрах удалось разобрать надпись."
    if len(texts) < 2:
        return "uncertain", "Нет второго кадра для подтверждения чтения."
    return "read", texts[0]


# @requirement REQ-FACT-005
def inspect_detail(
    project: ProjectFile, frames: list[Json], region: Json | None, stop: Event
) -> Json:
    _check(stop)
    if region is not None:
        _validate(region)
    if not frames:
        raise ValueError("Нет кадров для просмотра детали.")
    video = admit(project, stop)
    positions: set[int] = set()
    for frame in frames:
        key = frame["frameId"]
        i = int(key[1:])
        if (
            key != f"f{i}"
            or not 0 <= i < len(video.pts)
            or frame["timeMs"] != _time_ms(video, i)
        ):
            raise ValueError("Кадр не соответствует времени MKV.")
        positions.add(i)
    source = video.film.source
    selected: list[_Candidate] = []
    previous: bytes | None = None
    shot = 0
    ordered = sorted(positions)
    begin = 0
    for n, pos in enumerate(ordered, 1):
        if (
            n < len(ordered)
            and _time_ms(video, ordered[n]) - _time_ms(video, pos) <= 5000
        ):
            continue
        _check(stop)
        with closing(
            decode(
                video,
                ordered[begin:n],
                max(source.width, source.height),
                checkpoint=lambda: _check(stop),
            )
        ) as decoded:
            for i, png in decoded:
                _check(stop)
                candidate = _crop(png, region)
                if (
                    previous is not None
                    and _difference(previous, candidate.thumbnail) >= _THRESHOLD
                ):
                    shot += 1
                previous = candidate.thumbnail
                candidate.shot = shot
                candidate.bounds.update(
                    frameId=f"f{i}", timeMs=_time_ms(video, i), ocr=""
                )
                selected.append(candidate)
                selected.sort(
                    key=lambda row: (row.printed, row.sharpness), reverse=True
                )
                # Сначала по лучшему кадру каждого плана, потом заполняем остаток.
                leaders = {row.shot: row for row in reversed(selected)}
                selected.sort(key=lambda row: row is not leaders[row.shot])
                del selected[3:]
        begin = n
    assert project.draft.film is not None
    _check_film(project.draft.film, video)
    crops = [
        row.bounds | {"png": b64encode(row.png).decode("ascii")} for row in selected
    ]
    status, text = _reading(crops, [row.png for row in selected], stop)
    return {"crops": crops, "ocrStatus": status, "ocrText": text}
