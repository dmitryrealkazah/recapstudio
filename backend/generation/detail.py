"""Детали спорного события из исходных, а не размеченных кадров."""

from base64 import b64encode
from contextlib import closing
from math import ceil, floor, ulp
from threading import Event

from backend.generation.detail_ocr import recognize
from backend.generation.dialogue import Json, _check
from backend.generation.story_frames import _time_ms
from backend.project import ProjectFile
from backend.project.admission import admit
from backend.shots import _check_film
from backend.shots.decode import decode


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


def _crop(png: bytes, region: Json | None) -> tuple[float, Json, bytes]:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Не удалось прочитать исходный кадр.")
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if region is None:
        # Сдвигаем окно в четверть площади к наиболее контрастным границам.
        edges = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S))
        integral = cv2.integral(edges, sdepth=cv2.CV_64F)
        dx, dy = max(1, w // 2), max(1, h // 2)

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
    return sharpness, bounds, encoded.tobytes()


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
    selected: list[tuple[float, Json, bytes]] = []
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
                sharpness, bounds, image = _crop(png, region)
                item: Json = {
                    "frameId": f"f{i}",
                    "timeMs": _time_ms(video, i),
                    **bounds,
                    "ocr": "",
                }
                selected.append((sharpness, item, image))
                selected.sort(key=lambda row: row[0], reverse=True)
                del selected[3:]
        begin = n
    assert project.draft.film is not None
    _check_film(project.draft.film, video)
    crops = [
        item | {"png": b64encode(image).decode("ascii")} for _, item, image in selected
    ]
    status, text = _reading(crops, [image for _, _, image in selected], stop)
    return {"crops": crops, "ocrStatus": status, "ocrText": text}
