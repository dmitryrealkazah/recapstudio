"""Короткие серии вокруг локальных изменений на миниатюрах детектора."""

from collections.abc import Callable, Iterator
from fractions import Fraction
from itertools import pairwise
from statistics import median
from typing import NamedTuple

import numpy as np


# @requirement REQ-GEN-017
def activity(previous: bytes, current: bytes) -> int:
    # Важна площадь локального изменения, а не среднее по всему кадру.
    # Отсекаем мелкий шум и одновременную смену большей части изображения.
    delta = np.subtract(
        np.frombuffer(current, np.uint8),
        np.frombuffer(previous, np.uint8),
        dtype=np.int16,
    )
    pixels = np.abs(delta).reshape(-1, 3).max(axis=1)
    count = int(np.count_nonzero(pixels >= 20))
    return count if 4 <= count < len(pixels) // 2 else 0


class Motion:
    def __init__(self, count: int) -> None:
        self.scores = [0] * count
        self.before: bytes | None = None

    def observe(self, index: int, previous: bytes, current: bytes) -> None:
        score = activity(previous, current)
        # Даже локальная вспышка даёт два перехода. Проверяем возврат
        # к исходной картинке, не сохраняя все миниатюры фильма.
        if (
            score
            and self.scores[index - 1]
            and self.before is not None
            and not activity(self.before, current)
        ):
            score = 0
        self.scores[index] = score
        self.before = previous


def _neighbour(index: int, step: Fraction, first: int, last: int) -> int:
    # Та же сетка 5 Гц, что у каталога. Не заменяем ею сам пик.
    target = min(last, max(first, index))
    grid = int(round(target / step) * step)
    return grid if first <= grid <= last else target


class _Run(NamedTuple):
    strength: int
    peak: int
    before: int
    after: int
    late: bool


def _runs(
    scores: list[int],
    start: int,
    end: int,
    window: int,
    checkpoint: Callable[[], None],
) -> Iterator[_Run]:
    radius = round(window / 5)
    first = start + 1
    for i in range(first, end + 1):
        if i % window == 0:
            checkpoint()
        if i < end and scores[i] >= 6:
            around = scores[max(start + 1, i - window) : min(end, i + window + 1)]
            if len(around) < 2 * radius or scores[i] > 1.8 * median(around):
                continue
        length = i - first
        if length >= 2:
            # Пара переходов окружает видимый кадр. На плато берём середину,
            # не первый переход; конец учитываем лишь вблизи этого пика.
            centre = (first + i - 2) // 2
            strength, _, peak = max(
                (min(scores[j], scores[j + 1]), -abs(centre - j), j)
                for j in range(first, i - 1)
            )
            late = end < len(scores) and end - i <= radius and end - peak <= 3 * radius
            edge = late or (start > 0 and first - start <= radius)
            # Слабые изменения должны быть устойчивыми. Рядом со склейкой
            # движение может быть обрезано с любой стороны.
            minimum = 3 if strength >= 16 else 5
            if edge:
                minimum = max(2, minimum - 2)
            if length >= minimum:
                # scores[j] — переход от j-1 к j, а не сам кадр j.
                yield _Run(strength, peak, first - 1, i - 1, late)
        first = i + 1


# @requirement REQ-GEN-017
def bursts(
    scores: list[int],
    cuts: tuple[int, ...],
    fps: Fraction,
    checkpoint: Callable[[], None],
) -> list[tuple[int, ...]]:
    step = max(Fraction(1), fps / 5)
    radius = max(1, round(step))
    window = max(1, round(fps))
    bounds = (0, *cuts, len(scores))
    series: list[tuple[int, ...]] = []
    for shot, (start, end) in enumerate(pairwise(bounds)):
        checkpoint()
        # Отсчёт от начала плана: соседний план не может вытеснить пик.
        # За восемь секунд длинного плана T44 уже даёт четыре опоры:
        # с одной серией они ещё помещаются в группу из восьми кадров.
        best: dict[int, _Run] = {}
        for candidate in _runs(scores, start, end, window, checkpoint):
            bucket = (candidate.peak - start) // (8 * window)
            if bucket not in best or candidate.strength > best[bucket].strength:
                best[bucket] = candidate
        last_peak = start - 3 * window
        for _, peak, before, after, late in best.values():
            checkpoint()
            if peak - last_peak < 3 * window:
                continue
            last_peak = peak
            # Не сдвигаем опоры внутрь короткого движения ради сетки лиц
            # или центра плана. Для длинного оставляем окрестность пика.
            before = max(before, peak - 3 * radius)
            after = min(after, peak + 3 * radius)
            first = _neighbour(peak - 2 * radius, step, start, before)
            last = _neighbour(peak + radius, step, after, end - 1)
            # В коротком плане повторно используем близкий центр T44.
            if end - start <= window:
                centre = (start + end) // 2
                if centre <= before and abs(centre - first) <= radius:
                    first = centre
                elif centre >= after and abs(centre - last) <= radius:
                    last = centre
            if series and series[-1][0] < start <= series[-1][-1]:
                if peak - series[-1][-1] <= radius:
                    # Один запрос для начала и ответа. Вместо приблизительного
                    # соседа за склейкой — точный пик и кадр результата.
                    series[-1] = (*series[-1][:-1], peak, end - 1 if late else last)
                    continue
                if series[-1][-1] >= before:
                    # Иначе сосед за склейкой вытолкнет первую опору внутрь движения.
                    series[-1] = (
                        *series[-1][:-1],
                        before,
                        peak,
                        end - 1 if late else last,
                    )
                    continue
                first = max(first, series[-1][-1] + 1)
            points = [first, peak, last]
            if late:
                points[-1] = end - 1
                points.append(
                    _neighbour(end + round(1.5 * step), step, end, bounds[shot + 2] - 1)
                )
            series.append(tuple(points))
    return series
