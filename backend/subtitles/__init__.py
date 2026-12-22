"""Расчёт субтитров на точной кадровой сетке таймлайна."""

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from backend.script import TextPhrase

from .text import split_text, wrap


@dataclass(frozen=True)
class Cue:
    text: str
    start_frame: int
    end_frame: int
    warnings: tuple[str, ...]


# @requirement REQ-OUT-010
@dataclass(frozen=True)
class PhraseLayout:
    phrase_id: str
    start_frame: int
    end_frame: int
    target_frames: int
    cues: tuple[Cue, ...]
    target_seconds: Fraction
    actual_seconds: Fraction

    @property
    def shortened(self) -> bool:
        return self.end_frame - self.start_frame < self.target_frames


# @requirement REQ-SUB-009
def _merge(parts: list[str], frames: int) -> list[tuple[str, bool]]:
    count = len(parts)
    if count <= frames:
        return [(part, False) for part in parts]

    # Группа сохраняет индекс первой части. При равной длине выигрывает
    # левейшая пара; после склейки обновляем только двух соседей.
    lengths = list(map(len, parts))
    left = list(range(-1, count - 1))
    right = list(range(1, count + 1))
    pairs: list[tuple[int, int]] = []

    def offer(i: int) -> None:
        if i >= 0 and right[i] < count:
            heapq.heappush(pairs, (lengths[i] + lengths[right[i]], i))

    for i in range(count):
        offer(i)
    remaining = count
    while remaining > frames:
        size, i = heapq.heappop(pairs)
        j = right[i]
        # Старая пара уже поглощена либо стала длиннее.
        if not lengths[i] or j == count or size != lengths[i] + lengths[j]:
            continue
        lengths[i], lengths[j] = size + 1, 0
        right[i] = right[j]
        if right[i] < count:
            left[right[i]] = i
        offer(left[i])
        offer(i)
        remaining -= 1
    return [
        (" ".join(parts[i : right[i]]), right[i] > i + 1)
        for i in range(count)
        if lengths[i]
    ]


# @requirement REQ-OUT-013
def _cue(
    text: str, merged: bool, start: int, end: int, fps: Fraction, limit: int
) -> Cue:
    rendered = wrap(text, limit)
    warnings = []
    if end - start < fps:
        warnings.append("Показ менее одной секунды")
    if merged:
        warnings.append("Вынужденное объединение субтитров")
    if any(len(line) > limit for line in rendered.split("\n")):
        warnings.append("Превышен лимит знаков в строке")
    return Cue(rendered, start, end, tuple(warnings))


def _nearest(value: Fraction) -> int:
    return math.floor(value + Fraction(1, 2))


# @requirement REQ-SUB-005
def _cues(
    text: str, start: int, frames: int, fps: Fraction, limit: int
) -> tuple[Cue, ...]:
    groups = _merge(split_text(text, limit), frames)
    total = sum(len(part) for part, _ in groups)
    consumed = 0
    position = start
    cues = []
    for i, (part, merged) in enumerate(groups, 1):
        consumed += len(part)
        ideal = start + _nearest(Fraction(frames * consumed, total))
        latest = start + frames - (len(groups) - i)
        end = min(latest, max(position + 1, ideal))
        cues.append(_cue(part, merged, position, end, fps, limit))
        position = end
    return tuple(cues)


def layout(
    phrases: Sequence[TextPhrase],
    fps: Fraction,
    reading_speed: float,
    line_limit: int,
    coverage: dict[str, int] | None = None,
) -> tuple[PhraseLayout, ...]:
    """Положительное покрытие задаёт длину; при пробеле и в предпросмотре берём цель."""
    if type(fps) not in (int, Fraction) or fps <= 0:
        raise ValueError("Частота кадров должна быть положительной дробью")
    if (
        type(reading_speed) not in (float, int)
        or not math.isfinite(reading_speed)
        or reading_speed <= 0
    ):
        raise ValueError("Скорость чтения должна быть положительным конечным числом")
    if type(line_limit) is not int or line_limit <= 0:
        raise ValueError("Лимит строки должен быть положительным целым числом")
    if coverage is not None and (
        coverage.keys() != {p.phrase_id for p in phrases}
        or any(type(n) is not int or n < 0 for n in coverage.values())
    ):
        raise ValueError("Ожидается неотрицательное целое покрытие по каждому ID")

    speed = Fraction(str(reading_speed))
    elapsed = Fraction()
    previous = 0
    start = 0
    result = []
    for index, phrase in enumerate(phrases, 1):
        # @requirement REQ-SUB-006
        text = " ".join(phrase.text.split())
        if not text:
            raise ValueError(f"ID {phrase.phrase_id}: пустой текст реплики")

        # @requirement REQ-SUB-001
        duration = max(Fraction(1), len(text) / speed)
        # @requirement REQ-SUB-008
        elapsed += duration
        boundary = elapsed * fps
        target_end = (
            math.ceil(boundary) if index == len(phrases) else _nearest(boundary)
        )
        target = target_end - previous
        if target <= 0:
            raise ValueError(
                f"ID {phrase.phrase_id}: нет кадра для показа на этой частоте"
            )
        previous = target_end

        # @requirement REQ-SUB-002
        # @requirement REQ-SUB-003
        available = target if coverage is None else coverage[phrase.phrase_id]
        # @requirement REQ-SUB-010
        frames = available or target
        cues = _cues(text, start, frames, fps, line_limit)
        result.append(
            PhraseLayout(
                phrase.phrase_id,
                start,
                start + frames,
                target,
                cues,
                duration,
                Fraction(frames) / fps,
            )
        )
        start += frames
    return tuple(result)
