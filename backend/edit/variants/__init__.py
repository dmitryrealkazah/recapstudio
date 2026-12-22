"""Локальные возможности монтажа до распределения кадров между репликами."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import ceil, floor
from typing import Literal

from backend.contracts import (
    Candidate,
    Frames,
    Match,
    Phrase,
    PhraseInterval,
    Selection,
    VoiceTrack,
)
from backend.script import TextPhrase


def _length(span: Frames) -> int:
    return span.end - span.start


@dataclass(frozen=True)
class Fragment:
    candidate: Candidate
    match: Match
    max_frames: int

    @property
    def min_frames(self) -> int:
        return _length(self.match.core)

    # @requirement REQ-EDIT-002
    # @requirement REQ-EDIT-003
    def starts(self, length: int) -> range:
        """Допустимые начала в исходнике для length кадров V1."""
        if not self.min_frames <= length <= self.max_frames:
            return range(0)
        bounds, core = self.candidate.available, self.match.core
        first = max(bounds.start, core.end - length)
        last = min(core.start, bounds.end - length)
        return range(first, last + 1)


@dataclass(frozen=True)
class Variant:
    fragments: tuple[Fragment, ...]
    min_frames: int
    max_frames: int


type EmptyReason = Literal["no_candidates", "no_match", "core_too_long"]


@dataclass(frozen=True)
class PhraseVariants:
    interval: PhraseInterval
    anchor_ms: int
    variants: tuple[Variant, ...]
    empty_reason: EmptyReason | None
    allow_extension: bool = False

    @property
    def max_coverage(self) -> int:
        return max(v.max_frames for v in self.variants)


# @requirement REQ-EDIT-001
def phrase_intervals(
    voice: VoiceTrack, timeline_fps: Fraction
) -> tuple[PhraseInterval, ...]:
    if not voice.intervals or voice.sample_rate_hz <= 0 or timeline_fps <= 0:
        raise ValueError("Нужны озвучка и положительные частоты A1 и V1")
    if timeline_fps == Fraction(2997, 125):
        raise ValueError("Для 2997/125 передайте частоту таймлайна 24000/1001")
    frames_per_sample = timeline_fps / voice.sample_rate_hz
    seen: set[str] = set()
    result = []
    sample = frame = 0
    for audio in voice.intervals:
        pid = audio.phrase_id
        if pid in seen or audio.start_sample != sample or audio.end_sample <= sample:
            raise ValueError(f"Нарушена последовательность A1: {pid}")
        seen.add(pid)
        sample = audio.end_sample
        exact = sample * frames_per_sample
        last = len(seen) == len(voice.intervals)
        end = ceil(exact) if last else floor(exact + Fraction(1, 2))
        result.append(PhraseInterval(pid, frame, end))
        frame = end
    return tuple(result)


def _options(
    candidates: tuple[Candidate, ...],
    selection: Selection,
    duration: int,
    allow_extension: bool,
) -> tuple[Variant, ...]:
    by_id = {c.candidate_id: c for c in candidates}
    by_shot = {c.shot_id: c.available for c in candidates}
    ordered = sorted(by_shot.values(), key=lambda span: span.start)
    if (
        len(by_id) != len(candidates)
        or any(c.available != by_shot[c.shot_id] for c in candidates)
        or any(a.end > b.start for a, b in pairwise(ordered))
    ):
        raise ValueError("Повтор кандидата, плана или пересечение внутри реплики")

    matches: dict[str, Match] = {}
    for match in selection.matches:
        cid = match.candidate_id
        if cid not in by_id or cid in matches:
            raise ValueError(f"Неизвестный или повторный кандидат: {cid}")
        candidate = by_id[cid]
        bounds, core = candidate.available, match.core
        points = {image.frame for image in candidate.images}
        if not (
            bounds.start <= core.start < core.end <= bounds.end
            and core.start in points
            and core.end - 1 in points
        ):
            raise ValueError(f"Ядро не соответствует плану и опорным кадрам: {cid}")
        matches[cid] = match

    # Разные пакеты T20 могут предложить разные ядра одного плана.
    cores = {(by_id[cid].shot_id, m.core) for cid, m in matches.items()}
    if len(cores) != len(matches):
        raise ValueError("Повтор ядра одного плана")

    # @requirement REQ-EDIT-008
    # @requirement REQ-EDIT-009
    orders: dict[tuple[str, ...], None] = {(cid,): None for cid in matches}
    for sequence in selection.sequences:
        ids = sequence.candidate_ids
        if (
            len(ids) < 2
            or not set(ids) <= matches.keys()
            or len({by_id[cid].shot_id for cid in ids}) != len(ids)
        ):
            raise ValueError(f"Неверная последовательность: {ids}")
        orders[ids] = None

    result = [Variant((), 0, 0)]
    for order in orders:
        minimum = sum(_length(matches[cid].core) for cid in order)
        # @requirement REQ-SUB-010
        if minimum > duration and not allow_extension:
            continue
        limit = max(duration, minimum)
        spare = limit - minimum
        # Каждый фрагмент может занять весь остаток, но только за счёт других.
        fragments = tuple(
            Fragment(
                by_id[cid],
                matches[cid],
                min(_length(by_id[cid].available), _length(matches[cid].core) + spare),
            )
            for cid in order
        )
        maximum = min(limit, sum(f.max_frames for f in fragments))
        result.append(Variant(fragments, minimum, maximum))
    return tuple(result)


def prepare_variants(
    *,
    phrases: tuple[Phrase, ...],
    voice: VoiceTrack,
    timeline_fps: Fraction,
    candidates: Mapping[str, tuple[Candidate, ...]],
    selections: Mapping[str, Selection],
) -> tuple[PhraseVariants, ...]:
    return variants_for_intervals(
        phrases, phrase_intervals(voice, timeline_fps), candidates, selections
    )


def variants_for_intervals(
    phrases: tuple[Phrase | TextPhrase, ...],
    intervals: tuple[PhraseInterval, ...],
    candidates: Mapping[str, tuple[Candidate, ...]],
    selections: Mapping[str, Selection],
) -> tuple[PhraseVariants, ...]:
    if (
        not phrases
        or len({p.phrase_id for p in phrases}) != len(phrases)
        or tuple(p.phrase_id for p in phrases) != tuple(i.phrase_id for i in intervals)
        or any(a.csv_line >= b.csv_line for a, b in pairwise(phrases))
        or candidates.keys() != {p.phrase_id for p in phrases}
        or selections.keys() != {pid for pid, shots in candidates.items() if shots}
    ):
        raise ValueError("Не совпадают порядок CSV и V1 или наборы реплик T05/T17")

    return tuple(
        variants_for_interval(
            interval,
            phrase.anchor_ms,
            candidates[phrase.phrase_id],
            selections.get(phrase.phrase_id, Selection((), ())),
            allow_extension=isinstance(phrase, TextPhrase),
        )
        for phrase, interval in zip(phrases, intervals, strict=True)
    )


def variants_for_interval(
    interval: PhraseInterval,
    anchor_ms: int,
    shots: tuple[Candidate, ...],
    selection: Selection,
    *,
    allow_extension: bool = False,
) -> PhraseVariants:
    options = _options(
        shots, selection, interval.end_frame - interval.start_frame, allow_extension
    )
    reason: EmptyReason | None = None
    if not shots:
        reason = "no_candidates"
    elif not selection.matches:
        reason = "no_match"
    elif len(options) == 1:
        reason = "core_too_long"
    return PhraseVariants(interval, anchor_ms, options, reason, allow_extension)
