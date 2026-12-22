"""Проверка зафиксированных размещений и сборка V1 без выбора материала."""

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import ceil
from pathlib import Path

from backend.contracts import (
    Candidate,
    Clip,
    EditPlan,
    Frames,
    Issue,
    Match,
    PhraseInterval,
    Placement,
    Selection,
    VoiceTrack,
)


# @requirement REQ-OUT-007
@dataclass(frozen=True)
class Assembly:
    plan: EditPlan
    phrases: tuple[PhraseInterval, ...]  # Для BuildReport, включая пробелы.


def _check_boundaries(
    phrases: tuple[PhraseInterval, ...], voice: VoiceTrack, fps: Fraction
) -> None:
    if not phrases or fps <= 0 or voice.sample_rate_hz <= 0:
        raise ValueError("Нужны реплики и положительные частоты V1 и A1")
    sample = frame = 0
    seen: set[str] = set()
    for phrase, audio in zip(phrases, voice.intervals, strict=True):
        if (
            phrase.phrase_id != audio.phrase_id
            or phrase.phrase_id in seen
            or phrase.start_frame != frame
            or audio.start_sample != sample
            or audio.end_sample <= sample
        ):
            raise ValueError(f"Нарушена последовательность V1/A1: {phrase.phrase_id}")
        seen.add(phrase.phrase_id)
        sample, frame = audio.end_sample, phrase.end_frame
        exact = sample * fps / voice.sample_rate_hz
        # T13 задаёт границы; при равном расстоянии допустим любой ближайший кадр.
        if len(seen) == len(phrases):
            valid = frame == ceil(exact)
        else:
            valid = 2 * abs(frame - exact) <= 1
        if not valid:
            raise ValueError(f"Граница V1 не соответствует A1: {phrase.phrase_id}")


def _check_coverage(
    phrases: tuple[PhraseInterval, ...],
    placements: tuple[Placement, ...],
    issues: tuple[Issue, ...],
) -> None:
    cursor = {p.phrase_id: p.start_frame for p in phrases}
    spans = [(p.timeline.start, p.timeline.end, p.phrase_id) for p in placements]
    spans.extend(
        (i.timeline.start, i.timeline.end, i.phrase_id)
        for i in issues
        if i.kind == "gap"
    )
    for start, end, pid in sorted(spans):
        if cursor.get(pid) != start:
            raise ValueError(f"Нарушено покрытие V1: {pid}, кадр {start}")
        cursor[pid] = end
    for phrase in phrases:
        if cursor[phrase.phrase_id] != phrase.end_frame:
            raise ValueError(f"Нарушено покрытие V1: {phrase.phrase_id}")


# @requirement REQ-EDIT-002
def _check_fragment(p: Placement, candidate: Candidate, match: Match) -> None:
    bounds = candidate.available
    if candidate.shot_id != p.shot_id or not (
        bounds.start <= p.source.start <= match.core.start
        and match.core.end <= p.source.end <= bounds.end
    ):
        raise ValueError(f"Нарушены границы плана, окна или ядра: {p.phrase_id}")
    if p.source.end - p.source.start != p.timeline.end - p.timeline.start:
        raise ValueError(f"Изменён темп видео: {p.phrase_id}")


# @requirement REQ-OUT-006
def _local_issues(
    ordered: list[Placement], issues: tuple[Issue, ...], matches: list[Match]
) -> tuple[Issue, ...]:
    result = list(issues)
    marked: set[int] = set()
    starts = [p.timeline.start for p in ordered]
    for issue in issues:
        if not issue.reason.strip():
            raise ValueError(f"Не указана причина пометки: {issue.phrase_id}")
        if issue.kind == "gap":
            continue
        index = bisect_right(starts, issue.timeline.start) - 1
        if (
            index < 0
            or ordered[index].phrase_id != issue.phrase_id
            or issue.timeline.end > ordered[index].timeline.end
        ):
            raise ValueError(f"Пометка вне размещения: {issue.phrase_id}")
        marked.add(index)
    for index, (p, match) in enumerate(zip(ordered, matches, strict=True)):
        if match.identity == "uncertain" and index not in marked:
            if not match.evidence.strip():
                raise ValueError(f"Не указана причина сомнения: {p.phrase_id}")
            result.append(Issue("identity", p.phrase_id, p.timeline, match.evidence))
    return tuple(result)


# @requirement REQ-EDIT-010
# @requirement REQ-OUT-007
def _clips(ordered: list[Placement]) -> tuple[Clip, ...]:
    clips: list[Clip] = []
    start = 0
    for index, last in enumerate(ordered):
        if index + 1 < len(ordered):
            following = ordered[index + 1]
            if (
                last.shot_id == following.shot_id
                and last.source.end == following.source.start
                and last.timeline.end == following.timeline.start
            ):
                continue
        first = ordered[start]
        clip = Clip(
            f"c{len(clips) + 1}",
            Frames(first.source.start, last.source.end),
            Frames(first.timeline.start, last.timeline.end),
            tuple(ordered[start : index + 1]),
        )
        offset = clip.source.start - clip.timeline.start
        for p in clip.placements:
            if (
                p.source.start - p.timeline.start != offset
                or p.shot_id != first.shot_id
            ):
                raise ValueError(f"Слияние меняет кадры: {clip.clip_id}")
        clips.append(clip)
        start = index + 1
    return tuple(clips)


def assemble(
    *,
    video: Path,
    fps: Fraction,
    voice: VoiceTrack,
    phrases: tuple[PhraseInterval, ...],
    placements: tuple[Placement, ...],
    candidates: Mapping[str, tuple[Candidate, ...]],
    selections: Mapping[str, Selection],
    issues: tuple[Issue, ...] = (),
) -> Assembly:
    """Ключи словарей — ID реплик. Нарушение инварианта вызывает ValueError."""
    _check_boundaries(phrases, voice, fps)
    clips, local = assemble_video(phrases, placements, candidates, selections, issues)
    return Assembly(EditPlan(fps, video, voice, clips, local), phrases)


def assemble_video(
    phrases: tuple[PhraseInterval, ...],
    placements: tuple[Placement, ...],
    candidates: Mapping[str, tuple[Candidate, ...]],
    selections: Mapping[str, Selection],
    issues: tuple[Issue, ...],
) -> tuple[tuple[Clip, ...], tuple[Issue, ...]]:
    _check_coverage(phrases, placements, issues)
    for left, right in pairwise(sorted(placements, key=lambda p: p.source.start)):
        if left.source.end > right.source.start:
            raise ValueError(
                f"Повтор исходных кадров: {left.phrase_id}, {right.phrase_id}"
            )

    ordered = sorted(placements, key=lambda p: p.timeline.start)
    matches: list[Match] = []
    for p in ordered:
        pid = p.phrase_id
        available = [
            c for c in candidates.get(pid, ()) if c.candidate_id == p.candidate_id
        ]
        selected = selections.get(pid)
        found = (
            [m for m in selected.matches if m.candidate_id == p.candidate_id]
            if selected
            else []
        )
        if len(available) != 1 or len(found) != 1:
            raise ValueError(
                f"Не найден однозначный кандидат и ядро: {pid}, {p.candidate_id}"
            )
        _check_fragment(p, available[0], found[0])
        matches.append(found[0])
    local = _local_issues(ordered, issues, matches)
    return _clips(ordered), local
