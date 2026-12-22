"""Монтаж V1 с подстройкой времени чтения под выбранные фрагменты."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from threading import Event

from backend.contracts import Candidate, Clip, Frames, Issue, PhraseInterval, Selection
from backend.edit.allocation import Allocation, allocate
from backend.edit.assembly import assemble_video
from backend.edit.variants import variants_for_intervals
from backend.project.video import AdmittedVideo
from backend.script import TextPhrase
from backend.subtitles import PhraseLayout, layout


@dataclass(frozen=True)
class SubtitleAssembly:
    clips: tuple[Clip, ...]
    issues: tuple[Issue, ...]
    phrases: tuple[PhraseLayout, ...]


def _intervals(rows: tuple[PhraseLayout, ...]) -> tuple[PhraseInterval, ...]:
    return tuple(PhraseInterval(p.phrase_id, p.start_frame, p.end_frame) for p in rows)


def subtitle_intervals(
    phrases: tuple[TextPhrase, ...],
    video: AdmittedVideo,
    reading_speed: float,
    line_limit: int,
) -> tuple[PhraseInterval, ...]:
    return _intervals(layout(phrases, video.timeline_fps, reading_speed, line_limit))


def assemble_subtitles(
    *,
    phrases: tuple[TextPhrase, ...],
    video: AdmittedVideo,
    reading_speed: float,
    line_limit: int,
    candidates: Mapping[str, tuple[Candidate, ...]],
    selections: Mapping[str, Selection],
    stop: Event | None = None,
    allocated: tuple[tuple[PhraseInterval, ...], Allocation] | None = None,
) -> SubtitleAssembly:
    # @requirement REQ-EDIT-006
    # @requirement REQ-EDIT-007
    if allocated is None:
        targets = subtitle_intervals(phrases, video, reading_speed, line_limit)
        rows = variants_for_intervals(phrases, targets, candidates, selections)
        allocation = allocate(rows, video.film.source.fps, stop=stop)
    else:
        targets, allocation = allocated

    # @requirement REQ-SUB-002
    # @requirement REQ-SUB-008
    coverage = {p.phrase_id: 0 for p in targets}
    for placement in allocation.placements:
        coverage[placement.phrase_id] += placement.source.end - placement.source.start
    final = layout(phrases, video.timeline_fps, reading_speed, line_limit, coverage)
    # @requirement REQ-SUB-010
    # Распределение уже учитывает продления, но ещё содержит хвосты частичных пробелов.
    shifts = {}
    removed = 0
    for phrase in final:
        shifts[phrase.phrase_id] = removed
        if phrase.shortened:
            removed += phrase.target_frames - coverage[phrase.phrase_id]

    def shifted(pid: str, span: Frames) -> Frames:
        return Frames(span.start - shifts[pid], span.end - shifts[pid])

    placements = tuple(
        replace(p, timeline=shifted(p.phrase_id, p.timeline))
        for p in allocation.placements
    )
    # @requirement REQ-SUB-003
    # @requirement REQ-OUT-006
    issues = tuple(
        replace(i, timeline=shifted(i.phrase_id, i.timeline))
        for i in allocation.issues
        if i.kind != "gap" or not coverage[i.phrase_id]
    )
    clips, local = assemble_video(
        _intervals(final), placements, candidates, selections, issues
    )
    return SubtitleAssembly(clips, local, final)
