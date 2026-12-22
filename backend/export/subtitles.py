"""Публикация плана передачи в Resolve и связанных медиа одной версии."""

import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from fractions import Fraction
from hashlib import sha256
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from uuid import uuid4

from backend.audio.film import prepare_film_audio
from backend.contracts import Runtime
from backend.edit.subtitles import SubtitleAssembly
from backend.project import Draft
from backend.project.video import AdmittedVideo, AudioTrack
from backend.subtitles import PhraseLayout

from . import _gap_frames
from .xmeml import timecode


def _timestamp(frame: int, fps: Fraction) -> str:
    # SRT отсчитывается от нуля, независимо от стартового NDF таймлайна.
    ms = floor(frame * 1000 / fps + Fraction(1, 2))
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


# @requirement REQ-OUT-009
def _srt(phrases: tuple[PhraseLayout, ...], fps: Fraction) -> bytes:
    blocks: list[str] = []
    for phrase in phrases:
        for cue in phrase.cues:
            start = _timestamp(cue.start_frame, fps)
            end = _timestamp(cue.end_frame, fps)
            blocks.append(f"{len(blocks) + 1}\n{start} --> {end}\n{cue.text}\n\n")
    return "".join(blocks).encode("utf-8")


def _issues(assembly: SubtitleAssembly, fps: Fraction) -> list[dict[str, object]]:
    def row(
        kind: str, phrase_id: str, start: int, end: int, reason: str
    ) -> dict[str, object]:
        return {
            "kind": kind,
            "phrase_id": phrase_id,
            "timeline": {"start": start, "end": end},
            "start_timecode": timecode(start, fps),
            "end_timecode": timecode(end, fps),
            "reason": reason,
        }

    # @requirement REQ-OUT-004
    # @requirement REQ-OUT-006
    rows = [
        row(i.kind, i.phrase_id, i.timeline.start, i.timeline.end, i.reason)
        for i in assembly.issues
    ]
    for p in assembly.phrases:
        # @requirement REQ-OUT-010
        if p.shortened:
            issue = row(
                "shortened",
                p.phrase_id,
                p.start_frame,
                p.end_frame,
                "Выбранных кадров не хватило на целевое время чтения",
            )
            issue.update(
                target_seconds=float(p.target_seconds),
                actual_seconds=float(p.actual_seconds),
            )
            rows.append(issue)
        # @requirement REQ-OUT-013
        for cue in p.cues:
            if cue.warnings:
                rows.append(
                    row(
                        "subtitle",
                        p.phrase_id,
                        cue.start_frame,
                        cue.end_frame,
                        "; ".join(cue.warnings),
                    )
                )
    return rows


# @requirement REQ-OUT-008
def export_subtitles(
    project_dir: Path,
    draft: Draft,
    assembly: SubtitleAssembly,
    *,
    video: AdmittedVideo,
    track: AudioTrack | None,
    runtime: Runtime,
    started_ns: int,
    stage_ms: tuple[tuple[str, int], ...],
    cached_phrases: int,
    qwen_requests: int,
    search_passes: tuple[tuple[int, int], ...] = (),
    cancelled: Callable[[], bool],
    publish: Callable[[Path, Path], None],
) -> Path:
    exporting = perf_counter_ns()
    root = project_dir.resolve(strict=True)
    exports = root / "exports"
    if exports.is_symlink() or exports.is_junction():
        raise ValueError("Каталог exports не должен быть ссылкой")
    if draft.mode != "subtitles" or draft.film is None or draft.analysis is None:
        raise ValueError("Нужен проект с субтитрами, фильмом и настройками анализа")
    source = video.film.source
    film = draft.film.resolve(strict=True)
    if (
        not film.is_file()
        or film != Path(source.normalized_path).resolve(strict=True)
        or film.is_relative_to(root / "cache")
    ):
        raise ValueError("Нужен исходный фильм проекта вне кэша")
    fps = video.timeline_fps
    final = exports / uuid4().hex
    exports.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".export-") as temp:
        pending = Path(temp)
        if cancelled():
            raise InterruptedError("Экспорт отменён")
        # @requirement REQ-AUD-006
        if track is not None:
            prepare_film_audio(video, track, pending / "film.wav", cancelled=cancelled)
        captions = _srt(assembly.phrases, fps)
        (pending / "captions.srt").write_bytes(captions)
        # @requirement REQ-OUT-005
        stat = film.stat()
        if (stat.st_size, stat.st_mtime_ns) != (source.size_bytes, source.mtime_ns):
            raise ValueError("Фильм изменился после проверки")
        measured = perf_counter_ns()
        report = {
            "build_id": final.name,
            "published_at_iso": datetime.now(UTC).isoformat(),
            # @requirement REQ-OUT-001
            "film": str(film),
            "film_size": source.size_bytes,
            "film_mtime_ns": source.mtime_ns,
            "fps": {"numerator": fps.numerator, "denominator": fps.denominator},
            "start_timecode": timecode(0, fps),
            "drop_frame": False,
            "duration_frames": assembly.phrases[-1].end_frame,
            "srt_sha256": sha256(captions).hexdigest(),
            # @requirement REQ-OUT-007
            "clips": [asdict(c) for c in assembly.clips],
            "phrases": [
                {
                    "phrase_id": p.phrase_id,
                    "start_frame": p.start_frame,
                    "end_frame": p.end_frame,
                    "cues": [asdict(cue) for cue in p.cues],
                }
                for p in assembly.phrases
            ],
            "issues": _issues(assembly, fps),
            # @requirement REQ-HIST-004
            "total_ms": (measured - started_ns) // 1_000_000,
            "stage_ms": (*stage_ms, ("export", (measured - exporting) // 1_000_000)),
            "cached_phrases": cached_phrases,
            "qwen_requests": qwen_requests,
            "gap_frames": _gap_frames(assembly.issues),
            # @requirement REQ-HIST-005
            "radius_seconds": draft.radius_seconds,
            "search_passes": search_passes,
            "analysis": asdict(draft.analysis),
            "runtime": asdict(runtime),
            # @requirement REQ-HIST-006
            "mode": "subtitles",
            "reading_speed": draft.reading_speed,
            "line_limit": draft.line_limit,
            "audio_track": asdict(track) if track is not None else None,
        }
        (pending / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )
        if cancelled():
            raise InterruptedError("Экспорт отменён")
        publish(pending, final)
    return final
