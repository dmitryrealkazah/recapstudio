"""Публикация результата T14 в отдельном каталоге проекта."""

import json
import shutil
import wave
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from uuid import uuid4

from backend.contracts import BuildReport, Issue, Project, Runtime
from backend.edit.assembly import Assembly

from .xmeml import timebase, timecode, timeline


# @requirement REQ-HIST-004
def _gap_frames(issues: tuple[Issue, ...]) -> int:
    total = end = 0
    for gap in sorted(
        (i.timeline for i in issues if i.kind == "gap"), key=lambda f: f.start
    ):
        total += max(0, gap.end - max(end, gap.start))
        end = max(end, gap.end)
    return total


# @requirement REQ-OUT-004
# @requirement REQ-OUT-006
def _serialize(report: BuildReport) -> str:
    data = asdict(report)
    data["fps"] = {
        "numerator": report.fps.numerator,
        "denominator": report.fps.denominator,
    }
    data["timeline_file"] = str(report.timeline_file)
    data["narration_file"] = str(report.narration_file)
    for issue, row in zip(report.issues, data["issues"], strict=True):
        row["start_timecode"] = timecode(issue.timeline.start, report.fps)
        row["end_timecode"] = timecode(issue.timeline.end, report.fps)
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)


def _check_audio(path: Path, samples: int, rate: int) -> None:
    with wave.open(str(path), "rb") as wav:
        if (
            wav.getnchannels(),
            wav.getsampwidth(),
            wav.getframerate(),
            wav.getnframes(),
        ) != (1, 2, rate, samples):
            raise ValueError("Ожидается полный моно WAV PCM16 от T04")
        wav.setpos(samples - 1)
        if len(wav.readframes(1)) != 2:
            raise ValueError("Обрезан конец озвучки")


# @requirement REQ-OUT-008
def export_build(
    project_dir: Path,
    project: Project,
    assembly: Assembly,
    *,
    video_frames: int,
    width: int,
    height: int,
    runtime: Runtime | None,
    started_ns: int,
    stage_ms: tuple[tuple[str, int], ...],
    cached_phrases: int,
    qwen_requests: int,
    search_passes: tuple[tuple[int, int], ...] = (),
    publish: Callable[[Path, Path], object] = Path.rename,
) -> BuildReport:
    """Вход: проверенное видео D3 и результат assemble, без повторного анализа.

    started_ns — perf_counter_ns() при запуске сборки. Измерения до записи
    отчёта, этап export добавляется здесь. При ошибке версия не публикуется.
    """
    exporting = perf_counter_ns()
    plan = assembly.plan
    timebase(plan.fps)
    root = project_dir.resolve(strict=True)
    exports = root / "exports"
    if exports.is_symlink() or exports.is_junction():
        raise ValueError("Каталог exports не должен быть ссылкой")
    film = plan.video.resolve(strict=True)
    if (
        not film.is_file()
        or film != project.film.resolve(strict=True)
        or film.is_relative_to(root / "cache")
    ):
        raise ValueError("Нужен исходный фильм проекта вне кэша")
    if min(video_frames, width, height) <= 0:
        raise ValueError("Неверные параметры видео")
    voice = plan.voice
    samples = voice.intervals[-1].end_sample
    length = ceil(samples * plan.fps / voice.sample_rate_hz)
    if length != assembly.phrases[-1].end_frame:
        raise ValueError("Конец V1 не соответствует A1")

    build_id = uuid4().hex
    final = exports / build_id
    xml = final / "timeline.xml"
    narration = final / "narration.wav"
    exports.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".export-") as temp:
        pending = Path(temp)
        # @requirement REQ-OUT-005
        wav = pending / narration.name
        shutil.copyfile(voice.wav, wav)
        _check_audio(wav, samples, voice.sample_rate_hz)
        (pending / xml.name).write_bytes(
            timeline(
                replace(plan, video=film),
                narration,
                length,
                video_frames,
                width,
                height,
            )
        )
        measured = perf_counter_ns()
        report = BuildReport(
            build_id=build_id,
            published_at_iso=datetime.now(UTC).isoformat(),
            timeline_file=xml,
            narration_file=narration,
            duration_samples=samples,
            sample_rate_hz=voice.sample_rate_hz,
            fps=plan.fps,
            start_timecode=timecode(0, plan.fps),
            drop_frame=False,
            # @requirement REQ-OUT-007
            clips=plan.clips,
            phrases=assembly.phrases,
            issues=plan.issues,
            total_ms=(measured - started_ns) // 1_000_000,
            stage_ms=(*stage_ms, ("export", (measured - exporting) // 1_000_000)),
            cached_phrases=cached_phrases,
            qwen_requests=qwen_requests,
            gap_frames=_gap_frames(plan.issues),
            # @requirement REQ-HIST-005
            radius_seconds=project.radius_seconds,
            search_passes=search_passes,
            analysis=project.analysis,
            runtime=runtime,
        )
        (pending / "report.json").write_text(_serialize(report), encoding="utf-8")
        publish(pending, final)
    return report
