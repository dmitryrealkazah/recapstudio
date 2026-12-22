"""Одна сборка по команде IPC, без состояния между запусками."""

import logging
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns

from backend import vision
from backend.analysis.selections import Evaluate, SelectionResult, select
from backend.analysis.windows import analyze_windows
from backend.audio import prepare_voice
from backend.contracts import CheckedRegion, ipc
from backend.edit.assembly import assemble
from backend.edit.subtitles import assemble_subtitles, subtitle_intervals
from backend.edit.variants import phrase_intervals
from backend.export import export_build
from backend.export.subtitles import export_subtitles
from backend.inference import batches
from backend.inference.server import Server
from backend.models.profiles import default_settings, runtime
from backend.project import AudioProbe, ProjectFile, inspect_film
from backend.project.admission import admit
from backend.script import ScriptError, load_script, load_subtitle_script

from .adaptive import Script, search


def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


# @requirement REQ-RUN-001
# @requirement REQ-RUN-004
def build(
    project: ProjectFile,
    run_id: str,
    stop: Event,
    progress: Callable[[ipc.Progress], None],
    publish: Callable[[Path, Path], None],
) -> ipc.Completed | ipc.Stopped | ipc.Failed:
    started = since = perf_counter_ns()
    timings: dict[str, int] = {}
    stage = ""
    phrase_id: str | None = None
    requests = 0

    def checkpoint() -> None:
        if stop.is_set():
            raise InterruptedError("Сборка остановлена")

    # @requirement REQ-HIST-004
    def advance(name: str) -> None:
        nonlocal stage, since, phrase_id
        now = perf_counter_ns()
        if stage:
            timings[stage] = timings.get(stage, 0) + now - since
        stage, since, phrase_id = name, now, None
        checkpoint()
        progress(ipc.Progress(type="event", event="progress", runId=run_id, stage=name))
        checkpoint()

    # @requirement REQ-RUN-002
    def selecting(current: int, total: int, pid: str) -> None:
        nonlocal phrase_id
        checkpoint()
        phrase_id = pid
        progress(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage=stage,
                current=current,
                total=total,
                phraseId=pid,
            )
        )
        checkpoint()

    def count_request() -> None:
        nonlocal requests
        checkpoint()
        requests += 1

    try:
        advance("validate")
        # @requirement REQ-RUN-006
        opened = project.refresh()
        draft = opened.draft
        if draft.analysis is None:
            draft = replace(draft, analysis=default_settings())
            opened = replace(opened, draft=draft)
        settings = draft.require_analysis()
        model = runtime(settings)
        film, csv = draft.film, draft.csv
        if film is None or csv is None:
            raise ValueError("Выберите MKV и CSV")
        inputs = {csv: _stamp(csv)}
        # @requirement REQ-PRJ-003
        video = admit(opened, stop)
        source = video.film.source
        root = opened.path.parent

        # @requirement REQ-CACHE-003
        def checked_publish(pending: Path, final: Path) -> None:
            checkpoint()
            opened.refresh()
            if inspect_film(film, stop=stop) != video.film:
                raise ValueError("Фильм изменился во время сборки")
            for path, stamp in inputs.items():
                if _stamp(path) != stamp:
                    raise ValueError(f"Материалы изменились во время сборки: {path}")
            checkpoint()
            publish(pending, final)

        server: Server | None = None

        # @requirement REQ-MDL-006
        # @requirement REQ-MDL-007
        @contextmanager
        def open_session() -> Iterator[Evaluate]:
            nonlocal server
            checkpoint()
            if server is None:
                server = sessions.enter_context(Server(settings, stop))
            active = server
            yield lambda query, png: vision.evaluate(
                active, query, png, on_request=count_request
            )

        # @requirement REQ-CACHE-007
        def analyze(
            local: ProjectFile,
            phrases: Script,
            script: Script,
        ) -> tuple[SelectionResult, tuple[CheckedRegion, ...]]:
            advance("windows")
            windows = analyze_windows(local, video, phrases, checkpoint=checkpoint)
            advance("selection")
            result = select(
                local,
                video,
                phrases,
                windows.search,
                model,
                vision.SPEC,
                open_session,
                script=script,
                progress=selecting,
                expand=lambda query, png: batches.prepare(query, png).candidates,
            )
            advance("edit")
            return result, windows.search.regions

        def stage_ms() -> tuple[tuple[str, int], ...]:
            return tuple((name, ns // 1_000_000) for name, ns in timings.items())

        if draft.mode == "subtitles":
            text = load_subtitle_script(csv, video.duration_seconds)
            advance("audio")
            # refresh мог сбросить сохранённую дорожку заменённого MKV.
            if opened.audio_changed(AudioProbe.read(film)):
                raise ValueError("Фильм изменился, проверьте выбор звука заново")
            track = draft.require_subtitles()
            targets = subtitle_intervals(
                text, video, draft.reading_speed, draft.line_limit
            )
            with ExitStack() as sessions:
                selected = search(opened, video, text, targets, analyze, stop)
            subtitles = assemble_subtitles(
                stop=stop,
                phrases=text,
                allocated=(targets, selected.allocation),
                video=video,
                reading_speed=draft.reading_speed,
                line_limit=draft.line_limit,
                candidates=selected.candidates,
                selections=selected.selections,
            )
            advance("export")
            final = export_subtitles(
                root,
                draft,
                subtitles,
                video=video,
                track=track,
                runtime=model,
                started_ns=started,
                stage_ms=stage_ms(),
                search_passes=selected.passes,
                cached_phrases=selected.reused,
                qwen_requests=requests,
                cancelled=stop.is_set,
                publish=checked_publish,
            )
            return ipc.Completed(
                type="event",
                event="completed",
                runId=run_id,
                stage=stage,
                buildId=final.name,
            )

        narration = draft.require_project()
        rows = load_script(csv, narration.voice_dir, video.duration_seconds)

        def publish_narration(pending: Path, final: Path) -> None:
            checkpoint()
            # Новая запись с тем же ID не меняет метаданные исходной.
            if load_script(csv, narration.voice_dir, video.duration_seconds) != rows:
                raise ValueError("Сопоставление записей изменилось во время сборки")
            checked_publish(pending, final)

        advance("audio")
        for row in rows:
            checkpoint()
            phrase_id = row.phrase_id
            inputs[row.recording] = _stamp(row.recording)
        phrase_id = None
        temp = TemporaryDirectory(dir=root, prefix=".voice-")
        try:
            # @requirement REQ-CACHE-004
            voice = prepare_voice(rows, Path(temp.name) / "voice.wav", stop=stop)
            intervals = phrase_intervals(voice, video.timeline_fps)
            with ExitStack() as sessions:
                selected = search(opened, video, rows, intervals, analyze, stop)
            allocation = selected.allocation
            # @requirement REQ-EDIT-005
            assembly = assemble(
                video=film,
                fps=video.timeline_fps,
                voice=voice,
                phrases=intervals,
                placements=allocation.placements,
                candidates=selected.candidates,
                selections=selected.selections,
                issues=allocation.issues,
            )
            advance("export")
            # @requirement REQ-OUT-004
            report = export_build(
                root,
                narration,
                assembly,
                video_frames=len(video.pts),
                width=source.width,
                height=source.height,
                runtime=model,
                started_ns=started,
                stage_ms=stage_ms(),
                search_passes=selected.passes,
                cached_phrases=selected.reused,
                qwen_requests=requests,
                publish=publish_narration,
            )
        finally:
            try:
                temp.cleanup()
            except OSError:
                # Очистка не отменяет публикацию и не подменяет ошибку сборки.
                logging.getLogger(__name__).warning(
                    "Не удалось удалить временную озвучку %s", temp.name, exc_info=True
                )
        return ipc.Completed(
            type="event",
            event="completed",
            runId=run_id,
            stage=stage,
            buildId=report.build_id,
            timelineFile=str(report.timeline_file),
        )
    except Exception as exc:  # noqa: BLE001 — граница IPC, сохраняем этап и реплику
        # @requirement REQ-RUN-005
        if stop.is_set():
            return ipc.Stopped(type="event", event="stopped", runId=run_id, stage=stage)
        # @requirement REQ-RUN-003
        # @requirement REQ-SEL-008
        error = ipc.Error(
            code="buildFailed", stage=stage, message=str(exc) or type(exc).__name__
        )
        if isinstance(exc, ScriptError):
            phrase_id = next((i.phrase_id for i in exc.issues if i.phrase_id), None)
        if pid := getattr(exc, "phrase_id", None) or phrase_id:
            error["phraseId"] = pid
        return ipc.Failed(
            type="event", event="failed", runId=run_id, stage=stage, error=error
        )
