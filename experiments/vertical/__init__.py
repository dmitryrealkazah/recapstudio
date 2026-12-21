"""Контрольный пример T01. Не обрабатывает материалы пользователя."""

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns

from backend.audio import RecordingError, prepare_voice
from backend.contracts import ipc
from backend.edit.assembly import assemble
from backend.export import export_build
from backend.ipc import Terminal
from tests.fixtures.vertical import (
    FPS,
    GAP,
    HEIGHT,
    PHRASE_INTERVALS,
    PLACEMENTS,
    WIDTH,
    Example,
    describe,
    generate,
)

logger = logging.getLogger(__name__)
MARKER = ".t27-film.sha256"


def accepts(params: dict[str, object]) -> bool:
    return params == {"inputRevision": "recapstudio:test:t27:v1"}


def _reject_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"{path.name} не должен быть ссылкой")


def _digest(film: Path) -> bytes:
    _reject_link(film)
    if not film.is_file():
        raise ValueError("Не найден файл film.mkv контрольного примера")
    with film.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest().encode("ascii")


# @requirement REQ-RUN-003
def _materials() -> Example:
    root = Path.home() / "RecapStudio-Test-T27"
    _reject_link(root)
    if not root.exists():
        with TemporaryDirectory(dir=root.parent) as temp:
            film = generate(Path(temp)).project.film
            film.with_name(MARKER).write_bytes(_digest(film))
            film.parent.rename(root)
    marker = root / MARKER
    _reject_link(marker)
    if not marker.is_file():
        raise ValueError(
            "В папке RecapStudio-Test-T27 нет маркера контрольного примера"
        )
    example = describe(root)
    if marker.read_bytes() != _digest(example.project.film):
        raise ValueError("Файл film.mkv изменён или повреждён")
    return example


def build(
    params: dict[str, object],
    run_id: str,
    stop: Event,
    progress: Callable[[ipc.Progress], None],
) -> Terminal:
    started = perf_counter_ns()
    stage = "materials"
    recordings: dict[str, Path] = {}

    def begin(name: str) -> bool:
        nonlocal stage
        stage = name
        if stop.is_set():
            return False
        progress(ipc.Progress(type="event", event="progress", runId=run_id, stage=name))
        return not stop.is_set()

    def stopped() -> ipc.Stopped:
        return ipc.Stopped(type="event", event="stopped", runId=run_id, stage=stage)

    try:
        if not accepts(params):
            raise ValueError("Ожидается контрольный пример T27")
        if not begin("materials"):
            return stopped()
        example = _materials()
        project = example.project
        root = project.film.parent
        prepared = perf_counter_ns()
        if not begin("voice"):
            return stopped()
        recordings = {p.phrase_id: p.recording for p in example.phrases}
        with TemporaryDirectory(dir=root, ignore_cleanup_errors=True) as temp:
            # @requirement REQ-AUD-003
            voice = prepare_voice(example.phrases, Path(temp) / "voice.wav")
            decoded = perf_counter_ns()
            if not begin("edit"):
                return stopped()
            # @requirement REQ-EDIT-010
            assembly = assemble(
                video=project.film,
                fps=FPS,
                voice=voice,
                phrases=PHRASE_INTERVALS,
                placements=PLACEMENTS,
                issues=(GAP,),
                candidates=example.candidates,
                selections=example.selections,
            )
            edited = perf_counter_ns()
            if not begin("export"):
                return stopped()
            # @requirement REQ-OUT-001
            report = export_build(
                root,
                project,
                assembly,
                video_frames=125,
                width=WIDTH,
                height=HEIGHT,
                runtime=None,
                started_ns=started,
                stage_ms=(
                    ("materials", (prepared - started) // 1_000_000),
                    ("voice", (decoded - prepared) // 1_000_000),
                    ("edit", (edited - decoded) // 1_000_000),
                ),
                cached_phrases=0,
                qwen_requests=0,
            )
        return ipc.Completed(
            type="event",
            event="completed",
            runId=run_id,
            stage=stage,
            buildId=report.build_id,
            timelineFile=str(report.timeline_file),
        )
    # @requirement REQ-RUN-003
    except Exception as exc:
        logger.exception("Ошибка тестовой сборки %s на этапе %s", run_id, stage)
        error = ipc.Error(
            code="exampleFailed", stage=stage, message=str(exc) or type(exc).__name__
        )
        if isinstance(exc, RecordingError):
            error["phraseId"] = exc.phrase_id
            recording = recordings.get(exc.phrase_id)
            if recording is not None and not recording.is_file():
                error["message"] = f"Не найден файл озвучки {recording.name}."
        return ipc.Failed(
            type="event", event="failed", runId=run_id, stage=stage, error=error
        )
