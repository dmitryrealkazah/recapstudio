"""Выбор источника опыта независим от настроек сборки и звука A1."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from backend.contracts import ModelVersion, generation, ipc
from backend.models.speech_catalog import ALIGNMENT, SPEECH_BUNDLES
from backend.project import AudioProbe, ProjectFile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Selection:
    project: ProjectFile
    stream: int
    model: ModelVersion
    transcript_id: str | None
    probe: AudioProbe | None
    source_id: str | None = None

    # @requirement REQ-GEN-001
    def check_track(self, stop: Event) -> None:
        if stop.is_set():
            raise InterruptedError
        film = self.project.draft.film
        if film is None:
            raise ValueError("Сохраните MKV в проекте")
        current = AudioProbe.read(film, stop=stop)
        if self.probe and self.probe.film == film and self.probe != current:
            raise ValueError("Фильм изменился, проверьте выбор звука заново")
        if not any(track.index == self.stream for track in current.tracks):
            raise ValueError(f"В MKV нет звуковой дорожки {self.stream}")


class InvalidModel(ValueError):
    pass


# @requirement REQ-ASR-006
def selection(
    project: ProjectFile,
    probe: AudioProbe | None,
    fields: dict[str, object],
    read: bool,
) -> Selection:
    stream = fields.pop("streamIndex", None)
    if type(stream) is not int or stream < 0:
        raise ValueError("Нужен абсолютный индекс звуковой дорожки")
    transcript_id = None
    if read and "transcriptId" in fields:
        value = fields.pop("transcriptId")
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError("Неверный идентификатор расшифровки")
        transcript_id = value
    source_id = None
    if "alignment" in fields:
        params = fields.pop("alignment")
        if not isinstance(params, dict):
            raise InvalidModel("Нужны параметры выравнивания")
        source_id = params.get("sourceTranscriptId")
        if not isinstance(source_id, str) or not source_id.strip() or "\0" in source_id:
            raise ValueError("Нужен идентификатор исходной расшифровки")
        if params != generation.AlignmentParams(
            sourceTranscriptId=source_id,
            bundleId=ALIGNMENT.model.bundle_id,
            revision=ALIGNMENT.model.revision,
        ):
            raise InvalidModel("Укажите комплект выравнивания из каталога")
    for bundle in SPEECH_BUNDLES:
        model = bundle.model
        if fields == {"bundleId": model.bundle_id, "revision": model.revision}:
            return Selection(project, stream, model, transcript_id, probe, source_id)
    raise InvalidModel("Укажите bundleId и revision модели распознавания из каталога")


# @requirement REQ-ASR-009
# @requirement REQ-GEN-003
def read(choice: Selection, stop: Event) -> dict[str, object] | None:
    from backend.generation.transcription import read_transcript

    choice.check_track(stop)
    result = read_transcript(
        choice.project,
        choice.stream,
        choice.model,
        choice.transcript_id,
        source_id=choice.source_id,
    )
    if result is not None and (
        result.get("bundleId") != choice.model.bundle_id
        or result.get("revision") != choice.model.revision
        or type(result.get("streamIndex")) is not int
        or result["streamIndex"] != choice.stream
        or (choice.transcript_id and result.get("transcriptId") != choice.transcript_id)
    ):
        return None
    return result


# @requirement REQ-GEN-007
def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish: Callable[[Path, Path], None],
) -> generation.Transcribed | ipc.Stopped | ipc.Failed:
    stage = "verify"

    def progress(step: str, current: int, total: int) -> None:
        nonlocal stage
        stage = step
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage=step,
                current=current,
                total=total,
            )
        )

    try:
        from backend.generation.transcription import transcribe

        choice.check_track(stop)
        if stop.is_set():
            raise InterruptedError
        # @requirement REQ-ASR-008
        # @requirement REQ-GEN-002
        transcript_id = transcribe(
            choice.project,
            choice.stream,
            choice.model,
            stop,
            progress,
            publish=publish,
            source_id=choice.source_id,
        )
        return generation.Transcribed(
            type="event",
            event="transcribed",
            runId=run_id,
            stage="transcribe",
            transcriptId=transcript_id,
        )
    except Exception as exc:
        if isinstance(exc, InterruptedError) and stop.is_set():
            return ipc.Stopped(type="event", event="stopped", runId=run_id, stage=stage)
        logger.exception("Ошибка распознавания %s", run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage=stage,
            error=ipc.Error(
                code="transcribeFailed",
                stage=stage,
                message=str(exc) or type(exc).__name__,
            ),
        )
