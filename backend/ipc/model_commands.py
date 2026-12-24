import logging
from collections.abc import Callable
from threading import Event

from backend import models
from backend.contracts import ModelVersion, Weights, ipc

logger = logging.getLogger(__name__)


# @requirement REQ-ASR-002
def selection(params: dict[str, object]) -> ModelVersion | None:
    if params.keys() == {"bundleId", "revision"}:
        for bundle in models.install_bundles():
            model = bundle.model
            if (
                params["bundleId"] == model.bundle_id
                and params["revision"] == model.revision
            ):
                return model
    return None


def _file(weights: Weights) -> ipc.ModelFile:
    return ipc.ModelFile(filename=weights.filename, sizeBytes=weights.size_bytes)


def _recognition(entry: models.SpeechEntry | models.FaceEntry) -> ipc.SpeechModelEntry:
    return ipc.SpeechModelEntry(
        bundleId=entry.bundle.model.bundle_id,
        revision=entry.bundle.model.revision,
        title=entry.bundle.title,
        files=[_file(file) for file in entry.bundle.files],
        state=entry.status,
    )


# @requirement REQ-MDL-003
# @requirement REQ-RUN-001
def catalog() -> ipc.Models:
    return ipc.Models(
        models=[
            ipc.ModelEntry(
                bundleId=entry.bundle.model.bundle_id,
                revision=entry.bundle.model.revision,
                state=entry.status,
                language=_file(entry.bundle.language),
                mmproj=_file(entry.bundle.mmproj),
            )
            for entry in models.list_models()
        ],
        # @requirement REQ-ASR-001
        # @requirement REQ-ASR-004
        speechModels=[_recognition(entry) for entry in models.list_speech_models()],
        # @requirement REQ-CAST-001
        faceModels=[_recognition(models.face_model())],
    )


# @requirement REQ-MDL-001
# @requirement REQ-ASR-003
def download(
    model: ModelVersion, run_id: str, stop: Event, emit: Callable[[ipc.Progress], None]
) -> ipc.Downloaded | ipc.Stopped | ipc.Failed:
    stage: models.Stage = "download"

    def progress(step: models.Stage, current: int, total: int, filename: str) -> None:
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
                filename=filename,
            )
        )

    try:
        models.download(model, stop, progress)
    except models.Cancelled:
        return ipc.Stopped(type="event", event="stopped", runId=run_id, stage=stage)
    except Exception as exc:  # noqa: BLE001 — нужен итог без traceback с URL
        # Только штатные ошибки загрузчика безопасны для показа: в прочих бывает URL.
        if isinstance(exc, models.ModelError):
            message = str(exc)
        else:
            logger.error("Сбой установки %s: %s", run_id, type(exc).__name__)
            message = "Внутренняя ошибка установки модели."
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage=stage,
            error=ipc.Error(code="downloadFailed", stage=stage, message=message),
        )
    return ipc.Downloaded(type="event", event="downloaded", runId=run_id, stage=stage)
