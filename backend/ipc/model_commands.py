import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event

from backend import models
from backend.contracts import ModelVersion, Weights, ipc
from backend.models import storage
from backend.models.catalog import Bundle
from backend.models.comparison import COMPARISON_BUNDLES
from backend.models.speech_catalog import ALIGNMENT, SpeechBundle

logger = logging.getLogger(__name__)


# @requirement REQ-ASR-002
def selection(params: dict[str, object]) -> ModelVersion | None:
    extra = params.keys() - {"bundleId", "revision"}
    if extra:
        if extra not in ({"destination"}, {"existing"}, {"copyTo"}):
            return None
        path = params[next(iter(extra))]
        if not storage.valid_path(path):
            return None
    if {"bundleId", "revision"} <= params.keys():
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


# @requirement REQ-MDL-003
# @requirement REQ-RUN-001
def catalog(*, locations: bool = False) -> ipc.Models:
    result = ipc.Models(models=[], speechModels=[], faceModels=[])
    root = None
    if locations:
        standard = models.standard_root()
        root = storage.configured(standard)
        result["standardRoot"] = str(standard)
        result["modelRoot"] = str(root) if root else ""
        result["comparisonModels"] = []
        result["alignmentModels"] = []
    for bundle in models.install_bundles():
        comparison = bundle in COMPARISON_BUNDLES.values()
        if (comparison or bundle.model == ALIGNMENT.model) and not locations:
            continue
        selected = models.location(bundle)
        state = models.status(bundle, selected)
        common = ipc.LocatedModel(
            bundleId=bundle.model.bundle_id,
            revision=bundle.model.revision,
        )
        if locations:
            common["directory"] = str(selected.directory) if selected.directory else ""
            common["defaultDirectory"] = str(selected.default)
            if root is not None:
                common["defaultDirectory"] = str(
                    storage.parent(root, bundle) / bundle.model.revision
                )
                found = storage.discover(
                    root, bundle, selected.directory if state == "downloaded" else None
                )
                if found is not None:
                    common["discoveredDirectory"] = str(found)
        if isinstance(bundle, Bundle):
            result["models"].append(
                ipc.ModelEntry(
                    **common,
                    state=state,
                    language=_file(bundle.language),
                    mmproj=_file(bundle.mmproj),
                )
            )
        else:
            entry = ipc.SpeechModelEntry(
                **common,
                state=state,
                title=bundle.title,
                files=[_file(file) for file in bundle.files],
            )
            # @requirement REQ-MDL-010
            # @requirement REQ-MDL-012
            if comparison:
                result["comparisonModels"].append(entry)
            elif bundle.model == ALIGNMENT.model:
                result["alignmentModels"].append(entry)
            # @requirement REQ-ASR-001
            # @requirement REQ-ASR-004
            elif isinstance(bundle, SpeechBundle):
                result["speechModels"].append(entry)
            else:
                # @requirement REQ-CAST-001
                result["faceModels"].append(entry)
    return result


# @requirement REQ-MDL-001
# @requirement REQ-ASR-003
def download(
    model: ModelVersion,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    params: dict[str, object] | None = None,
) -> ipc.Downloaded | ipc.Stopped | ipc.Failed:
    stage: models.Stage = "verify" if params and "existing" in params else "download"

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
        if params and "existing" in params:
            models.download(
                model, stop, progress, existing=Path(str(params["existing"]))
            )
        elif params and "copyTo" in params:
            models.download(model, stop, progress, copy_to=Path(str(params["copyTo"])))
        elif params and "destination" in params:
            models.download(
                model, stop, progress, destination=Path(str(params["destination"]))
            )
        else:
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
