"""JSON Lines v1. Сборка, загрузка и опыты делят один рабочий слот."""

import json
import logging
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from typing import TextIO, cast
from uuid import uuid4

from backend import models
from backend.cache.files import publish_new
from backend.contracts import ModelVersion, ipc
from backend.ipc import (
    audit_commands,
    cast_commands,
    continuity_commands,
    dialogue_commands,
    local_commands,
    model_commands,
    narrative_commands,
    project_commands,
    recheck_commands,
    scene_commands,
    transcription_commands,
)
from backend.models import storage
from backend.project import ProjectFile

logger = logging.getLogger(__name__)

type Terminal = ipc.Completed | ipc.Stopped | ipc.Failed
type Experiment = (
    transcription_commands.Selection
    | dialogue_commands.Selection
    | audit_commands.Selection
    | cast_commands.Selection
    | scene_commands.Selection
    | narrative_commands.Selection
    | continuity_commands.Selection
    | recheck_commands.Selection
)
type Build = Callable[
    [dict[str, object], str, Event, Callable[[ipc.Progress], None]], Terminal
]


@dataclass
class _Attempt:
    run_id: str
    stop: Event
    model: ModelVersion | None
    project: ProjectFile | None
    experiment: Experiment | None = None
    published: bool = False


def serve(
    source: TextIO,
    output: TextIO,
    build: Build | None = None,
    *,
    accepts_build: Callable[[dict[str, object]], bool] | None = None,
) -> None:
    lock = Lock()
    ready = False
    active: _Attempt | None = None
    worker: Thread | None = None
    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="project-reader")
    diagnostics = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-probe")
    reader_stop = Event()
    transcript_epoch = 0
    cast_epoch = 0
    projects = project_commands.Session()

    def write(message: ipc.Response | ipc.Event) -> None:
        print(json.dumps(message, ensure_ascii=False), file=output, flush=True)

    # @requirement REQ-RUN-002
    def progress(event: ipc.Progress) -> None:
        with lock:
            if active and active.run_id == event["runId"]:
                write(event)

    # @requirement REQ-RUN-003
    def run_build(params: dict[str, object], attempt: _Attempt) -> Terminal:
        run_id, stop = attempt.run_id, attempt.stop

        # @requirement REQ-RUN-005
        def publish(pending: Path, final: Path) -> None:
            with lock:
                if active is not attempt or stop.is_set():
                    raise InterruptedError("Экспорт отменён")
                pending.rename(final)
                attempt.published = True

        try:
            if attempt.project is not None:
                from backend import pipeline

                return pipeline.build(attempt.project, run_id, stop, progress, publish)
            assert build is not None
            return build(params, run_id, stop, progress)
        except Exception as exc:
            if isinstance(exc, InterruptedError) and stop.is_set():
                return ipc.Stopped(
                    type="event", event="stopped", runId=run_id, stage="build"
                )
            logger.exception("Ошибка обработчика сборки %s", run_id)
            return ipc.Failed(
                type="event",
                event="failed",
                runId=run_id,
                stage="build",
                error=ipc.Error(
                    code="buildFailed",
                    stage="build",
                    message=str(exc) or type(exc).__name__,
                ),
            )

    def run(attempt: _Attempt, params: dict[str, object]) -> None:
        nonlocal active
        result: ipc.Event
        # @requirement REQ-GEN-015
        if attempt.experiment:

            def publish_result(
                pending: Path, final: Path, replace: bool = True
            ) -> None:
                with lock:
                    if active is not attempt or attempt.stop.is_set():
                        raise InterruptedError("Операция отменена")
                    if isinstance(
                        attempt.experiment,
                        (
                            cast_commands.Selection,
                            scene_commands.Selection,
                            dialogue_commands.Selection,
                            audit_commands.Selection,
                            narrative_commands.Selection,
                            continuity_commands.Selection,
                            recheck_commands.Selection,
                        ),
                    ):
                        projects.snapshot({"inputRevision": params["inputRevision"]})
                    if isinstance(attempt.experiment, cast_commands.Selection):
                        attempt.experiment.check()
                    if isinstance(attempt.experiment, narrative_commands.Selection):
                        attempt.experiment.analysis.check()
                    if isinstance(
                        attempt.experiment,
                        (continuity_commands.Selection, recheck_commands.Selection),
                    ):
                        attempt.experiment.check_film()
                    if isinstance(attempt.experiment, scene_commands.Selection):
                        attempt.experiment.publish(pending, final)
                    elif not replace:
                        publish_new(pending, final)
                    else:
                        pending.replace(final)
                    attempt.published = True

            def publish_first(pending: Path, final: Path) -> None:
                publish_result(pending, final, replace=False)

            if isinstance(attempt.experiment, recheck_commands.Selection):
                result = recheck_commands.run(
                    attempt.experiment,
                    attempt.run_id,
                    attempt.stop,
                    progress,
                    publish_first,
                )
            elif isinstance(attempt.experiment, continuity_commands.Selection):
                result = continuity_commands.run(
                    attempt.experiment,
                    attempt.run_id,
                    attempt.stop,
                    progress,
                    publish_first,
                )
            elif isinstance(attempt.experiment, narrative_commands.Selection):
                result = narrative_commands.run(
                    attempt.experiment,
                    attempt.run_id,
                    attempt.stop,
                    progress,
                    publish_result,
                    publish_first=publish_first,
                )
            elif isinstance(attempt.experiment, audit_commands.Selection):
                result = audit_commands.run(
                    attempt.experiment,
                    attempt.run_id,
                    attempt.stop,
                    progress,
                    publish_first,
                )
            elif isinstance(attempt.experiment, scene_commands.Selection):
                result = scene_commands.run(
                    attempt.experiment,
                    attempt.run_id,
                    attempt.stop,
                    progress,
                    publish_result,
                )
            elif isinstance(attempt.experiment, cast_commands.Selection):
                result = cast_commands.run(
                    attempt.experiment,
                    attempt.run_id,
                    attempt.stop,
                    progress,
                    publish_result,
                )
            elif isinstance(attempt.experiment, dialogue_commands.Selection):
                result = dialogue_commands.run(
                    attempt.experiment,
                    attempt.run_id,
                    attempt.stop,
                    progress,
                    publish_result,
                    publish_first=publish_first,
                )
            else:
                result = transcription_commands.run(
                    attempt.experiment,
                    attempt.run_id,
                    attempt.stop,
                    progress,
                    publish_result,
                )
        elif attempt.model:
            result = model_commands.download(
                attempt.model, attempt.run_id, attempt.stop, progress, params
            )
        else:
            result = run_build(params, attempt)
        with lock:
            # @requirement REQ-RUN-005
            if (
                result["event"] in ("auditReady", "continuityReady", "castReady")
                and attempt.stop.is_set()
            ):
                # Для сохранённого отчёта или неизменённого каталога публикации нет.
                result = ipc.Stopped(
                    type="event",
                    event="stopped",
                    runId=attempt.run_id,
                    stage=result["stage"],
                )
            # @requirement REQ-RUN-006
            active = None
            write(result)

    def dispatch(command: ipc.Command) -> None:
        nonlocal ready, active, worker, transcript_epoch, cast_epoch
        method, params = command["method"], command["params"]

        def success(**fields: object) -> ipc.Success:
            return ipc.Success(
                type="response", requestId=command["requestId"], result=fields
            )

        def reply(**fields: object) -> None:
            write(success(**fields))

        def fail(code: str, message: str) -> None:
            write(
                ipc.Failure(
                    type="response",
                    requestId=command["requestId"],
                    error=ipc.Error(code=code, stage=method, message=message),
                )
            )

        if method == "hello":
            version = params.get("protocolVersion")
            ready = type(version) is int and version == ipc.PROTOCOL_VERSION
            if ready:
                reply(protocolVersion=ipc.PROTOCOL_VERSION)
            else:
                fail(
                    "incompatibleProtocol",
                    f"Ожидалась версия протокола {ipc.PROTOCOL_VERSION}",
                )
        elif not ready:
            fail("handshakeRequired", "Сначала согласуйте версию протокола")
        elif method == "stop":
            if active and not active.published and active.run_id == params.get("runId"):
                active.stop.set()
                reply(runId=active.run_id, accepted=True)
            else:
                fail("notRunning", "Нет такой активной операции")
        elif method in ("versions", "transfer", "exportTranscript"):
            if active and method != "versions":
                fail("busy", "Уже выполняется другая операция")
                return
            fields = params.copy()
            build_id = fields.pop("buildId", None) if method == "transfer" else None
            transcript_id = (
                fields.pop("transcriptId", None)
                if method == "exportTranscript"
                else None
            )
            try:
                project = projects.snapshot(fields)
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                fail("projectError", f"Ошибка проекта: {exc}")
                return
            if method == "versions":

                def read_versions(snapshot: ProjectFile) -> None:
                    try:
                        from backend import history

                        versions = history.versions(snapshot)
                    except Exception as exc:
                        logger.exception("Ошибка чтения истории")
                        with lock:
                            fail("versionsFailed", str(exc) or type(exc).__name__)
                    else:
                        with lock:
                            reply(versions=versions)

                reader.submit(read_versions, project)
                return
            if method == "exportTranscript":
                if not isinstance(transcript_id, str) or not transcript_id:
                    fail("invalidParams", "Укажите идентификатор расшифровки")
                    return
                try:
                    from backend.generation.transcript_csv import export_transcript

                    path, count = export_transcript(project, transcript_id)
                except Exception as exc:
                    logger.exception("Ошибка выгрузки расшифровки")
                    fail("exportTranscriptFailed", str(exc) or type(exc).__name__)
                else:
                    reply(path=str(path), count=count)
                return
            try:
                if not isinstance(build_id, str) or not build_id:
                    fail("invalidParams", "Укажите идентификатор сборки")
                    return
                from backend import history, resolve

                # @requirement REQ-OUT-011
                timeline = resolve.transfer(history.folder(project, build_id))
            except Exception as exc:
                logger.exception("Ошибка команды %s", method)
                fail(f"{method}Failed", str(exc) or type(exc).__name__)
            else:
                # @requirement REQ-OUT-012
                reply(timelineFile=str(timeline))
        elif method in project_commands.METHODS:
            # @requirement REQ-UI-007
            if active and method != "recent":
                fail("busy", "Уже выполняется другая операция")
                return
            try:
                result = projects.execute(method, params)
            except FileExistsError:
                fail("projectExists", "В этой папке уже есть проект")
            except (OSError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
                fail("projectError", f"Ошибка проекта: {exc}")
            else:
                if method == "clearCache":
                    transcript_epoch += 1
                    cast_epoch += 1
                reply(**result)
        elif method in ("localModels", "probeModel"):

            def diagnose() -> None:
                try:
                    if reader_stop.is_set():
                        raise InterruptedError("Проверка отменена")
                    diagnosis = local_commands.execute(method, params)
                except Exception as exc:
                    logger.exception("Ошибка проверки локальной модели: %s", method)
                    with lock:
                        code = (
                            "invalidParams"
                            if isinstance(exc, ValueError)
                            else f"{method}Failed"
                        )
                        fail(code, str(exc) or type(exc).__name__)
                else:
                    with lock:
                        reply(**diagnosis)

            diagnostics.submit(diagnose)
        elif method == "setModelRoot":
            if active:
                fail("busy", "Уже выполняется другая операция")
                return
            root = params.get("root")
            if (
                params.keys() != {"root"}
                or not isinstance(root, str)
                or (root and not storage.valid_path(root))
            ):
                fail("invalidParams", "Укажите полный путь или пустую строку")
                return
            try:
                storage.save(models.standard_root(), root)
            except (models.ModelError, OSError, RuntimeError):
                fail("modelsUnavailable", "Не удалось сохранить папку моделей")
                return
            reply()
        elif method == "models":
            if params and (
                params.keys() != {"locations"} or params["locations"] is not True
            ):
                fail("invalidParams", "Допускается только locations: true")
                return
            try:
                catalog = model_commands.catalog(locations=bool(params))
            except models.ModelError as exc:
                fail("modelsUnavailable", str(exc))
                return
            except (OSError, RuntimeError):
                fail("modelsUnavailable", "Не удалось прочитать каталог моделей")
                return
            if active and active.model:
                catalog["activeDownload"] = ipc.ActiveDownload(
                    runId=active.run_id,
                    bundleId=active.model.bundle_id,
                    revision=active.model.revision,
                )
            reply(**catalog)
        elif method in (
            "download",
            "build",
            "transcribe",
            "transcript",
            "generateDialogue",
            "dialogue",
            "audit",
            "generateAudit",
            "saveAudit",
            "sceneSources",
            "scenes",
            "generateScenes",
            "saveScenes",
            "narrative",
            "generateNarrative",
            "continuity",
            "generateContinuity",
            "rechecks",
            "recheck",
            "generateRecheck",
            "insights",
            "insight",
            "generateInsight",
            "recognizeCast",
            "cast",
            "castFaces",
            "editCast",
        ):
            if active:
                fail("busy", "Уже выполняется другая операция")
                return
            model = None
            project = None
            experiment: Experiment | None = None
            if method not in ("download", "build"):
                fields = params.copy()
                revision = fields.pop("inputRevision", None)
                try:
                    saved = projects.snapshot({"inputRevision": revision})
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    fail("projectError", f"Ошибка проекта: {exc}")
                    return
                try:
                    if method == "editCast":
                        edited = cast_commands.edit(saved, fields)
                        cast_epoch += 1
                        reply(cast=edited)
                        return
                    if method == "sceneSources":
                        if fields:
                            raise ValueError("Лишние параметры списка хронологий")
                    elif method == "saveAudit":
                        version = fields.pop("auditId", None)
                        decisions = fields.pop("decisions", None)
                        choice = audit_commands.selection(saved, fields)
                        report = audit_commands.save(choice, version, decisions)
                        transcript_epoch += 1
                        reply(report=report)
                        return
                    elif method in ("audit", "generateAudit"):
                        experiment = audit_commands.selection(saved, fields)
                    elif method in ("scenes", "generateScenes", "saveScenes"):
                        scenes = (
                            fields.pop("scenes", None)
                            if method == "saveScenes"
                            else None
                        )
                        experiment = scene_commands.selection(saved, fields, method)
                        if method == "saveScenes":
                            analysis = scene_commands.save(experiment, scenes)
                            transcript_epoch += 1
                            reply(analysis=analysis)
                            return
                    elif method in ("narrative", "generateNarrative"):
                        experiment = narrative_commands.selection(saved, fields)
                    elif method in ("continuity", "generateContinuity"):
                        experiment = continuity_commands.selection(saved, fields)
                    elif method in (
                        "rechecks",
                        "recheck",
                        "generateRecheck",
                        "insights",
                        "insight",
                        "generateInsight",
                    ):
                        experiment = recheck_commands.selection(saved, fields, method)
                    elif method == "recognizeCast":
                        experiment = cast_commands.selection(saved, fields)
                    elif method in ("generateDialogue", "dialogue"):
                        experiment = dialogue_commands.selection(
                            saved, fields, method == "dialogue"
                        )
                    elif method in ("transcribe", "transcript"):
                        experiment = transcription_commands.selection(
                            saved, projects.probe, fields, method == "transcript"
                        )
                except transcription_commands.InvalidModel as exc:
                    fail("invalidModel", str(exc))
                    return
                except ValueError as exc:
                    fail("invalidParams", str(exc))
                    return
                except Exception as exc:
                    logger.exception("Ошибка команды %s", method)
                    fail(f"{method}Failed", str(exc) or type(exc).__name__)
                    return
                if method in (
                    "transcript",
                    "dialogue",
                    "audit",
                    "cast",
                    "castFaces",
                    "sceneSources",
                    "scenes",
                    "narrative",
                    "continuity",
                    "rechecks",
                    "recheck",
                    "insights",
                    "insight",
                ):
                    epoch = transcript_epoch
                    catalog_epoch = cast_epoch
                    reads_cast = method in ("cast", "castFaces")
                    check_film = reads_cast or method in (
                        "dialogue",
                        "audit",
                        "scenes",
                        "sceneSources",
                        "narrative",
                        "continuity",
                        "rechecks",
                        "recheck",
                        "insights",
                        "insight",
                    )
                    depends_on_cast = (
                        reads_cast
                        or method == "sceneSources"
                        or (
                            method
                            in (
                                "dialogue",
                                "audit",
                                "scenes",
                                "narrative",
                                "continuity",
                                "rechecks",
                                "recheck",
                                "insights",
                                "insight",
                            )
                            and params.get("mode") == "characters"
                        )
                    )

                    def read_result() -> None:
                        try:
                            source_key = (
                                cast_commands.source_key(saved) if check_film else None
                            )
                            if method == "sceneSources":
                                response = success(
                                    sources=scene_commands.sources(saved)
                                )
                            elif isinstance(experiment, audit_commands.Selection):
                                response = success(**audit_commands.read(experiment))
                            elif isinstance(experiment, narrative_commands.Selection):
                                response = success(
                                    result=narrative_commands.read(experiment)
                                )
                            elif isinstance(experiment, continuity_commands.Selection):
                                response = success(
                                    result=continuity_commands.read(experiment)
                                )
                            elif isinstance(experiment, recheck_commands.Selection):
                                response = success(
                                    **recheck_commands.read(experiment, reader_stop)
                                )
                            elif isinstance(experiment, scene_commands.Selection):
                                response = success(
                                    analysis=scene_commands.read(experiment)
                                )
                            elif isinstance(experiment, dialogue_commands.Selection):
                                response = success(
                                    dialogue=dialogue_commands.read(experiment)
                                )
                            elif isinstance(
                                experiment, transcription_commands.Selection
                            ):
                                response = success(
                                    transcript=transcription_commands.read(
                                        experiment, reader_stop
                                    )
                                )
                            else:
                                response = success(
                                    **cast_commands.read(saved, method, fields)
                                )
                            line = json.dumps(response, ensure_ascii=False)
                        except InterruptedError:
                            with lock:
                                fail(f"{method}Failed", "Чтение результата отменено")
                            return
                        except Exception as exc:
                            logger.exception("Ошибка чтения %s", method)
                            with lock:
                                fail(f"{method}Failed", str(exc) or type(exc).__name__)
                            return
                        with lock:
                            if (
                                projects.revision != revision
                                or (not reads_cast and epoch != transcript_epoch)
                                or (depends_on_cast and catalog_epoch != cast_epoch)
                            ):
                                fail("projectError", "Проект или результат изменились")
                                return
                            if check_film:
                                try:
                                    projects.snapshot({"inputRevision": revision})
                                    if source_key != cast_commands.source_key(saved):
                                        raise ValueError("MKV изменился")
                                except (OSError, ValueError, RuntimeError) as exc:
                                    fail("projectError", f"Ошибка проекта: {exc}")
                                    return
                            print(line, file=output, flush=True)

                    reader.submit(read_result)
                    return
                if method == "recognizeCast":
                    cast_epoch += 1
                else:
                    transcript_epoch += 1
            elif method == "download":
                model = model_commands.selection(params)
                if model is None:
                    fail(
                        "invalidModel",
                        "Укажите bundleId и revision из каталога и не более одного полного пути destination или existing",
                    )
                    return
            elif build is None or (accepts_build and not accepts_build(params)):
                if projects.current is None:
                    fail("notImplemented", "Операция build пока недоступна")
                    return
                try:
                    project = projects.snapshot(params)
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    fail("projectError", f"Ошибка проекта: {exc}")
                    return
            active = _Attempt(uuid4().hex, Event(), model, project, experiment)
            worker = Thread(target=run, args=(active, params))
            worker.start()
            reply(runId=active.run_id)
        else:
            fail("notImplemented", f"Операция {method} пока недоступна")

    try:
        for line in source:
            try:
                command = json.loads(line)
            except json.JSONDecodeError:
                print("Некорректный JSON", file=sys.stderr)
                continue
            if not (
                isinstance(command, dict)
                and command.get("type") == "command"
                and isinstance(command.get("requestId"), str)
                and isinstance(command.get("method"), str)
                and isinstance(command.get("params"), dict)
            ):
                print("Некорректная команда", file=sys.stderr)
                continue
            with lock:
                dispatch(cast(ipc.Command, command))
    finally:
        reader_stop.set()
        with lock:
            if active and not active.published:
                active.stop.set()
        if worker:
            worker.join()
        reader.shutdown()
        diagnostics.shutdown()
