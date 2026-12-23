"""JSON Lines v1. Сборка, загрузка и распознавание делят один рабочий слот."""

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
from backend.contracts import ModelVersion, ipc
from backend.ipc import model_commands, project_commands, transcription_commands
from backend.project import ProjectFile

logger = logging.getLogger(__name__)

type Terminal = ipc.Completed | ipc.Stopped | ipc.Failed
type Build = Callable[
    [dict[str, object], str, Event, Callable[[ipc.Progress], None]], Terminal
]


@dataclass
class _Attempt:
    run_id: str
    stop: Event
    model: ModelVersion | None
    project: ProjectFile | None
    speech: transcription_commands.Selection | None = None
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
    reader_stop = Event()
    transcript_epoch = 0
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
        if attempt.speech:

            def publish_transcript(pending: Path, final: Path) -> None:
                with lock:
                    if active is not attempt or attempt.stop.is_set():
                        raise InterruptedError("Распознавание отменено")
                    pending.replace(final)
                    attempt.published = True

            result = transcription_commands.run(
                attempt.speech,
                attempt.run_id,
                attempt.stop,
                progress,
                publish_transcript,
            )
        elif attempt.model:
            result = model_commands.download(
                attempt.model, attempt.run_id, attempt.stop, progress
            )
        else:
            result = run_build(params, attempt)
        with lock:
            # @requirement REQ-RUN-006
            active = None
            write(result)

    def dispatch(command: ipc.Command) -> None:
        nonlocal ready, active, worker, transcript_epoch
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
                reply(**result)
        elif method == "models":
            if params:
                fail("invalidParams", "Список моделей не принимает параметров")
                return
            try:
                catalog = model_commands.catalog()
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
        elif method in ("download", "build", "transcribe", "transcript"):
            if active:
                fail("busy", "Уже выполняется другая операция")
                return
            model = None
            project = None
            speech = None
            if method in ("transcribe", "transcript"):
                fields = params.copy()
                revision = fields.pop("inputRevision", None)
                try:
                    saved = projects.snapshot({"inputRevision": revision})
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    fail("projectError", f"Ошибка проекта: {exc}")
                    return
                try:
                    speech = transcription_commands.selection(
                        saved, projects.probe, fields, method == "transcript"
                    )
                except transcription_commands.InvalidModel as exc:
                    fail("invalidModel", str(exc))
                    return
                except ValueError as exc:
                    fail("invalidParams", str(exc))
                    return
                if method == "transcript":
                    epoch = transcript_epoch

                    def read_transcript(
                        choice: transcription_commands.Selection,
                    ) -> None:
                        try:
                            transcript = transcription_commands.read(
                                choice, reader_stop
                            )
                            line = json.dumps(
                                success(transcript=transcript), ensure_ascii=False
                            )
                        except InterruptedError:
                            with lock:
                                fail("transcriptFailed", "Чтение расшифровки отменено")
                            return
                        except Exception as exc:
                            logger.exception("Ошибка чтения расшифровки")
                            with lock:
                                fail("transcriptFailed", str(exc) or type(exc).__name__)
                            return
                        with lock:
                            if (
                                projects.revision != revision
                                or epoch != transcript_epoch
                            ):
                                fail(
                                    "projectError", "Проект или расшифровка изменились"
                                )
                            else:
                                print(line, file=output, flush=True)

                    reader.submit(read_transcript, speech)
                    return
                transcript_epoch += 1
            elif method == "download":
                model = model_commands.selection(params)
                if model is None:
                    fail(
                        "invalidModel",
                        "Укажите только bundleId и revision комплекта из каталога",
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
            active = _Attempt(uuid4().hex, Event(), model, project, speech)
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
