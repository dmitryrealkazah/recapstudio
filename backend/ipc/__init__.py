"""JSON Lines v1. Чтение команд не ждёт окончания сборки или загрузки."""

import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event, Lock, Thread
from typing import TextIO, cast
from uuid import uuid4

from backend import models
from backend.contracts import ModelVersion, ipc
from backend.ipc import model_commands, project_commands

logger = logging.getLogger(__name__)

type Terminal = ipc.Completed | ipc.Stopped | ipc.Failed
type Build = Callable[
    [dict[str, object], str, Event, Callable[[ipc.Progress], None]], Terminal
]


@dataclass(frozen=True)
class _Attempt:
    run_id: str
    stop: Event
    model: ModelVersion | None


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
    projects = project_commands.Session()

    def write(message: ipc.Response | ipc.Event) -> None:
        print(json.dumps(message, ensure_ascii=False), file=output, flush=True)

    def progress(event: ipc.Progress) -> None:
        with lock:
            write(event)

    # @requirement REQ-RUN-003
    def run_build(params: dict[str, object], run_id: str, stop: Event) -> Terminal:
        assert build is not None
        try:
            return build(params, run_id, stop, progress)
        except Exception as exc:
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
        if attempt.model:
            result: ipc.Event = model_commands.download(
                attempt.model, attempt.run_id, attempt.stop, progress
            )
        else:
            result = run_build(params, attempt.run_id, attempt.stop)
        with lock:
            active = None
            write(result)

    def dispatch(command: ipc.Command) -> None:
        nonlocal ready, active, worker
        method, params = command["method"], command["params"]

        def reply(**fields: object) -> None:
            write(
                ipc.Success(
                    type="response", requestId=command["requestId"], result=fields
                )
            )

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
            if active and active.run_id == params.get("runId"):
                active.stop.set()
                reply(runId=active.run_id, accepted=True)
            else:
                fail("notRunning", "Нет такой активной операции")
        elif method in project_commands.METHODS:
            if active and method != "recent":
                fail("busy", "Уже выполняется сборка или загрузка модели")
                return
            try:
                result = projects.execute(method, params)
            except FileExistsError:
                fail("projectExists", "В этой папке уже есть проект")
            except (OSError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
                fail("projectError", f"Ошибка проекта: {exc}")
            else:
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
        elif method == "download" or (
            method == "build"
            and build is not None
            and (accepts_build is None or accepts_build(params))
        ):
            if active:
                fail("busy", "Уже выполняется сборка или загрузка модели")
                return
            model = None
            if method == "download":
                model = model_commands.selection(params)
                if model is None:
                    fail(
                        "invalidModel",
                        "Укажите только bundleId и revision комплекта из каталога",
                    )
                    return
            active = _Attempt(uuid4().hex, Event(), model)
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
        with lock:
            if active:
                active.stop.set()
        if worker:
            worker.join()
