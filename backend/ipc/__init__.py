"""JSON Lines v1. Чтение команд не ждёт окончания сборки."""

import json
import logging
import sys
from collections.abc import Callable
from threading import Event, Lock, Thread
from typing import TextIO, cast
from uuid import uuid4

from backend.contracts import ipc

logger = logging.getLogger(__name__)

type Terminal = ipc.Completed | ipc.Stopped | ipc.Failed
type Build = Callable[
    [dict[str, object], str, Event, Callable[[ipc.Progress], None]], Terminal
]


def serve(
    source: TextIO,
    output: TextIO,
    build: Build | None = None,
    *,
    accepts_build: Callable[[dict[str, object]], bool] | None = None,
) -> None:
    lock = Lock()
    ready = False
    active: tuple[str, Event] | None = None
    worker: Thread | None = None

    def write(message: ipc.Response | ipc.Event) -> None:
        print(json.dumps(message, ensure_ascii=False), file=output, flush=True)

    def progress(event: ipc.Progress) -> None:
        with lock:
            write(event)

    # @requirement REQ-RUN-003
    def run(
        handler: Build, params: dict[str, object], run_id: str, stop: Event
    ) -> None:
        nonlocal active
        try:
            result = handler(params, run_id, stop, progress)
        except Exception as exc:
            logger.exception("Ошибка обработчика сборки %s", run_id)
            result = ipc.Failed(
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
            if active and active[0] == params.get("runId"):
                active[1].set()
                reply(runId=active[0], accepted=True)
            else:
                fail("notRunning", "Нет такой активной сборки")
        elif (
            method == "build"
            and build is not None
            and (accepts_build is None or accepts_build(params))
        ):
            if active:
                fail("busy", "Сборка уже выполняется")
                return
            run_id, stop = uuid4().hex, Event()
            worker = Thread(target=run, args=(build, params, run_id, stop))
            worker.start()
            active = run_id, stop
            reply(runId=run_id)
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
                active[1].set()
        if worker:
            worker.join()
