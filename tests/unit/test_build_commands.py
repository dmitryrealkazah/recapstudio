"""Занятый слот освобождается только после завершения обработчика."""

import json
from collections.abc import Callable, Iterator
from threading import Event
from unittest.mock import MagicMock

from backend.contracts import ipc
from backend.ipc import serve


# @verifies REQ-UI-007
# @verifies REQ-RUN-006
def test_stop_does_not_free_slot_until_terminal_event() -> None:
    release = Event()
    stopped = Event()
    messages = []

    def write(line: str) -> None:
        if line.strip():
            message = json.loads(line)
            messages.append(message)
            if message.get("event") == "stopped":
                stopped.set()

    def build(
        params: dict[str, object],
        run_id: str,
        stop: Event,
        progress: Callable[[ipc.Progress], None],
    ) -> ipc.Stopped:
        assert stop.wait(5) and release.wait(5)
        return ipc.Stopped(type="event", event="stopped", runId=run_id, stage="build")

    def command(method: str, **params: object) -> str:
        return json.dumps(
            ipc.Command(type="command", method=method, requestId=method, params=params)
        )

    def commands() -> Iterator[str]:
        yield command("hello", protocolVersion=1)
        yield command("build")
        first = messages[-1]["result"]
        yield command("stop", **first)
        for method in ("open", "clearCache", "materials", "build"):
            yield command(method)
            assert messages[-1]["error"]["code"] == "busy"
        release.set()
        assert stopped.wait(5)
        yield command("build")
        assert messages[-1]["result"] != first
        yield command("stop", **first)
        assert messages[-1]["error"]["code"] == "notRunning"

    source, output = MagicMock(), MagicMock()
    source.__iter__.return_value = commands()
    output.write.side_effect = write
    serve(source, output, build)
    assert [m["event"] for m in messages if "event" in m] == ["stopped", "stopped"]
