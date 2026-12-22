"""Первый запуск конвейера через открытый канал команд Tauri."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import PIPE, Popen
from typing import Any


# @verifies REQ-RUN-002
# @verifies REQ-RUN-003
def test_first_build_with_open_stdin(tmp_path: Path) -> None:
    env = dict(os.environ, LOCALAPPDATA=str(tmp_path), XDG_DATA_HOME=str(tmp_path))
    with (
        Popen(
            [sys.executable, "-X", "utf8", "-u", "-m", "backend"],
            stdin=PIPE,
            stdout=PIPE,
            encoding="utf-8",
            env=env,
        ) as child,
        ThreadPoolExecutor(max_workers=1) as reader,
    ):
        assert child.stdin and child.stdout
        commands, responses = child.stdin, child.stdout

        def read() -> dict[str, Any]:
            # Такой же предел ожидания hello, как в src-tauri/src/lib.rs.
            line = reader.submit(responses.readline).result(timeout=10)
            message = json.loads(line)
            assert isinstance(message, dict)
            return message

        def call(method: str, **params: object) -> dict[str, Any]:
            cmd = {
                "type": "command",
                "requestId": method,
                "method": method,
                "params": params,
            }
            print(json.dumps(cmd), file=commands, flush=True)
            reply = read()
            assert reply["requestId"] == method
            result = reply["result"]
            assert isinstance(result, dict)
            return result

        try:
            assert call("hello", protocolVersion=1) == {"protocolVersion": 1}
            project = call(
                "create", path=str(tmp_path / "Проект"), name="Тест", radiusSeconds=2
            )
            run = call("build", inputRevision=project["inputRevision"])
            assert read() == {
                "type": "event",
                "event": "progress",
                "stage": "validate",
                "runId": run["runId"],
            }
            failed = read()
            assert failed["runId"] == run["runId"] and failed["event"] == "failed"
            assert failed["stage"] == "validate"
            assert "MKV и CSV" in failed["error"]["message"]
            commands.close()
            assert child.wait(timeout=10) == 0
        finally:
            # При тайм-ауте сначала разблокируем readline, затем ждём reader.
            if child.poll() is None:
                child.kill()
