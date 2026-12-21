"""Подключается только тестами Rust и Python, не через команды приложения."""

import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event

from backend.contracts import ipc
from backend.ipc import serve


def wait_for_stop(
    params: dict[str, object],
    run: str,
    stop: Event,
    progress: Callable[[ipc.Progress], None],
) -> ipc.Stopped:
    if sys.argv[1] == "fail":
        raise ValueError("Сбой")
    event = ipc.Progress(
        type="event",
        event="progress",
        runId=run,
        stage="selection",
        current=2,
        total=4,
        phraseId="002",
    )
    if sys.argv[1] == "stubborn":
        if sys.platform == "win32":
            # Держим stdout и в потомке настоящего интерпретатора.
            with subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(20)"],
                stdin=subprocess.DEVNULL,
                stdout=sys.stdout,
            ) as descendant:
                progress(event)
                descendant.wait()
        else:
            progress(event)
            time.sleep(20)
        raise TimeoutError("Не сработало принудительное завершение")
    progress(event)
    if not stop.wait(10):
        raise TimeoutError("Не получена команда остановки")
    return ipc.Stopped(type="event", event="stopped", runId=run, stage="selection")


def replay() -> None:
    lines = Path("tests/fixtures/ipc.jsonl").read_bytes().splitlines(keepends=True)
    for line in lines[2:7]:
        if json.loads(line)["type"] == "command":
            assert json.loads(sys.stdin.readline()) == json.loads(line)
        else:
            sys.stdout.buffer.write(line)
    batch = lines[7] + b"".join(
        line for line in lines[8:] if json.loads(line)["type"] != "command"
    )
    split = batch.index("Не удалось".encode()) + 1
    sys.stdout.buffer.write(batch[:split])
    assert sys.stdin.readline()
    sys.stdout.buffer.write(batch[split:])


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("stop", "fail", "stubborn"):
        serve(sys.stdin, sys.stdout, wait_for_stop)
    else:
        hello = json.loads(sys.stdin.readline())
        if mode == "incompatible":
            print(
                Path("tests/fixtures/incompatible.jsonl")
                .read_text("utf8")
                .splitlines()[1]
                .replace("q0", hello["requestId"])
            )
        else:
            print(
                json.dumps(
                    {
                        "type": "response",
                        "requestId": hello["requestId"],
                        "result": {"protocolVersion": 1},
                    }
                )
            )
            if mode == "replay":
                replay()
            elif mode == "diagnostics":
                sys.stderr.buffer.write(b"\xff\n")
                for _ in range(2):
                    request = json.loads(sys.stdin.readline())
                    print("Диагностика продолжается", file=sys.stderr, flush=True)
                    print(
                        json.dumps(
                            {
                                "type": "response",
                                "requestId": request["requestId"],
                                "result": {},
                            }
                        )
                    )
            elif mode == "materials":
                command = json.loads(sys.stdin.readline())
                assert command["method"] == "materials"
                assert command["params"] == {
                    "inputRevision": "v1",
                    "film": r"C:\Мой фильм\фильм.mkv",
                    "csv": r"C:\план.csv",
                    "voiceDir": r"C:\Диктор",
                    "radiusSeconds": 2,
                }
                print(
                    json.dumps(
                        {
                            "type": "response",
                            "requestId": command["requestId"],
                            "result": {"inputRevision": "v2"},
                        }
                    )
                )
            elif mode == "crash":
                sys.stdin.readline()
                sys.exit(1)
