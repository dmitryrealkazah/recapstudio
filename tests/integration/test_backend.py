import json
import subprocess
import sys
from pathlib import Path

import pytest

PYTHON = [sys.executable, "-X", "utf8", "-u", "-m"]
FIXTURES = Path("tests/fixtures")


def test_module_starts_without_writing_diagnostics_to_stdout() -> None:
    process = subprocess.run(
        [*PYTHON, "backend"],
        input=b"",
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert process.stdout == b""
    assert b"RecapStudio backend" in process.stderr


@pytest.mark.parametrize("name", ["ipc", "incompatible"])
def test_handshake_and_no_fake_build(name: str) -> None:
    hello, response, *_ = (FIXTURES / f"{name}.jsonl").read_bytes().splitlines()
    build = (FIXTURES / "ipc.jsonl").read_bytes().splitlines()[8]
    process = subprocess.run(
        [*PYTHON, "backend"],
        input=b"\n".join([hello, build, b""]),
        capture_output=True,
        check=True,
        timeout=10,
    )
    first, second = map(json.loads, process.stdout.splitlines())
    assert first == json.loads(response)
    assert second["requestId"] == "q5"
    assert second["error"]["code"] == (
        "notImplemented" if name == "ipc" else "handshakeRequired"
    )


def test_split_utf8_and_multiple_commands() -> None:
    hello = (FIXTURES / "ipc.jsonl").read_bytes().splitlines()[0]
    request = json.loads(hello)
    request.update(method="Не удалось", requestId="кириллица")
    data = json.dumps(request, ensure_ascii=False).encode()
    split = data.index("Не удалось".encode()) + 1
    with subprocess.Popen(
        [*PYTHON, "backend"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        assert child.stdin and child.stdout
        child.stdin.write(hello + b"\n" + data[:split])
        child.stdin.flush()
        assert json.loads(child.stdout.readline())["result"]["protocolVersion"] == 1
        output, _ = child.communicate(data[split:] + b"\n" + hello + b"\n", timeout=10)
        error, ready = map(json.loads, output.splitlines())
        assert error["requestId"] == "кириллица"
        assert error["error"]["stage"] == "Не удалось"
        assert ready["requestId"] == "q1"


def test_stop_before_eof_and_no_second_outcome() -> None:
    commands = (FIXTURES / "ipc.jsonl").read_bytes().splitlines()
    with subprocess.Popen(
        [*PYTHON, "tests.integration.test_ipc_peer", "stop"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        assert child.stdin and child.stdout
        child.stdin.write(commands[0] + b"\n" + commands[14] + b"\n")
        child.stdin.flush()
        assert json.loads(child.stdout.readline()) == json.loads(commands[1])
        run = json.loads(child.stdout.readline())["result"]
        assert json.loads(child.stdout.readline()) == {
            **json.loads(commands[16]),
            **run,
        }
        stop = {**json.loads(commands[17]), "params": run}
        child.stdin.write(json.dumps(stop).encode() + b"\n")
        child.stdin.flush()
        assert json.loads(child.stdout.readline())["result"] == {
            **run,
            "accepted": True,
        }
        assert json.loads(child.stdout.readline()) == {
            **json.loads(commands[19]),
            **run,
        }
        rest, _ = child.communicate(timeout=10)
        assert not rest and child.returncode == 0


# @verifies REQ-RUN-003
def test_exception_is_a_single_failure() -> None:
    commands = (FIXTURES / "ipc.jsonl").read_bytes().splitlines()
    child = subprocess.run(
        [*PYTHON, "tests.integration.test_ipc_peer", "fail"],
        input=commands[0] + b"\n" + commands[8] + b"\n",
        capture_output=True,
        timeout=10,
        check=True,
    )
    _, receipt, failure = map(json.loads, child.stdout.splitlines())
    assert failure["runId"] == receipt["result"]["runId"]
    assert failure["event"] == "failed"
    assert failure["error"] == {
        "code": "buildFailed",
        "stage": "build",
        "message": "Сбой",
    }
