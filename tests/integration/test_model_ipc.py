"""Отдельный процесс для Python и Angular: настоящий backend, без сети и весов."""

import hashlib
import json
import os
import runpy
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pytest

from backend import models
from backend.contracts import ModelVersion, Weights
from backend.models.catalog import CANDIDATES

PAIR = CANDIDATES[1]
SELECT = {"bundleId": PAIR.model.bundle_id, "revision": PAIR.model.revision}
HELLO = {"protocolVersion": 1}


def simulated(
    model: ModelVersion, stop: Event, progress: models.Progress
) -> models.Entry:
    assert model == PAIR.model
    progress(
        "download", PAIR.language.size_bytes, PAIR.size_bytes, PAIR.mmproj.filename
    )
    if sys.argv[1] == "wait":
        assert stop.wait(10)
        raise models.Cancelled
    progress("verify", PAIR.size_bytes, PAIR.size_bytes, PAIR.mmproj.filename)
    return models.Entry(PAIR, "downloaded")


def small(file: Weights, data: bytes) -> Weights:
    return replace(file, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


class BlockedRead(BytesIO):
    def read1(self, size: int | None = -1, /) -> bytes:
        print("blocked", os.getpid(), file=sys.stderr, flush=True)
        Event().wait(30)
        raise TimeoutError


def peer(mode: str) -> None:
    pair = PAIR
    opener = Mock()
    opener.open.side_effect = AssertionError("Сеть запрещена")
    if mode in ("wait", "large"):
        models.download = Mock(side_effect=simulated)
    else:
        pair = replace(
            PAIR,
            language=small(PAIR.language, b"abc"),
            mmproj=small(PAIR.mmproj, b"de"),
        )
        second: BytesIO | Exception = BytesIO(b"de")
        if mode == "short":
            second = BytesIO(b"d")
        elif mode == "corrupt":
            second = BytesIO(b"df")
        elif mode == "error":
            second = RuntimeError("https://private.example/token")
        elif mode == "blocked":
            second = BlockedRead()
        opener.open.side_effect = [BytesIO(b"abc"), second]
    with (
        patch.object(models, "CANDIDATES", (pair,)),
        patch.object(models, "build_opener", return_value=opener),
    ):
        runpy.run_module("backend", run_name="__main__")
    if mode in ("wait", "large", "offline"):
        opener.open.assert_not_called()
    else:
        assert opener.open.call_count == 2


class Client:
    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self.process = process
        self.sequence = 0

    def read(self) -> dict[str, Any]:
        assert self.process.stdout
        message: dict[str, Any] = json.loads(self.process.stdout.readline())
        assert "https://" not in str(message)
        return message

    def call(self, method: str, **params: object) -> dict[str, Any]:
        self.sequence += 1
        key = f"q{self.sequence}"
        command = {
            "type": "command",
            "requestId": key,
            "method": method,
            "params": params,
        }
        assert self.process.stdin
        self.process.stdin.write(json.dumps(command).encode() + b"\n")
        self.process.stdin.flush()
        response = self.read()
        assert response["type"] == "response" and response["requestId"] == key
        return response


@contextmanager
def backend(tmp_path: Path, mode: str) -> Iterator[Client]:
    executable = sys.executable
    env = dict(os.environ, RECAP_TEST_MODEL_ROOT=str(tmp_path))
    if mode == "blocked" and sys.platform == "win32":
        # kill/wait должны относиться к владельцу блокировки, а не к
        # перенаправляющему процессу venv. Сохраняем окружение проекта.
        executable = getattr(sys, "_base_executable", sys.executable)
        env["__PYVENV_LAUNCHER__"] = sys.executable
    with subprocess.Popen(
        [
            executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "tests.integration.test_model_ipc",
            mode,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if mode == "blocked" else None,
        env=env,
    ) as child:
        client = Client(child)
        assert client.call("hello", **HELLO)["result"] == HELLO
        try:
            yield client
        finally:
            if mode == "blocked" and child.poll() is None:
                child.kill()
                child.wait(timeout=10)
        if mode == "blocked":
            return
        rest, _ = child.communicate(timeout=10)
        assert not rest and child.returncode == 0


# @verifies REQ-MDL-001
def test_killed_on_eof_recovers_before_space_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(models, "build_opener", Mock(side_effect=AssertionError))
    root = tmp_path / "RecapStudio/models"
    with backend(tmp_path, "blocked") as client:
        client.call("download", **SELECT)
        child = client.process
        assert child.stderr and child.stdin
        assert b"RecapStudio backend" in child.stderr.readline()
        assert child.stderr.readline().strip() == f"blocked {child.pid}".encode()
        child.stdin.close()
        child.stdin = None
        with pytest.raises(subprocess.TimeoutExpired):
            child.wait(timeout=3)
        (work,) = root.iterdir()
        partial = work / "pair" / PAIR.language.filename
        with pytest.raises(models.ModelError, match="другом процессе"):
            models.download(PAIR.model, Event())
        assert partial.read_bytes() == b"abc"
        child.kill()
        # Дождаться и завершения процесса, и EOF обоих каналов.
        child.communicate(timeout=10)
    assert partial.exists()

    def space(path: Path) -> Mock:
        assert path == root and not work.exists()
        return Mock(free=0)

    with (
        patch("shutil.disk_usage", side_effect=space),
        pytest.raises(models.ModelError, match="места"),
    ):
        models.download(CANDIDATES[0].model, Event())
    assert not list(root.iterdir())


# @verifies REQ-MDL-001
# @verifies REQ-MDL-003
def test_install_and_reopen(tmp_path: Path) -> None:
    with backend(tmp_path, "install") as client:
        assert client.call("models")["result"]["models"][0]["state"] == "available"
        run = client.call("download", **SELECT)["result"]
        for stage in ("download", "verify"):
            for file, counts in ((PAIR.language, (0, 3)), (PAIR.mmproj, (3, 5))):
                for current in counts:
                    assert client.read() == dict(
                        type="event",
                        event="progress",
                        stage=stage,
                        **run,
                        filename=file.filename,
                        current=current,
                        total=5,
                    )
        assert client.read() == dict(
            type="event", event="downloaded", stage="verify", **run
        )
        catalog = client.call("models")["result"]
        assert "activeDownload" not in catalog
        assert catalog["models"][0]["state"] == "downloaded"
    with backend(tmp_path, "offline") as client:
        assert client.call("models")["result"] == catalog


# @verifies REQ-RUN-001
def test_no_implicit_download_or_arbitrary_input(tmp_path: Path) -> None:
    with backend(tmp_path, "offline") as client:
        assert (
            client.call("build", inputRevision="v1")["error"]["code"]
            == "notImplemented"
        )
        for extra in (
            {"bundleId": "other"},
            {"revision": "other"},
            {"url": "x"},
            {"path": "x"},
        ):
            assert (
                client.call("download", **(SELECT | extra))["error"]["code"]
                == "invalidModel"
            )
        assert client.call("models")["result"]["models"][0]["state"] == "available"


@pytest.mark.parametrize("eof", [True, False])
def test_controls_during_download(tmp_path: Path, eof: bool) -> None:
    with backend(tmp_path, "wait") as client:
        run = client.call("download", **SELECT)["result"]
        progress = client.read()
        assert progress["current"] == PAIR.language.size_bytes > 2**32
        assert progress["runId"] == run["runId"]
        assert client.call("hello", **HELLO)["result"] == HELLO
        assert client.call("models")["result"]["activeDownload"] == SELECT | run
        assert client.call("download", **SELECT)["error"]["code"] == "busy"
        build = client.call("build", inputRevision="recapstudio:test:t27:v1")
        assert build["error"]["code"] == "busy"
        assert client.call("stop", runId="other")["error"]["code"] == "notRunning"
        if eof:
            assert client.process.stdin
            client.process.stdin.close()
            client.process.stdin = None
        else:
            assert client.call("stop", **run)["result"] == dict(**run, accepted=True)
        assert client.read() == dict(
            type="event", event="stopped", stage="download", **run
        )


# @verifies REQ-MDL-001
@pytest.mark.parametrize(
    ("mode", "stage", "reason"),
    [
        ("short", "download", "не полностью"),
        ("corrupt", "verify", "SHA-256"),
        ("error", "download", "Внутренняя ошибка"),
    ],
)
def test_failed_second_file(tmp_path: Path, mode: str, stage: str, reason: str) -> None:
    with backend(tmp_path, mode) as client:
        run = client.call("download", **SELECT)["result"]
        while (event := client.read())["event"] == "progress":
            assert event["runId"] == run["runId"]
        assert event["event"] == "failed" and event["runId"] == run["runId"]
        assert event["stage"] == event["error"]["stage"] == stage
        assert reason in event["error"]["message"]
        catalog = client.call("models")["result"]
        assert "activeDownload" not in catalog
        assert catalog["models"][0]["state"] == "available"
        assert not list((tmp_path / "RecapStudio/models").iterdir())


if __name__ == "__main__":
    if sys.argv[1] == "large":
        with TemporaryDirectory() as root:
            os.environ.update(LOCALAPPDATA=root, XDG_DATA_HOME=root)
            peer("large")
    else:
        root = os.environ["RECAP_TEST_MODEL_ROOT"]
        os.environ.update(LOCALAPPDATA=root, XDG_DATA_HOME=root)
        peer(sys.argv[1])
