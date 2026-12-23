"""Дочерний backend с локальными мини-весами и исполнителем без GPU."""

import json
import os
import runpy
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

import pytest

from backend import models
from backend.cache.files import Files
from backend.contracts import ModelVersion
from backend.contracts.generation import AudioSource, RawSegment, SpeechProgress
from backend.generation import recognizer
from backend.project import Draft, create_project, video
from tests.integration.test_model_ipc import HELLO, SELECT, Client
from tests.integration.test_speech_model_ipc import BUNDLES

EXAMPLE = [
    json.loads(line)
    for line in (Path(__file__).parents[1] / "fixtures/generation/dialogue.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
]


def recognize(
    model: ModelVersion,
    audio: AudioSource,
    paths: tuple[Path, ...],
    stop: Event,
    progress: SpeechProgress,
) -> tuple[RawSegment, ...]:
    assert model == BUNDLES[0].model and paths and audio.path.is_file()
    progress(4000, audio.duration_ms)
    if sys.argv[1] == "wait":
        assert stop.wait(10)
        raise InterruptedError
    return RawSegment(400, 1800, "Я нашла ключ!"), RawSegment(
        9000, 10000, "Я открыла дверь."
    )


def wait_for(path: Path) -> None:
    deadline = time.monotonic() + 10
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(0.01)


def barriers(stack: ExitStack, mode: str, root: Path) -> None:
    """Синхронизация с клиентом, без задержек наугад в окне гонки."""
    ready = root / "ready"

    def pause() -> None:
        ready.touch()
        wait_for(root / "resume")

    if mode in ("probe", "read"):
        run = video._run

        def probe(
            command: list[str], stop: Event | None
        ) -> subprocess.CompletedProcess[bytes]:
            if mode == "read":
                pause()
                return run(command, stop)
            # Настоящий _run должен прервать зависший дочерний процесс.
            return run(
                [
                    getattr(sys, "_base_executable", sys.executable),
                    "-c",
                    "import sys,time,pathlib; pathlib.Path(sys.argv[1]).touch(); time.sleep(10)",
                    str(ready),
                ],
                stop,
            )

        stack.enter_context(patch.object(video, "_run", probe))
    elif mode in ("before", "after"):
        put = Files.put

        def gated_put(files: Files, key: str, data: bytes, **kwargs: Any) -> None:
            publish = kwargs.pop("publish")

            def gated_publish(pending: Path, final: Path) -> None:
                if mode == "before":
                    pause()
                publish(pending, final)
                if mode == "after":
                    pause()

            put(files, key, data, publish=gated_publish, **kwargs)

        stack.enter_context(patch.object(Files, "put", gated_put))


def peer() -> None:
    bundle = BUNDLES[0]
    directory = models._directory(bundle)
    directory.mkdir(parents=True)
    for file in bundle.files:
        (directory / file.filename).write_bytes(file.filename.encode())
    with (
        ExitStack() as stack,
        patch.object(models, "SPEECH_BUNDLES", BUNDLES),
        patch.object(recognizer, "recognize", recognize),
    ):
        barriers(stack, sys.argv[1], Path(os.environ["XDG_DATA_HOME"]))
        runpy.run_module("backend", run_name="__main__")


@pytest.fixture
def client(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[Client]:
    film = tmp_path / "Серия.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=32x32:d=10",
            "-f",
            "lavfi",
            "-i",
            "sine=d=10:r=16000",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "1:a",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            str(film),
        ],
        check=True,
    )
    create_project(tmp_path / "Проект", Draft("Серия", 5, film))
    with subprocess.Popen(
        [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "tests.integration.test_transcription_ipc",
            getattr(request, "param", "success"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=dict(os.environ, XDG_DATA_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path)),
    ) as child:
        ipc = Client(child)
        try:
            assert ipc.call("hello", **HELLO)["result"] == HELLO
            yield ipc
        finally:
            if child.stdin and not child.stdin.closed:
                child.stdin.close()
            assert child.wait(timeout=15) == 0
            assert child.stdout and not child.stdout.read()


@pytest.fixture
def params(client: Client, tmp_path: Path) -> dict[str, Any]:
    opened = client.call("open", path=str(tmp_path / "Проект"))["result"]
    assert opened["csv"] == opened["voiceDir"] == ""
    return {**EXAMPLE[0]["params"], "inputRevision": opened["inputRevision"]}


def progress(client: Client, run: dict[str, str]) -> None:
    stages = set()
    while True:
        event = client.read()
        assert event["event"] == "progress" and event["runId"] == run["runId"]
        assert 0 <= event["current"] <= event["total"]
        stages.add(event["stage"])
        if event["stage"] == "transcribe" and event["current"] == 4000:
            assert stages == {"verify", "audio", "transcribe"}
            assert event == EXAMPLE[2] | run
            return


# @verifies REQ-GEN-001
# @verifies REQ-GEN-007
def test_transcribe(client: Client, params: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "Проект/project.json"
    saved = path.read_bytes()
    assert client.call("transcript", **params)["result"] == {"transcript": None}
    run = client.call("transcribe", **params)["result"]
    progress(client, run)
    result = client.read()
    key = {"transcriptId": result["transcriptId"]}
    assert key["transcriptId"] and result == EXAMPLE[3] | run | key
    # @verifies REQ-GEN-003
    # @verifies REQ-ASR-009
    expected = EXAMPLE[5]["result"]["transcript"] | key
    for query in (params, params | key):
        assert client.call("transcript", **query)["result"] == {"transcript": expected}
    for change in (
        {"transcriptId": "unknown"},
        {"streamIndex": 1},
        EXAMPLE[6]["params"],
    ):
        query = params | key | change | {"inputRevision": params["inputRevision"]}
        assert client.call("transcript", **query)["result"] == {"transcript": None}
    # @verifies REQ-GEN-015
    assert path.read_bytes() == saved
    assert client.call("versions", inputRevision=params["inputRevision"])["result"] == {
        "versions": []
    }


# @verifies REQ-ASR-006
def test_invalid_selection(client: Client, params: dict[str, Any]) -> None:
    for method in ("transcribe", "transcript"):
        for field in params:
            invalid = params.copy()
            del invalid[field]
            assert "error" in client.call(method, **invalid)
        for change in (
            SELECT,
            {"bundleId": "unknown"},
            {"revision": BUNDLES[1].model.revision},
            {"streamIndex": True},
            {"streamIndex": 2.0},
            {"streamIndex": -1},
            {"transcriptId": None},
            {"transcriptId": ""},
            {"film": "другой.mkv"},
        ):
            assert "error" in client.call(method, **(params | change))
    run = client.call("transcribe", **(params | {"streamIndex": 0}))["result"]
    event = client.read()
    assert event["event"] == "failed" and event["runId"] == run["runId"]
    client.call("refresh", inputRevision=params["inputRevision"])
    for method in ("transcribe", "transcript"):
        assert client.call(method, **params)["error"]["code"] == "projectError"


# @verifies REQ-ASR-008
# @verifies REQ-GEN-002
def test_uninstalled(client: Client, params: dict[str, Any]) -> None:
    model = BUNDLES[1].model
    query = params | {"bundleId": model.bundle_id, "revision": model.revision}
    run = client.call("transcribe", **query)["result"]
    while (event := client.read())["event"] == "progress":
        assert event["stage"] == "verify"
    assert event["event"] == "failed" and event["runId"] == run["runId"]
    assert model.bundle_id in event["error"]["message"]
    assert client.call("models")["result"]["speechModels"][1]["state"] == "available"


# @verifies REQ-GEN-015
@pytest.mark.parametrize("client", ["wait"], indirect=True)
@pytest.mark.parametrize("close", [False, True])
def test_stop(
    client: Client, params: dict[str, Any], close: bool, tmp_path: Path
) -> None:
    path = tmp_path / "Проект/project.json"
    saved = path.read_bytes()
    run = client.call("transcribe", **params)["result"]
    progress(client, run)
    assert "activeDownload" not in client.call("models")["result"]
    for method in ("transcribe", "download", "build", "clearCache"):
        assert client.call(method, **params)["error"]["code"] == "busy"
    if close:
        assert client.process.stdin
        client.process.stdin.close()
    else:
        assert client.call("stop", runId="old")["error"]["code"] == "notRunning"
        assert client.call("stop", **run)["result"] == run | {"accepted": True}
    assert client.read() == dict(
        type="event", event="stopped", stage="transcribe", **run
    )
    assert path.read_bytes() == saved
    if not close:
        assert client.call("stop", **run)["error"]["code"] == "notRunning"
        assert client.call("transcript", **params)["result"] == {"transcript": None}


@pytest.mark.parametrize("client", ["probe"], indirect=True)
@pytest.mark.parametrize("close", [False, True])
def test_stop_during_probe(
    client: Client, params: dict[str, Any], tmp_path: Path, close: bool
) -> None:
    run = client.call("transcribe", **params)["result"]
    wait_for(tmp_path / "ready")
    start = time.monotonic()
    if close:
        assert client.process.stdin
        client.process.stdin.close()
    else:
        assert client.call("stop", **run)["result"]["accepted"]
    assert client.read() == dict(type="event", event="stopped", stage="verify", **run)
    assert time.monotonic() - start < 5


@pytest.mark.parametrize(
    ("client", "close"), [("probe", True), ("read", False)], indirect=["client"]
)
def test_pending_read(
    client: Client, params: dict[str, Any], tmp_path: Path, close: bool
) -> None:
    command = {
        "type": "command",
        "method": "transcript",
        "params": params,
        "requestId": "late",
    }
    stream = client.process.stdin
    assert stream
    stream.write(json.dumps(command).encode() + b"\n")
    stream.flush()
    wait_for(tmp_path / "ready")
    if close:
        stream.close()
        assert client.process.wait(timeout=5) == 0
        code = "transcriptFailed"
    else:
        assert "result" in client.call(
            "clearCache", inputRevision=params["inputRevision"]
        )
        (tmp_path / "resume").touch()
        code = "projectError"
    response = client.read()
    assert response["requestId"] == "late" and response["error"]["code"] == code


# @verifies REQ-GEN-015
@pytest.mark.parametrize(
    ("client", "published"), [("before", False), ("after", True)], indirect=["client"]
)
def test_stop_at_publication(
    client: Client, params: dict[str, Any], tmp_path: Path, published: bool
) -> None:
    run = client.call("transcribe", **params)["result"]
    progress(client, run)
    wait_for(tmp_path / "ready")
    response = client.call("stop", **run)
    (tmp_path / "resume").touch()
    event = client.read()
    assert event["runId"] == run["runId"]
    cached = client.call("transcript", **params)["result"]["transcript"]
    if published:
        assert response["error"]["code"] == "notRunning"
        assert event["event"] == "transcribed"
        assert cached["transcriptId"] == event["transcriptId"]
    else:
        assert response["result"]["accepted"]
        assert event["event"] == "stopped" and cached is None
    assert not list((tmp_path / "Проект/cache").glob("*.tmp"))


if __name__ == "__main__":
    peer()
