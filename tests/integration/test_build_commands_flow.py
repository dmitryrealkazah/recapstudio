"""JSONL с настоящей сессией проекта и управляемыми границами экспорта."""

import json
import os
from collections.abc import Callable, Iterator
from io import StringIO
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from typing import Any, TextIO
from unittest.mock import Mock

import pytest

import backend
from backend import history, resolve
from backend.contracts import ipc
from backend.ipc import serve
from backend.project import ProjectFile
from experiments.vertical import accepts, build


class Client(StringIO):
    revision: str

    def __init__(self, source: TextIO) -> None:
        super().__init__()
        self.source = source
        self.messages: Queue[dict[str, Any]] = Queue()

    def flush(self) -> None:
        self.messages.put(json.loads(self.getvalue()))
        self.seek(0)
        self.truncate()

    def read_message(self) -> dict[str, Any]:
        return self.messages.get(timeout=5)

    def send(self, method: str, **params: object) -> None:
        command = ipc.Command(
            type="command", requestId=method, method=method, params=params
        )
        print(json.dumps(command), file=self.source, flush=True)

    def call(self, method: str, *, error: str = "", **params: object) -> dict[str, Any]:
        self.send(method, **params)
        message = self.read_message()
        assert message["requestId"] == method
        result = message["error" if error else "result"]
        assert isinstance(result, dict)
        if error:
            assert result["code"] == error
        return result


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    reader, writer = os.pipe()
    with os.fdopen(reader) as source, os.fdopen(writer, "w") as commands:
        peer = Client(commands)
        thread = Thread(
            target=serve, args=(source, peer, build), kwargs={"accepts_build": accepts}
        )
        thread.start()
        try:
            peer.call("hello", protocolVersion=1)
            peer.revision = peer.call(
                "create", path=str(tmp_path / "Проект"), name="Фильм", radiusSeconds=2
            )["inputRevision"]
            yield peer
        finally:
            commands.close()
            thread.join(timeout=10)
            assert not thread.is_alive()


# @verifies REQ-RUN-005
# @verifies REQ-UI-007
def test_stop_before_and_after_publish(
    client: Client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pending, final = tmp_path / "pending", tmp_path / "final"
    pending.mkdir()
    release = Event()
    published = Event()
    release_after_publish = Event()
    radii = []

    def pipeline(
        project: ProjectFile,
        run_id: str,
        stop: Event,
        progress: Callable[[ipc.Progress], None],
        publish: Callable[[Path, Path], None],
    ) -> ipc.Completed:
        radii.append(project.draft.radius_seconds)
        progress(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage="selection",
                current=1,
                total=3,
                phraseId="001",
            )
        )
        assert release.wait(5)
        publish(pending, final)
        published.set()
        assert release_after_publish.wait(5)
        assert not stop.is_set()
        return ipc.Completed(
            type="event", event="completed", runId=run_id, stage="export", buildId="b"
        )

    monkeypatch.setattr(
        backend, "pipeline", SimpleNamespace(build=pipeline), raising=False
    )
    revision = client.revision
    run = client.call("build", inputRevision=revision)
    # @verifies REQ-RUN-002
    assert client.read_message() == dict(
        **run,
        type="event",
        event="progress",
        stage="selection",
        current=1,
        total=3,
        phraseId="001",
    )
    assert client.call("versions", inputRevision=revision) == {"versions": []}
    for method in ("open", "materials", "clearCache", "build", "download", "transfer"):
        client.call(method, inputRevision=revision, error="busy")
    client.call("build", inputRevision="recapstudio:test:t27:v1", error="busy")
    for _ in range(2):
        assert client.call("stop", **run) == dict(**run, accepted=True)
    client.call("build", inputRevision=revision, error="busy")
    release.set()
    stopped = client.read_message()
    assert stopped["event"] == "stopped" and stopped["runId"] == run["runId"]
    assert pending.exists() and not final.exists()

    # @verifies REQ-RUN-006
    updated = client.call(
        "materials",
        inputRevision=revision,
        film="",
        csv="",
        voiceDir="",
        radiusSeconds=4,
    )
    client.call("build", inputRevision=revision, error="projectError")
    next_run = client.call("build", inputRevision=updated["inputRevision"])
    assert next_run != run and client.read_message()["runId"] == next_run["runId"]
    assert published.wait(5) and final.exists() and not pending.exists()
    client.call("stop", **next_run, error="notRunning")
    release_after_publish.set()
    assert client.read_message() == dict(
        **next_run, type="event", event="completed", stage="export", buildId="b"
    )
    assert radii == [2, 4]


# @verifies REQ-RUN-005
def test_slow_history_does_not_block_stop(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    reading, release = Event(), Event()

    def versions(project: ProjectFile) -> list[dict[str, object]]:
        reading.set()
        assert release.wait(10)
        return [{"name": project.draft.name}]

    def wait_for_stop(
        project: ProjectFile, run_id: str, stop: Event, *_: object
    ) -> ipc.Stopped:
        assert stop.wait(10)
        return ipc.Stopped(type="event", event="stopped", runId=run_id, stage="build")

    monkeypatch.setattr(history, "versions", versions)
    monkeypatch.setattr(
        backend, "pipeline", SimpleNamespace(build=wait_for_stop), raising=False
    )
    run = client.call("build", inputRevision=client.revision)
    try:
        client.send("versions", inputRevision=client.revision)
        assert reading.wait(5)
        assert client.call("stop", **run) == dict(**run, accepted=True)
        assert client.read_message() == dict(
            **run, type="event", event="stopped", stage="build"
        )
    finally:
        release.set()
    assert client.read_message() == {
        "type": "response",
        "requestId": "versions",
        "result": {"versions": [{"name": "Фильм"}]},
    }


# @verifies REQ-RUN-003
def test_pipeline_error(client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    failed = Mock(side_effect=RuntimeError("Не удалось прочитать MKV"))
    monkeypatch.setattr(
        backend, "pipeline", SimpleNamespace(build=failed), raising=False
    )
    run = client.call("build", inputRevision=client.revision)
    event = client.read_message()
    assert event["runId"] == run["runId"] and event["event"] == "failed"
    assert event["error"] == {
        "code": "buildFailed",
        "stage": "build",
        "message": "Не удалось прочитать MKV",
    }
    client.call("stop", **run, error="notRunning")


# @verifies REQ-OUT-011
# @verifies REQ-OUT-012
def test_transfer_only_saved_version(
    client: Client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    build_id = "a" * 32
    folder = tmp_path / "Проект" / "exports" / build_id
    timeline = folder / "версия.drt"
    transfer = Mock(return_value=timeline)
    monkeypatch.setattr(resolve, "transfer", transfer)
    for method in ("build", "versions", "transfer"):
        client.call(method, inputRevision="old", error="projectError")
        client.call(
            method,
            inputRevision=client.revision,
            path=str(folder),
            error="projectError",
        )
    client.call(
        "transfer",
        inputRevision=client.revision,
        buildId=str(folder),
        error="transferFailed",
    )
    transfer.assert_not_called()
    lookup = Mock(return_value=folder)
    monkeypatch.setattr(history, "folder", lookup)
    params = {"inputRevision": client.revision, "buildId": build_id}
    assert client.call("transfer", **params) == {"timelineFile": str(timeline)}
    project, selected = lookup.call_args.args
    assert project.path.parent == tmp_path / "Проект" and selected == build_id
    transfer.assert_called_once_with(folder)
    transfer.side_effect = RuntimeError("Откройте Resolve")
    assert (
        client.call("transfer", **params, error="transferFailed")["message"]
        == "Откройте Resolve"
    )
