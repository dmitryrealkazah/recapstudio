"""Настоящее соединение T09 и проекты в изолированном профиле."""

import json
import os
import sys
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory
from typing import Any

import pytest

from backend import recent
from backend.cache.files import Files
from backend.ipc import serve
from backend.project import Draft, create_project, open_project
from tests.integration.test_ipc_peer import wait_for_stop


class Client:
    def __init__(self, process: Popen[str]):
        self.process = process

    def call(self, method: str, *, error: str = "", **params: object) -> Any:
        command = {
            "type": "command",
            "requestId": method,
            "method": method,
            "params": params,
        }
        assert self.process.stdin and self.process.stdout
        print(json.dumps(command), file=self.process.stdin, flush=True)
        reply = json.loads(self.process.stdout.readline())
        assert reply["requestId"] == method
        if error:
            assert reply["error"]["code"] == error
            return reply["error"]
        return reply["result"]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    env = dict(os.environ, XDG_DATA_HOME=str(tmp_path), LOCALAPPDATA=str(tmp_path))
    with Popen(
        [sys.executable, "-X", "utf8", "-u", "-m", "backend"],
        stdin=PIPE,
        stdout=PIPE,
        encoding="utf-8",
        env=env,
    ) as process:
        ipc = Client(process)
        ipc.call("hello", protocolVersion=1)
        try:
            yield ipc
        finally:
            assert process.stdin
            process.stdin.close()
            assert process.wait(timeout=10) == 0


# @verifies REQ-UI-001
def test_recent(client: Client, tmp_path: Path) -> None:
    assert client.call("recent") == {"projects": []}
    one, two = tmp_path / "А", tmp_path / "Б"
    for path in (one, two):
        client.call("create", path=str(path), name="Серия", radiusSeconds=2)
    client.call("open", path=str(one))
    two.rename(tmp_path / "В")
    client.call("open", path=str(two), error="projectError")
    first, second = client.call("recent")["projects"]
    assert first["name"] == second["name"] == "Серия"
    assert first["path"] == str(one.resolve()) and first["available"]
    assert second["path"] == str(two.resolve()) and not second["available"]
    assert first["openedAt"] >= second["openedAt"]


# @verifies REQ-SEL-004
# @verifies REQ-PRJ-002
def test_restore(client: Client, tmp_path: Path) -> None:
    path = str(tmp_path / "Проект")
    for radius in (None, True, 0, -1):
        client.call(
            "create", path=path, name="Ф", radiusSeconds=radius, error="projectError"
        )
    created = client.call("create", path=path, name="Ф", radiusSeconds=2.5)
    assert created["radiusSeconds"] == 2.5
    film = tmp_path / "фильм.mkv"
    film.write_bytes(b"not video")
    revision = created["inputRevision"]
    fields: dict[str, Any] = {
        "film": str(film),
        "csv": "",
        "voiceDir": "",
        "radiusSeconds": 4.5,
    }
    partial = client.call("materials", inputRevision=revision, **fields)
    assert not partial["unavailable"]
    client.call("materials", inputRevision=revision, error="projectError", **fields)
    film.unlink()
    refreshed = client.call("refresh", inputRevision=partial["inputRevision"])
    assert refreshed["unavailable"] == [str(film)]
    restored = client.call("open", path=path)
    assert fields.items() <= restored.items()
    assert restored["unavailable"] == [str(film)]
    assert not (Path(path) / "cache").exists()


# @verifies REQ-CACHE-008
# @verifies REQ-CACHE-009
def test_owned_cache(client: Client, tmp_path: Path) -> None:
    one, two = tmp_path / "А", tmp_path / "Б"
    projects = []
    for directory in (one, two):
        projects.append(
            client.call("create", path=str(directory), name="Ф", radiusSeconds=2)
        )
        Files(open_project(directory)).put("cuts-" + "0" * 64, b"data")
    foreign = two / "cache" / "keep"
    foreign.write_bytes(b"keep")
    client.call(
        "clearCache", inputRevision=projects[0]["inputRevision"], error="projectError"
    )
    revision = projects[1]["inputRevision"]
    size = client.call("cache", inputRevision=revision)["bytes"]
    assert size == next((two / "cache").glob("*.bin")).stat().st_size
    client.call(
        "clearCache", inputRevision=revision, path=str(one), error="projectError"
    )
    assert client.call("clearCache", inputRevision=revision) == {
        "bytes": 0,
        "errors": [],
    }
    assert foreign.read_bytes() == b"keep"
    assert client.call("open", path=str(one))["cache"]["bytes"] == size
    assert client.call("open", path=str(two))["cache"]["bytes"] == 0


def test_reconnect_during_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    recent.remember(create_project(tmp_path / "Проект", Draft("Фильм", 2)))
    monkeypatch.setattr(sys, "argv", ["peer", "stop"])
    commands = [
        ("hello", {"protocolVersion": 1}),
        ("build", {}),
        ("hello", {"protocolVersion": 1}),
        ("recent", {}),
        ("create", {}),
        ("open", {}),
        ("materials", {}),
        ("refresh", {}),
        ("clearCache", {}),
    ]
    source = StringIO()
    for method, params in commands:
        message = {
            "type": "command",
            "requestId": method,
            "method": method,
            "params": params,
        }
        print(json.dumps(message), file=source)
    source.seek(0)
    output = StringIO()
    serve(source, output, build=wait_for_stop)
    replies = [json.loads(line) for line in output.getvalue().splitlines()]
    errors = {r["requestId"]: r["error"]["code"] for r in replies if "error" in r}
    history = next(r["result"] for r in replies if r.get("requestId") == "recent")
    assert history == {"projects": recent.listing()}
    assert history["projects"][0]["name"] == "Фильм"
    assert errors == {method: "busy" for method, _ in commands[4:]}
    assert replies[-1]["event"] == "stopped"


if __name__ == "__main__":
    # Angular получает пути текущей ОС через recent, не затрагивая профиль автора.
    with TemporaryDirectory() as directory:
        os.environ.update(XDG_DATA_HOME=directory, LOCALAPPDATA=directory)
        project = create_project(Path(directory) / "Мой фильм", Draft("Фильм", 2))
        recent.remember(project)
        (project.path.parent / "фильм.mkv").touch()
        (project.path.parent / "Диктор").mkdir()
        serve(sys.stdin, sys.stdout)
