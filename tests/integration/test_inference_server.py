import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest

from backend import models
from backend.contracts import AnalysisSettings
from backend.inference.server import (
    Cancelled,
    ContextOverflow,
    OutOfVRAM,
    Server,
    ServerError,
    runtime,
)
from backend.models.catalog import CANDIDATES

PAIR = CANDIDATES[0]
SETTINGS = AnalysisSettings(PAIR.model, 512, "uniform", 3, 12, 4096, 123, 0.1, 0.9, 42)
FAKE = Path(__file__).parents[1] / "fixtures/llama_server/server.py"
Processes = list[subprocess.Popen[bytes]]


def body(text: str = "private") -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": text}]}


@pytest.fixture
def processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Processes]:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    # В Windows venv-редиректор создаёт ещё один процесс вместо самого сервера.
    python = (
        Path(sys.base_prefix) / "python.exe"
        if sys.platform == "win32"
        else Path(sys.executable)
    )
    monkeypatch.setenv("RECAP_LLAMA_SERVER", str(python))
    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    monkeypatch.setenv("FAKE_DIR", str(tmp_path))
    monkeypatch.setenv("FAKE_MODE", "ok")
    root = tmp_path / "RecapStudio/models" / SETTINGS.model.revision
    root.mkdir(parents=True)
    for weight in (PAIR.language, PAIR.mmproj):
        (root / weight.filename).write_bytes(b"x")
    digest = hashlib.sha256(b"x").hexdigest()
    small = replace(
        PAIR,
        language=replace(PAIR.language, sha256=digest, size_bytes=1),
        mmproj=replace(PAIR.mmproj, sha256=digest, size_bytes=1),
    )
    monkeypatch.setattr(models, "CANDIDATES", (small,))
    launch = runtime.launch
    children: Processes = []

    def spawn(args: list[str]) -> subprocess.Popen[bytes]:
        child = launch([args[0], str(FAKE), *args[1:]])
        children.append(child)
        return child

    monkeypatch.setattr(runtime, "launch", spawn)
    yield children
    for process in children:
        if process.poll() is None:
            process.kill()
            process.wait()
            pytest.fail("Остался процесс модели")


# @verifies REQ-MDL-006
# @verifies REQ-RUN-001
def test_lazy_local_session(
    processes: Processes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    with Server(SETTINGS, Event()):
        pass
    assert not processes
    with Server(SETTINGS, Event()) as server:
        assert not processes
        assert (
            server.chat(body())
            == server.chat(body("next"))
            == {"pid": processes[0].pid}
        )
        assert len(processes) == 1 and processes[0].poll() is None
    assert processes[0].returncode is not None
    args = processes[0].args
    assert isinstance(args, list)
    for flag, value in {
        "--host": "127.0.0.1",
        "--port": "0",
        "--device": "CUDA0",
        "--fit": "off",
        "--ctx-size": "4096",
        "--parallel": "1",
        "--n-gpu-layers": "all",
    }.items():
        assert args[args.index(flag) + 1] == value
    assert {"--offline", "--no-ui", "--no-context-shift", "--mmproj-offload"} <= set(
        args
    )
    assert Path(args[args.index("-m") + 1]).name == PAIR.language.filename
    assert Path(args[args.index("--mmproj") + 1]).name == PAIR.mmproj.filename
    posts = (tmp_path / "posts").read_text().splitlines()
    assert len(posts) == 2
    for line, text in zip(posts, ["private", "next"], strict=True):
        assert json.loads(line) == {
            **body(text),
            "model": args[args.index("--alias") + 1],
            "stream": False,
            "cache_prompt": False,
            "temperature": 0.1,
            "seed": 42,
            "top_p": 0.9,
            "max_tokens": 123,
        }
    assert capfd.readouterr() == ("", "")


# @verifies REQ-MDL-007
def test_cancel_between_requests(processes: Processes, tmp_path: Path) -> None:
    cancel = Event()
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    request = {
        "messages": [{"role": "user", "content": [image]}],
        "response_format": {"type": "json_object"},
    }
    with Server(SETTINGS, cancel) as server:
        server.chat(request)
        post = json.loads((tmp_path / "posts").read_text())
        assert all(post[key] == value for key, value in request.items())
        cancel.set()
        processes[0].wait(timeout=3)
        with pytest.raises(Cancelled):
            server.chat(body())
    assert len(processes) == 1


# @verifies REQ-RUN-001
def test_before_spawn(processes: Processes, tmp_path: Path) -> None:
    remote = {"type": "image_url", "image_url": {"url": "https://example.invalid"}}
    with (
        Server(SETTINGS, Event()) as server,
        pytest.raises(ServerError, match="data:image"),
    ):
        server.chat({"messages": [{"role": "user", "content": [remote]}]})
    next(tmp_path.rglob(PAIR.language.filename)).write_bytes(b"y")
    with (
        Server(SETTINGS, Event()) as server,
        pytest.raises(ServerError, match="SHA-256"),
    ):
        server.chat(body())
    assert not processes


# @verifies REQ-MDL-008
# @verifies REQ-RUN-003
@pytest.mark.parametrize(
    ("mode", "error", "reason"),
    [
        ("partial", ServerError, "CUDA0"),
        ("cpu", ServerError, "CUDA0"),
        ("no_kv", ServerError, "CUDA0"),
        ("no_cuda", ServerError, "CUDA"),
        ("version", ServerError, "b13604"),
        ("ctx", ServerError, "контекст"),
        ("startup_oom", OutOfVRAM, "VRAM.*Уменьшите"),
        ("crash", OutOfVRAM, "VRAM.*Уменьшите"),
        ("oom", OutOfVRAM, "VRAM.*Уменьшите"),
        ("overflow", ContextOverflow, "контекст"),
        ("bad", ServerError, "HTTP 500"),
        ("invalid", ServerError, "HTTP 200"),
        ("redirect", ServerError, "HTTP 307"),
    ],
)
def test_fatal(
    mode: str,
    error: type[ServerError],
    reason: str,
    processes: Processes,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("FAKE_MODE", mode)
    with Server(SETTINGS, Event()) as server:
        with pytest.raises(error, match=reason) as caught:
            server.chat(body())
        assert "private" not in str(caught.value)
        assert len(processes) == 1 and processes[0].returncode is not None
        with pytest.raises(Cancelled):
            server.chat(body())
    posts = tmp_path / "posts"
    if mode in {"crash", "oom", "overflow", "bad", "invalid", "redirect"}:
        assert len(posts.read_text().splitlines()) == 1
    else:
        assert not posts.exists()


# @verifies REQ-MDL-007
@pytest.mark.parametrize("mode", ["loading", "blocked"])
@pytest.mark.parametrize("close", [True, False])
def test_stop(
    mode: str,
    close: bool,
    processes: Processes,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("FAKE_MODE", mode)
    cancel = Event()
    with ThreadPoolExecutor(1) as pool, Server(SETTINGS, cancel) as server:
        result = pool.submit(server.chat, body())
        deadline = time.monotonic() + 10
        while not (tmp_path / "waiting").exists():
            assert time.monotonic() < deadline and not result.done()
            time.sleep(0.01)
        start = time.monotonic()
        if close:
            server.close()
            assert processes[0].returncode is not None
        else:
            cancel.set()
        with pytest.raises(Cancelled):
            result.result(timeout=3)
        assert time.monotonic() - start < 3
        assert len(processes) == 1 and processes[0].returncode is not None


# @verifies REQ-MDL-007
# @verifies REQ-RUN-001
@pytest.mark.parametrize("release", [False, True])
def test_occupied_port(
    processes: Processes, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, release: bool
) -> None:
    paths: list[str] = []

    class Foreign(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            paths.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok","data":[{"id":"other"}]}')

        def do_POST(self) -> None:
            paths.append(self.path)
            self.send_error(400)

    with Server(SETTINGS, Event()) as server:
        port = 0
        if release:
            monkeypatch.setenv("FAKE_MODE", "release")
            server.chat(body("first"))
            deadline = time.monotonic() + 10
            while not (tmp_path / "released").exists():
                assert time.monotonic() < deadline and processes[0].poll() is None
                time.sleep(0.01)
            port = server._log.port
        monkeypatch.setenv("FAKE_MODE", "foreign")
        with HTTPServer(("127.0.0.1", port), Foreign) as foreign:
            monkeypatch.setenv("FOREIGN_PORT", str(foreign.server_port))
            thread = Thread(target=foreign.serve_forever, args=(0.01,))
            thread.start()
            try:
                with pytest.raises(ServerError, match="alias"):
                    server.chat(body())
                assert paths == (
                    ["/v1/models"] if release else ["/health", "/v1/models"]
                )
                assert thread.is_alive() and processes[0].returncode is not None
            finally:
                foreign.shutdown()
                thread.join()


# @verifies REQ-RUN-001
def test_no_reconnect_after_alias(
    processes: Processes, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FAKE_MODE", "close_alias")
    with (
        Server(SETTINGS, Event()) as server,
        pytest.raises(ServerError, match="закрыто"),
    ):
        server.chat(body())
    assert not (tmp_path / "posts").exists()
    assert processes[0].returncode is not None


# @verifies REQ-RUN-003
def test_prompt_is_not_diagnostics(
    processes: Processes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "echo")
    with Server(SETTINGS, Event()) as server:
        server.chat(body("CUDA out of memory"))
        with pytest.raises(ServerError, match="HTTP 500"):
            server.chat(body("unrelated"))
    assert processes[0].returncode is not None


# @verifies REQ-MDL-008
def test_cuda_error_without_http_failure(
    processes: Processes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MODE", "log_oom")
    with ThreadPoolExecutor(1) as pool, Server(SETTINGS, Event()) as server:
        result = pool.submit(server.chat, body())
        with pytest.raises(OutOfVRAM):
            result.result(timeout=10)
        assert processes[0].returncode is not None
