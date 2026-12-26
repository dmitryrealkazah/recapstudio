import json
from base64 import b64decode
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from typing import Any, Literal

import cv2
import numpy as np
import pytest

from backend.generation.dialogue import _Budget, _Stages
from backend.inference.local_api import (
    StructuredOutputError,
    Target,
    connect,
    list_models,
    probe,
)
from backend.inference.server import Cancelled, Server, ServerError
from backend.models.profiles import default_settings

MODEL = "локальная/модель:4 #Q8"
BODY = {"messages": [{"role": "user", "content": "секрет"}]}
OK = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]}


class Api:
    def __init__(self) -> None:
        self.target: Target = {
            "baseUrl": "",
            "model": MODEL,
            "context": 32768,
            "reasoning": "off",
        }
        self.models: object = {"data": [{"id": MODEL}, {"id": "other"}]}
        self.chat: object = OK
        self.status = 200
        self.paths: list[str] = []
        self.posts: list[dict[str, Any]] = []
        self.block = ""
        self.prefix = b""
        self.suffix = b""
        self.waiting = Event()
        self.release = Event()


@pytest.fixture
def api() -> Iterator[Api]:
    state = Api()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.respond(200, state.models)

        def do_POST(self) -> None:
            state.posts.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.respond(state.status, state.chat)

        def respond(self, status: int, reply: object) -> None:
            state.paths.append(self.path)
            if self.path == state.block:
                if state.prefix:
                    self.wfile.write(state.prefix)
                state.waiting.set()
                state.release.wait(5)
                if state.suffix:
                    self.wfile.write(state.suffix)
                return
            self.send_response(status)
            if status == 307:
                self.send_header("Location", state.target["baseUrl"] + "/leak")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        state.target["baseUrl"] = f"http://localhost:{http.server_port}/v1"
        thread = Thread(target=http.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield state
        finally:
            state.release.set()
            http.shutdown()
            thread.join()


# @verifies REQ-LLM-001
# @verifies REQ-GEN-002
def test_discovery_and_probe_without_proxy(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("http_proxy", "HTTP_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(key, "http://127.0.0.1:1")
    for key in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(key, raising=False)
    assert list_models(api.target["baseUrl"]) == [MODEL, "other"]
    probe(api.target, False)
    api.chat = {
        "choices": [
            {"finish_reason": "stop", "message": {"content": '{"color":"red"}'}}
        ]
    }
    probe(api.target, True)
    assert api.paths == ["/v1/models"] + ["/v1/models", "/v1/chat/completions"] * 2
    text, vision = api.posts
    assert isinstance(text["messages"][0]["content"], str)
    assert vision["response_format"]["type"] == "json_schema"
    assert vision["response_format"]["json_schema"]["schema"]["required"] == ["color"]
    url = vision["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    image = cv2.imdecode(np.frombuffer(b64decode(url.split(",")[1]), dtype=np.uint8), 1)
    assert image is not None and image.shape == (160, 160, 3)
    assert np.all(image == [0, 0, 255])


# @verifies REQ-LLM-001
@pytest.mark.parametrize("content", ['{"ok":true}', '{"color":"blue"}'])
def test_vision_rejects_substituted_result(api: Api, content: str) -> None:
    api.chat = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
    with pytest.raises(ServerError, match="цвет"):
        probe(api.target, True)


# @verifies REQ-LLM-002
def test_stage_context_switch_changes_reply_limit(api: Api) -> None:
    with _Stages(Event(), Server) as stages:
        for context in (65536, 131072):
            budget = _Budget({**api.target, "context": context})
            assert stages.use(budget).chat(BODY) == OK
    assert [post["max_tokens"] for post in api.posts] == [8192, 16384]


# @verifies REQ-LLM-002
@pytest.mark.parametrize("mode", ["default", "off", "low", "high"])
def test_chat_settings(
    api: Api, mode: Literal["default", "off", "low", "high"]
) -> None:
    target: Target = {**api.target, "reasoning": mode}
    with connect(
        target, default_settings(), Event(), Server, reply_tokens=4096
    ) as server:
        assert server.chat(BODY) == OK
    (request,) = api.posts
    assert request["model"] == MODEL and request["max_tokens"] == 4096
    assert request["messages"] == BODY["messages"] and request["stream"] is False
    if mode == "default":
        assert "reasoning_effort" not in request
    else:
        assert request["reasoning_effort"] == mode


# @verifies REQ-GEN-002
# @verifies REQ-LLM-001
@pytest.mark.parametrize(
    "models", [{"data": [{"id": "other"}]}, {"data": []}, {"data": [{"id": None}]}]
)
def test_no_fallback(api: Api, models: object) -> None:
    api.models = models
    with pytest.raises(ServerError):
        probe(api.target, True)
    assert api.paths == ["/v1/models"]


# @verifies REQ-LLM-001
@pytest.mark.parametrize("model", ["other", None])
def test_chat_and_probe_reject_model_mismatch(api: Api, model: object) -> None:
    api.chat = {**OK, "model": model}
    with (
        connect(api.target, default_settings(), Event(), Server) as server,
        pytest.raises(ServerError, match="не совпадает"),
    ):
        server.chat(BODY)
    with pytest.raises(ServerError, match="не совпадает"):
        probe(api.target, False)
    api.chat = {**OK, "model": MODEL}
    probe(api.target, False)


# @verifies REQ-GEN-002
def test_no_remote_images_or_redirects(api: Api) -> None:
    api.status = 307
    with connect(api.target, default_settings(), Event(), Server) as server:
        part = {"type": "image_url", "image_url": {"url": "https://example.org/image"}}
        with pytest.raises(ServerError, match="data:image"):
            server.chat({"messages": [{"role": "user", "content": [part]}]})
        with pytest.raises(ServerError, match="Перенаправление"):
            server.chat(BODY)
    assert api.paths == ["/v1/models", "/v1/chat/completions"]


# @verifies REQ-LLM-001
@pytest.mark.parametrize("status", [400, 502])
def test_caller_can_retry_structured_failure(api: Api, status: int) -> None:
    api.status = status
    api.chat = {"error": {"code": "structured_output_failed", "message": "секрет"}}
    with connect(api.target, default_settings(), Event(), Server) as server:
        with pytest.raises(StructuredOutputError) as error:
            server.chat(BODY)
        assert "секрет" not in str(error.value)
        api.status, api.chat = 200, OK
        assert server.chat(BODY) == OK
    assert len(api.posts) == 2


# @verifies REQ-LLM-001
@pytest.mark.parametrize(
    ("status", "reply"),
    [
        (502, {"error": {"message": "секрет structured_output_failed"}}),
        (
            200,
            {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"ok":1}'}}
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {"finish_reason": "length", "message": {"content": '{"ok":true}'}}
                ]
            },
        ),
        (200, "секрет"),
    ],
)
def test_invalid_probe(api: Api, status: int, reply: object) -> None:
    api.status, api.chat = status, reply
    with pytest.raises(ServerError) as error:
        probe(api.target, False)
    assert type(error.value) is ServerError and "секрет" not in str(error.value)


# @verifies REQ-LLM-001
@pytest.mark.parametrize("path", ["/v1/models", "/v1/chat/completions"])
@pytest.mark.parametrize(
    "prefix",
    [
        b"",
        b"HTTP/1.1 200 OK\r\nContent-Len",
        b'HTTP/1.1 200 OK\r\nContent-Length: 128\r\nConnection: close\r\n\r\n{"ch',
    ],
    ids=["waiting", "headers", "body"],
)
def test_cancel_pending_response(api: Api, path: str, prefix: bytes) -> None:
    api.block = path
    api.prefix = prefix
    stop = Event()

    def run() -> None:
        with connect(api.target, default_settings(), stop, Server) as server:
            server.chat(BODY)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(run)
        assert api.waiting.wait(2)
        if prefix:
            assert not api.release.wait(0.15)
        stop.set()
        with pytest.raises(Cancelled):
            future.result(timeout=2)


# @verifies REQ-LLM-001
def test_partial_response_survives_poll_timeouts(api: Api) -> None:
    api.block = "/v1/models"
    api.prefix = b'HTTP/1.0 200 OK\r\n\r\n{"data":'
    api.suffix = json.dumps([{"id": MODEL}]).encode() + b"}"
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(list_models, api.target["baseUrl"])
        assert api.waiting.wait(2)
        assert not api.release.wait(0.2)
        api.release.set()
        assert future.result(timeout=2) == [MODEL]
