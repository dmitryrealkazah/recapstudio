import json
import secrets
import socket
import subprocess
import time
from contextlib import AbstractContextManager, suppress
from http.client import HTTPConnection, HTTPException
from threading import Event, Lock, Thread
from types import TracebackType
from typing import Any

from backend.contracts import AnalysisSettings

from . import runtime
from .runtime import Cancelled, ContextOverflow, OutOfVRAM, ServerError

__all__ = ["Cancelled", "ContextOverflow", "OutOfVRAM", "Server", "ServerError"]
Json = dict[str, Any]


# @requirement REQ-RUN-001
def _payload(body: Json, settings: AnalysisSettings, alias: str) -> bytes:
    # llama-server умеет сам загружать URL, даже если клиент подключён к loopback.
    for message in body["messages"]:
        content = message["content"]
        if isinstance(content, str):
            continue
        for part in content:
            if part["type"] == "text":
                continue
            if part["type"] == "image_url":
                url = part["image_url"]["url"]
                if (
                    isinstance(url, str)
                    and url.startswith("data:image/")
                    and ";base64," in url
                ):
                    continue
            raise ServerError(
                "Запрос Qwen: нужны текст или локальные изображения data:image."
            )
    request: Json = {
        "model": alias,
        "messages": body["messages"],
        "stream": False,
        "cache_prompt": False,
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "seed": settings.seed,
        "max_tokens": settings.reply_tokens,
    }
    if "response_format" in body:
        request["response_format"] = body["response_format"]
    return json.dumps(request, allow_nan=False).encode()


# @requirement REQ-RUN-003
def _reply(status: int, data: bytes, path: str) -> Json:
    try:
        reply = json.loads(data)
    except ValueError:
        reply = None
    if not isinstance(reply, dict):
        raise ServerError(f"Qwen {path}: HTTP {status}, ожидался объект JSON.")
    if status != 200 or "error" in reply:
        error = reply.get("error")
        if isinstance(error, dict) and error.get("type") == "exceed_context_size_error":
            raise ContextOverflow("Запрос Qwen не помещается в контекст.")
        details = (
            (error.get("type"), error.get("message"))
            if isinstance(error, dict)
            else (error,)
        )
        if any(
            isinstance(field, str) and runtime.allocation_failed(field)
            for field in details
        ):
            raise runtime.memory_error()
        raise ServerError(f"Qwen {path}: ошибка сервера, HTTP {status}.")
    return reply


class Server(AbstractContextManager["Server"]):
    """Одна сборка. chat принимает messages и необязательный response_format."""

    def __init__(self, settings: AnalysisSettings, cancel: Event) -> None:
        self._settings = settings
        self._cancel = cancel
        self._alias = "recap-" + secrets.token_hex(16)
        self._closed = Event()
        self._serial = Lock()
        self._lifecycle = Lock()
        self._log = runtime.Diagnostics()
        self._process: subprocess.Popen[bytes] | None = None
        self._watcher: Thread | None = None
        self._socket: socket.socket | None = None

    def __exit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._closed.set()
        with self._lifecycle:
            watcher = self._watcher
        if watcher:
            watcher.join()

    # @requirement REQ-MDL-007
    def _watch(self, process: subprocess.Popen[bytes], reader: Thread) -> None:
        while not self._closed.wait(0.05):
            if (
                self._cancel.is_set()
                or self._log.oom.is_set()
                or process.poll() is not None
            ):
                break
        # shutdown прерывает и чтение HTTPResponse, которое владеет ссылкой на сокет.
        sock = self._socket
        if sock:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.kill()
        process.wait()
        reader.join()

    def _check(self) -> None:
        if self._cancel.is_set() or self._closed.is_set():
            raise Cancelled("Работа Qwen остановлена.")
        if self._log.oom.is_set():
            raise runtime.memory_error()
        if self._process and self._process.poll() is not None:
            raise ServerError(
                f"Процесс Qwen завершился (код {self._process.returncode}). "
                "Проверьте CUDA и комплект модели."
            )

    def _verify_alias(self, models: Json) -> None:
        data = models.get("data")
        if not (
            isinstance(data, list)
            and len(data) == 1
            and isinstance(data[0], dict)
            and data[0].get("id") == self._alias
        ):
            raise ServerError("Qwen: не подтверждён alias своего сервера.")

    def _request(self, path: str, payload: bytes | None = None) -> Json:
        self._check()
        client = HTTPConnection(runtime.HOST, self._log.port, timeout=5)
        client.auto_open = 0
        try:
            client.connect()
            self._socket = client.sock
            self._check()
            if payload is None:
                client.request("GET", path)
            else:
                # Живой процесс не гарантирует, что порт всё ещё принадлежит ему.
                client.request("GET", "/v1/models")
                with client.getresponse() as models:
                    self._verify_alias(
                        _reply(models.status, models.read(), "/v1/models")
                    )
                if client.sock is None or client.sock is not self._socket:
                    raise ServerError("Qwen: соединение закрыто после проверки alias.")
                self._check()
                client.sock.settimeout(180)
                client.request(
                    "POST", path, payload, {"Content-Type": "application/json"}
                )
            with client.getresponse() as response:
                if path == "/health" and response.status == 503:
                    return {"status": "loading"}
                return _reply(response.status, response.read(), path)
        finally:
            self._socket = None
            client.close()

    def _ready(self) -> None:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            self._check()
            if self._log.port:
                health = self._request("/health")
                if health.get("status") == "ok":
                    break
                if health.get("status") != "loading":
                    raise ServerError("Запуск Qwen: неверный ответ /health.")
            self._closed.wait(0.05)
        else:
            raise ServerError("Запуск Qwen: истекло время ожидания готовности.")

        self._verify_alias(self._request("/v1/models"))
        props = self._request("/props")
        if props.get("build_info") != "b13604-eab7ba7ff":
            raise ServerError("Запуск Qwen: нужна сборка b13604 (eab7ba7ff).")
        if (
            props["default_generation_settings"]["n_ctx"]
            != self._settings.context_tokens
            or props["total_slots"] != 1
            or props["modalities"]["vision"] is not True
        ):
            raise ServerError(
                "Запуск Qwen: неверный контекст, число слотов или mmproj."
            )
        self._log.check_gpu()

    # @requirement REQ-MDL-006
    def _start(self) -> None:
        args = runtime.command(self._settings, self._alias)
        with self._lifecycle:
            self._check()
            self._process = process = runtime.launch(args)
            assert process.stdout
            reader = Thread(target=self._log.read, args=(process.stdout,))
            watcher = Thread(target=self._watch, args=(process, reader))
            try:
                reader.start()
                watcher.start()
            except BaseException:
                process.kill()
                process.wait()
                if reader.ident is not None:
                    reader.join()
                else:
                    process.stdout.close()
                raise
            self._watcher = watcher
        self._ready()

    def chat(self, body: Json) -> Json:
        with self._serial:
            stage = "Запрос Qwen"
            try:
                self._check()
                payload = _payload(body, self._settings, self._alias)
                if self._process is None:
                    stage = "Запуск Qwen"
                    self._start()
                stage = "Запрос Qwen"
                reply = self._request("/v1/chat/completions", payload)
                self._check()
                return reply
            except BaseException as error:
                stopped = self._closed.is_set()
                self.close()
                if not isinstance(error, Exception):
                    raise
                if stopped or self._cancel.is_set():
                    raise Cancelled("Работа Qwen остановлена.") from None
                # После EOF доступны и последние сообщения перед аварийным выходом.
                if self._log.oom.is_set() and not isinstance(error, ContextOverflow):
                    raise runtime.memory_error() from None
                if isinstance(error, ServerError):
                    raise
                if isinstance(error, TimeoutError):
                    raise ServerError(f"{stage}: истекло время ожидания.") from None
                if isinstance(error, (HTTPException, OSError, OverflowError)):
                    raise ServerError(
                        f"{stage}: сбой процесса или соединения с llama-server."
                    ) from None
                if isinstance(error, (TypeError, ValueError, KeyError, RecursionError)):
                    raise ServerError(f"{stage}: неверный формат данных.") from None
                raise
