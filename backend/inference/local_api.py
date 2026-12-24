import json
import re
import socket
from contextlib import AbstractContextManager, suppress
from http.client import HTTPConnection, HTTPException
from threading import Event, Thread
from typing import Any, Literal, TypedDict

from backend.contracts import AnalysisSettings
from backend.inference.server import Cancelled, ContextOverflow, Server, ServerError
from backend.models.profiles import default_settings

Json = dict[str, Any]


class Target(TypedDict):
    baseUrl: str
    model: str
    context: int
    reasoning: Literal["default", "off", "low", "high"]


class StructuredOutputError(ServerError):
    """Сервер отклонил структурированный ответ; этап может повторить запрос."""


# @requirement REQ-GEN-002
def _port(url: object) -> int:
    if isinstance(url, str):
        match = re.fullmatch(r"http://(?:localhost|127\.0\.0\.1):([0-9]{1,5})/v1", url)
        if match and 1 <= int(match[1]) <= 65535:
            return int(match[1])
    raise ValueError(
        "Нужен адрес http://127.0.0.1:порт/v1 или http://localhost:порт/v1."
    )


def _model(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def _target(value: object) -> Target:
    if not isinstance(value, dict) or value.keys() != Target.__required_keys__:
        raise ValueError("Неверные поля назначения модели.")
    _port(value["baseUrl"])
    if not _model(value["model"]):
        raise ValueError("Нужен идентификатор модели.")
    context = value["context"]
    if type(context) is not int or context not in (12288, 32768, 65536):
        raise ValueError("Неверный размер контекста.")
    if value["reasoning"] not in ("default", "off", "low", "high"):
        raise ValueError("Неверный режим рассуждения.")
    return Target(
        baseUrl=value["baseUrl"],
        model=value["model"],
        context=context,
        reasoning=value["reasoning"],
    )


# @requirement REQ-LLM-002
def targets(value: object, allowed: set[str]) -> dict[str, Target]:
    if not isinstance(value, dict) or not value.keys() <= allowed:
        raise ValueError("Неверные этапы назначения моделей.")
    return {stage: _target(target) for stage, target in value.items()}


def list_models(base_url: str) -> list[str]:
    return _models(_port(base_url), Event())


# @requirement REQ-LLM-002
def connect(
    target: Target | None,
    profile: AnalysisSettings,
    stop: Event,
    factory: type[Server],
    *,
    reply_tokens: int = 2048,
) -> AbstractContextManager[Server]:
    if target is None:
        return factory(profile, stop)
    return _External(_target(target), profile, stop, reply_tokens)


# @requirement REQ-LLM-001
def probe(target: Target, vision: bool) -> None:
    content: str | list[Json] = 'Верни только JSON {"ok":true}.'
    properties: Json = {"ok": {"type": "boolean"}}
    if vision:
        properties = {"color": {"type": "string", "enum": ["blue", "red", "green"]}}
        content = [
            {
                "type": "text",
                "text": "Определи доминирующий цвет изображения. Верни JSON с полем color: blue, red или green.",
            },
            {"type": "image_url", "image_url": {"url": _RED_SQUARE}},
        ]
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    with connect(_target(target), default_settings(), Event(), Server) as server:
        reply = server.chat(
            {
                "messages": [{"role": "user", "content": content}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "probe", "strict": True, "schema": schema},
                },
            }
        )
    try:
        choices = reply["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError
        choice = choices[0]
        if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
            raise ValueError
        answer = json.loads(choice["message"]["content"])
        if vision and answer == {"color": "red"}:
            return
        if (
            not vision
            and isinstance(answer, dict)
            and len(answer) == 1
            and answer.get("ok") is True
        ):
            return
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        pass
    if vision:
        raise ServerError(
            "Модель не определила цвет тестового изображения в заданном формате."
        )
    raise ServerError("Модель не вернула ожидаемый структурированный ответ.")


# Искусственный PNG 160×160.
_RED_SQUARE = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAKAAAACgAQMAAACxAfVuAAAAA1BMVEX/AAAZ4gk3AAAAGUlE"
    "QVR42u3BAQ0AAADCoPdP7ewBFAAAADcNIAAB8TjAxgAAAABJRU5ErkJggg=="
)


def _check(stop: Event, closed: Event) -> None:
    if stop.is_set() or closed.is_set():
        raise Cancelled("Запрос к локальной модели остановлен.")


def _interrupt(sock: socket.socket, stop: Event, closed: Event, done: Event) -> None:
    while not done.wait(0.05):
        if stop.is_set() or closed.is_set():
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            return


def _decode(status: int, data: bytes) -> Json:
    try:
        reply = json.loads(data)
    except (ValueError, RecursionError):
        reply = None
    if isinstance(reply, dict):
        if status == 200 and "error" not in reply:
            return reply
        error = reply.get("error")
        if isinstance(error, dict):
            if 400 <= status < 600 and error.get("code") == "structured_output_failed":
                raise StructuredOutputError("Модель не смогла выполнить формат ответа.")
            if (
                error.get("code") == "context_length_exceeded"
                or error.get("type") == "exceed_context_size_error"
            ):
                raise ContextOverflow("Запрос не помещается в контекст модели.")
    if 300 <= status < 400:
        raise ServerError("Перенаправление локального сервера запрещено.")
    raise ServerError(f"Ошибка локального сервера (HTTP {status}): неверный ответ.")


# @requirement REQ-LLM-001
# @requirement REQ-GEN-002
def _exchange(
    port: int, stop: Event, closed: Event, request: Json | None = None
) -> Json:
    _check(stop, closed)
    # Числовой loopback даже для localhost. HTTPConnection не использует
    # системные прокси и не следует Location.
    client = HTTPConnection("127.0.0.1", port, timeout=5)
    client.auto_open = 0
    done = Event()
    try:
        client.connect()
        assert client.sock is not None
        watcher = Thread(target=_interrupt, args=(client.sock, stop, closed, done))
        watcher.start()
        try:
            _check(stop, closed)
            if request is None:
                client.request("GET", "/v1/models")
            else:
                client.sock.settimeout(180)
                client.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(request, allow_nan=False, ensure_ascii=False).encode(),
                    {"Content-Type": "application/json"},
                )
            with client.getresponse() as response:
                return _decode(response.status, response.read())
        finally:
            done.set()
            watcher.join()
    except TimeoutError:
        raise ServerError("Локальный сервер не ответил вовремя.") from None
    except (
        HTTPException,
        OSError,
        OverflowError,
        ValueError,
        TypeError,
        RecursionError,
    ):
        raise ServerError("Сбой соединения или данных локального сервера.") from None
    finally:
        client.close()
        _check(stop, closed)


def _models(port: int, stop: Event) -> list[str]:
    data = _exchange(port, stop, Event()).get("data")
    if not isinstance(data, list) or not all(
        isinstance(item, dict) and _model(item.get("id")) for item in data
    ):
        raise ServerError("Локальный сервер вернул неверный список моделей.")
    return [item["id"] for item in data]


def _local_part(part: object) -> bool:
    if not isinstance(part, dict):
        return False
    if part.get("type") == "text":
        return part.keys() == {"type", "text"} and isinstance(part["text"], str)
    image = part.get("image_url")
    return (
        part.get("type") == "image_url"
        and part.keys() == {"type", "image_url"}
        and isinstance(image, dict)
        and image.keys() == {"url"}
        and isinstance(image["url"], str)
        and re.fullmatch(
            r"data:image/(png|jpeg|webp);base64,[A-Za-z0-9+/]+=*", image["url"]
        )
        is not None
    )


# @requirement REQ-GEN-002
def _messages(body: Json) -> list[Json]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ServerError("Нужны сообщения для локальной модели.")
    for msg in messages:
        if (
            not isinstance(msg, dict)
            or msg.keys() != {"role", "content"}
            or msg["role"] not in ("system", "user", "assistant")
        ):
            raise ServerError("Неверное сообщение для локальной модели.")
        content = msg["content"]
        if isinstance(content, str):
            continue
        if (
            not isinstance(content, list)
            or not content
            or not all(map(_local_part, content))
        ):
            raise ServerError("Нужны текст или локальные изображения data:image.")
    return messages


class _External(Server):
    def __init__(
        self, target: Target, profile: AnalysisSettings, stop: Event, reply_tokens: int
    ):
        super().__init__(profile, stop)
        self._port = _port(target["baseUrl"])
        if target["model"] not in _models(self._port, stop):
            raise ServerError("Выбранной модели нет в списке локального сервера.")
        self._target = target
        self._reply_tokens = reply_tokens

    def close(self) -> None:
        self._closed.set()

    # @requirement REQ-LLM-002
    def chat(self, body: Json) -> Json:
        with self._serial:
            _check(self._cancel, self._closed)
            request: Json = {
                "model": self._target["model"],
                "messages": _messages(body),
                "stream": False,
                "temperature": self._settings.temperature,
                "top_p": self._settings.top_p,
                "max_tokens": self._reply_tokens,
            }
            if self._target["reasoning"] != "default":
                request["reasoning_effort"] = self._target["reasoning"]
            if "response_format" in body:
                request["response_format"] = body["response_format"]
            reply = _exchange(self._port, self._cancel, self._closed, request)
            # @requirement REQ-LLM-001
            if "model" in reply and reply["model"] != self._target["model"]:
                raise ServerError("Модель в ответе не совпадает с выбранной.")
            return reply
