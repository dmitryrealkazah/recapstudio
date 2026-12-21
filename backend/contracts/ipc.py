"""Поля JSON на границе T09. Содержимое result и params зависит от операции."""

from typing import Literal, NotRequired, TypedDict

PROTOCOL_VERSION = 1


class Error(TypedDict):
    code: str
    stage: str
    message: str
    phraseId: NotRequired[str]


class Command(TypedDict):
    type: Literal["command"]
    requestId: str
    method: str
    params: dict[str, object]


class Success(TypedDict):
    type: Literal["response"]
    requestId: str
    result: dict[str, object]


class Failure(TypedDict):
    type: Literal["response"]
    requestId: str
    error: Error


class RunEvent(TypedDict):
    type: Literal["event"]
    runId: str
    stage: str


class Progress(RunEvent):
    event: Literal["progress"]
    phraseId: NotRequired[str]
    current: NotRequired[int]
    total: NotRequired[int]


class Completed(RunEvent):
    event: Literal["completed"]
    buildId: str
    timelineFile: NotRequired[str]


class Stopped(RunEvent):
    event: Literal["stopped"]


class Failed(RunEvent):
    event: Literal["failed"]
    error: Error


type Response = Success | Failure
type Event = Progress | Completed | Stopped | Failed
