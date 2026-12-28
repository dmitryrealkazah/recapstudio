"""Поля JSON на границе T09. Содержимое result и params зависит от операции."""

from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    from backend.contracts.generation import DialogueGenerated, Transcribed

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
    filename: NotRequired[str]
    current: NotRequired[int]
    total: NotRequired[int]


class Model(TypedDict):
    bundleId: str
    revision: str


class ModelFile(TypedDict):
    filename: str
    sizeBytes: int


class LocatedModel(Model):
    directory: NotRequired[str]
    defaultDirectory: NotRequired[str]
    discoveredDirectory: NotRequired[str]


class ModelEntry(LocatedModel):
    state: Literal["available", "downloaded", "damaged"]
    language: ModelFile
    mmproj: ModelFile


class SpeechModelEntry(LocatedModel):
    title: str
    files: list[ModelFile]
    state: Literal["available", "downloaded", "damaged"]


class ActiveDownload(Model):
    runId: str


class Models(TypedDict):
    modelRoot: NotRequired[str]
    standardRoot: NotRequired[str]
    models: list[ModelEntry]
    speechModels: list[SpeechModelEntry]
    alignmentModels: NotRequired[list[SpeechModelEntry]]
    faceModels: list[SpeechModelEntry]
    comparisonModels: NotRequired[list[SpeechModelEntry]]
    activeDownload: NotRequired[ActiveDownload]


class Downloaded(RunEvent):
    event: Literal["downloaded"]


class CastReady(RunEvent):
    event: Literal["castReady"]


class AuditReady(RunEvent):
    event: Literal["auditReady"]
    auditId: str


class ScenesReady(RunEvent):
    event: Literal["scenesReady"]
    analysisId: str


class NarrativeReady(RunEvent):
    event: Literal["narrativeReady"]
    narrativeId: str


class ContinuityReady(RunEvent):
    event: Literal["continuityReady"]
    continuityId: str


class RecheckReady(RunEvent):
    event: Literal["recheckReady"]
    recheckId: str


class InsightReady(RunEvent):
    event: Literal["insightReady"]
    insightId: str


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
type Event = (
    Progress
    | Completed
    | Downloaded
    | CastReady
    | AuditReady
    | ScenesReady
    | NarrativeReady
    | ContinuityReady
    | RecheckReady
    | InsightReady
    | Transcribed
    | DialogueGenerated
    | Stopped
    | Failed
)
