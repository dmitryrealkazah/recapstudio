"""Контракт T29. Параметры и результаты команд внутри конвертов T09."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from backend.contracts.ipc import Failed, Model, Progress, Stopped


@dataclass(frozen=True)
class AudioSource:
    """Временный моно WAV PCM s16le 16000 Гц; смещение первого сэмпла от видео."""

    path: Path
    offset_ms: int
    duration_ms: int


@dataclass(frozen=True)
class RawSegment:
    """[start_ms, end_ms) от начала WAV, без поправки offset_ms."""

    start_ms: int
    end_ms: int
    text: str


type SpeechProgress = Callable[[int, int], None]  # обработано и всего, мс WAV


class AlignmentParams(Model):
    sourceTranscriptId: str


class Word(TypedDict):
    index: int
    raw: str
    normalized: str | None
    startMs: NotRequired[int]
    endMs: NotRequired[int]


class VoicedWord(Word):
    voice: str
    reason: str


class AlignedSegment(TypedDict):
    segmentId: str
    words: list[Word]
    reason: NotRequired[str]


class Alignment(AlignmentParams):
    settings: str
    segments: list[AlignedSegment]


class TranscribeParams(Model):
    inputRevision: str
    streamIndex: int
    alignment: NotRequired[AlignmentParams]


class TranscriptParams(TranscribeParams):
    transcriptId: NotRequired[str]


class RunResult(TypedDict):
    runId: str


class Transcribed(TypedDict):
    type: Literal["event"]
    event: Literal["transcribed"]
    stage: Literal["transcribe"]
    runId: str
    transcriptId: str


class Segment(TypedDict):
    """[startMs, endMs) от первого отображаемого кадра MKV."""

    segmentId: str
    startMs: int
    endMs: int
    text: str


class Transcript(Model):
    transcriptId: str
    title: str
    streamIndex: int
    segments: list[Segment]
    alignment: NotRequired[Alignment]


class TranscriptResult(TypedDict):
    transcript: Transcript | None


type DialogueMode = Literal["dialogue", "multimodal", "characters"]


class GenerateDialogueParams(TypedDict):
    inputRevision: str
    transcriptId: str
    mode: NotRequired[DialogueMode]


class DialogueParams(GenerateDialogueParams):
    dialogueId: NotRequired[str]


class DialogueGenerated(TypedDict):
    type: Literal["event"]
    event: Literal["dialogueGenerated"]
    stage: Literal["dialogue"]
    runId: str
    dialogueId: str


type GenerationEvent = Progress | Transcribed | DialogueGenerated | Failed | Stopped


class FrameRef(TypedDict):
    frameId: str
    timeMs: int


class Character(TypedDict):
    id: str
    name: str


class Speaker(TypedDict):
    basis: Literal["direct", "profile", "narrator", "unknown"]
    faceId: str
    name: str
    reason: str


class SpeechSource(Segment, Speaker):
    frameIds: list[str]


class Participant(TypedDict):
    sourceId: str
    basis: Literal["direct", "profile", "narrator", "unknown", "phrase", "frame"]
    faceId: str
    name: str
    quote: str
    confirmed: bool


type EventRoles = dict[
    Literal["speaker", "addressee", "subject", "actor"], list[Participant]
]


class StoryEvent(TypedDict):
    eventId: str
    segmentIds: list[str]
    frames: NotRequired[list[FrameRef]]
    characters: NotRequired[list[Character]]
    speakers: NotRequired[list[SpeechSource]]
    roles: NotRequired[EventRoles]
    text: str


class ScriptLine(TypedDict):
    eventIds: list[str]
    text: str


class Dialogue(TypedDict):
    mode: NotRequired[DialogueMode]
    castId: NotRequired[str]
    streamIndex: NotRequired[int]
    voiceModel: NotRequired[str]
    elapsedMs: NotRequired[int]
    dialogueId: str
    transcriptId: str
    events: list[StoryEvent]
    lines: list[ScriptLine]


class DialogueResult(TypedDict):
    dialogue: Dialogue | None
