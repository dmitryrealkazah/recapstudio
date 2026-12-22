"""Контракты Python. Все интервалы [start, end), с нуля, без таймкода Resolve."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Frames:
    start: int
    end: int

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError("Нужен непустой интервал кадров")


@dataclass(frozen=True)
class Source:
    normalized_path: str
    size_bytes: int
    mtime_ns: int
    stream_index: int
    codec: str
    width: int
    height: int
    time_base: Fraction
    start_pts: int
    duration_ticks: int
    fps: Fraction


@dataclass(frozen=True)
class CheckedRegion:
    source: Source
    detector_version: str
    detector_settings: tuple[tuple[str, str], ...]
    frames: Frames
    cuts: tuple[int, ...]  # Первые кадры новых планов; () — проверено, склеек нет.


@dataclass(frozen=True)
class ModelVersion:
    bundle_id: str
    revision: str


@dataclass(frozen=True)
class Weights:
    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class Runtime:
    model: ModelVersion
    language: Weights
    mmproj: Weights
    llama_build: str


@dataclass(frozen=True)
class AnalysisSettings:
    model: ModelVersion
    image_long_side_px: int
    sampling: str
    images_per_shot: int
    max_images_per_request: int
    context_tokens: int
    reply_tokens: int
    temperature: float
    top_p: float
    seed: int


@dataclass(frozen=True)
class Project:
    film: Path
    csv: Path
    voice_dir: Path
    radius_seconds: float
    analysis: AnalysisSettings


@dataclass(frozen=True)
class Phrase:
    phrase_id: str
    csv_line: int
    text: str
    anchor_ms: int
    recording: Path


@dataclass(frozen=True)
class VoiceInterval:
    phrase_id: str
    start_sample: int
    end_sample: int


@dataclass(frozen=True)
class VoiceTrack:
    wav: Path
    sample_rate_hz: int
    intervals: tuple[VoiceInterval, ...]  # Отсчёты на канал, а не байты PCM.


@dataclass(frozen=True)
class Image:
    image_id: str
    frame: int
    sha256: str


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    shot_id: str
    available: Frames
    images: tuple[Image, ...]


@dataclass(frozen=True)
class PromptLine:
    text: str
    anchor_ms: int


@dataclass(frozen=True)
class QwenInput:
    source: Source
    target: PromptLine
    previous: PromptLine | None
    following: PromptLine | None
    candidates: tuple[Candidate, ...]
    runtime: Runtime
    settings: AnalysisSettings
    batching_version: str
    batching_parameters: tuple[tuple[str, str], ...]
    instruction: str
    response_schema_json: str


@dataclass(frozen=True)
class Match:
    candidate_id: str
    core: Frames
    role: Literal["direct", "reaction", "context"]
    identity: Literal["supported", "uncertain", "irrelevant"]
    evidence: str


@dataclass(frozen=True)
class Sequence:
    candidate_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Selection:
    """Проверенный результат одной реплики, включая осмысленный Selection((), ())."""

    matches: tuple[Match, ...]
    sequences: tuple[Sequence, ...]


@dataclass(frozen=True)
class Placement:
    phrase_id: str
    candidate_id: str
    shot_id: str
    source: Frames
    timeline: Frames


@dataclass(frozen=True)
class Clip:
    clip_id: str
    source: Frames
    timeline: Frames
    placements: tuple[Placement, ...]


@dataclass(frozen=True)
class Issue:
    kind: Literal["gap", "identity"]
    phrase_id: str
    timeline: Frames
    reason: str


@dataclass(frozen=True)
class EditPlan:
    fps: Fraction
    video: Path
    voice: VoiceTrack
    clips: tuple[Clip, ...]
    issues: tuple[Issue, ...]  # Пробелы и пометки на V1.


@dataclass(frozen=True)
class PhraseInterval:
    """Вся реплика на V1. После округления ей может не достаться ни кадра."""

    phrase_id: str
    start_frame: int
    end_frame: int

    def __post_init__(self) -> None:
        if not 0 <= self.start_frame <= self.end_frame:
            raise ValueError("Некорректные границы реплики на V1")


@dataclass(frozen=True)
class BuildReport:
    build_id: str
    published_at_iso: str
    timeline_file: Path
    narration_file: Path
    duration_samples: int
    sample_rate_hz: int
    fps: Fraction
    start_timecode: str
    drop_frame: bool
    clips: tuple[Clip, ...]
    phrases: tuple[PhraseInterval, ...]
    issues: tuple[Issue, ...]
    total_ms: int
    stage_ms: tuple[tuple[str, int], ...]
    cached_phrases: int
    qwen_requests: int
    gap_frames: int
    radius_seconds: float
    analysis: AnalysisSettings
    runtime: Runtime | None  # Контрольный монтаж без модели.
    search_passes: tuple[tuple[int, int], ...] = ()
