"""Чтение дорожки, проверка чистоты голоса и базовая группировка по спектру."""

import itertools
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np
from numpy.typing import NDArray

from backend.contracts.generation import Transcript, VoicedWord
from backend.generation import source

type Vector = NDArray[np.float64]

_PITCH_WEIGHT = 2.5
_GROUP_DISTANCE = 0.65


@dataclass(frozen=True)
class Voice:
    label: str
    active_ms: frozenset[int]
    reason: str
    short_speech: bool = False
    local_speech: bool = False
    words: tuple[VoicedWord, ...] = ()

    def sounding(self, left: int, right: int, start_ms: int) -> bool:
        windows = range((left - start_ms + 19) // 20 * 20, right - start_ms + 1, 20)
        return sum(t in self.active_ms for t in windows) > len(windows) // 2


def _pitch_step(pitch: Vector) -> bool:
    # По 200 мс устойчивого тона с каждой стороны скачка. Пропускаем
    # переходное окно, в которое могли попасть оба голоса. Плавный
    # подъём тона и одиночный выброс не образуют двух таких участков.
    span = 10
    if len(pitch) < 2 * span + 1:
        return False
    windows = np.lib.stride_tricks.sliding_window_view(pitch, span)
    stable = np.ptp(windows, axis=1) < 0.12
    centres = np.median(windows, axis=1)
    gap = span + 1
    jump = abs(centres[gap:] - centres[:-gap]) * _PITCH_WEIGHT
    return bool(np.any(stable[gap:] & stable[:-gap] & (jump > _GROUP_DISTANCE)))


def _features(samples: Vector) -> tuple[Vector | None, frozenset[int], str]:
    # WAV T32: 16 кГц. Окно 40 мс, шаг 20 мс. Исключаем паузы и
    # непериодические окна до усреднения, сохраняем время для сверки губ.
    if samples.size < 3200:
        return None, frozenset(), "Слишком короткий звук."
    windows = np.lib.stride_tricks.sliding_window_view(samples, 640)[::320]
    windows = windows - windows.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(windows**2, axis=1))
    loud = np.flatnonzero(rms > max(90, np.percentile(rms, 90) * 0.1))
    if len(loud) < 8:
        return None, frozenset(), "Пауза или слишком тихий звук."
    frames = windows[loud]
    power = abs(np.fft.rfft(frames, n=2048)) ** 2
    corr = np.fft.irfft(power)[:, :231]
    corr /= corr[:, :1]
    # Первый достаточно высокий локальный максимум в диапазоне 70–400 Гц.
    peaks = (corr[:, 40:230] > corr[:, 39:229]) & (corr[:, 40:230] >= corr[:, 41:])
    scores = np.where(peaks, corr[:, 40:230], 0)
    best = scores.max(axis=1)
    voiced = best > 0.48
    if voiced.sum() < max(8, len(loud) * 0.3):
        return None, frozenset(), "Недостаточно чистого голосового сигнала."
    periods = 40 + (scores[voiced] >= best[voiced, None] * 0.9).argmax(axis=1)
    pitch = np.log2(16000 / periods)
    low, high = np.percentile(pitch, [15, 85])

    # Две устойчивые сравнимые негармонические вершины — возможная
    # одновременная речь. Не пытаемся разделить её без модели источников.
    spectrum = abs(np.fft.rfft(frames[voiced] * np.hanning(640), n=2048))
    band = spectrum[:, 9:54]
    strongest = band.argmax(axis=1) + 9
    bins = np.arange(9, 54)
    ratios = np.maximum(bins, strongest[:, None]) / np.minimum(bins, strongest[:, None])
    competing = (abs(bins - strongest[:, None]) >= 7) & (
        abs(ratios - np.rint(ratios)) > 0.13
    )
    mixed = (band * competing).max(axis=1) > band.max(axis=1) * 0.65
    if high - low > 0.65 or mixed.mean() > 0.35 or _pitch_step(pitch):
        return None, frozenset(), "Возможны разные голоса или помехи."

    edges = [9, 25, 45, 70, 105, 155, 225, 320, 460, 640]
    energy = np.stack(
        [np.sum(spectrum[:, a:b] ** 2, axis=1) for a, b in itertools.pairwise(edges)],
        axis=1,
    )
    shape = np.sqrt(energy / np.maximum(energy.sum(axis=1, keepdims=True), 1))
    vector = np.r_[np.median(pitch) * _PITCH_WEIGHT, shape.mean(axis=0)]
    return vector, frozenset(int(i + 1) * 20 for i in loud[voiced]), ""


def _cluster(centres: list[tuple[Vector, int]], vector: Vector) -> str:
    # Последовательная кластеризация без заданного числа персонажей.
    distances = [float(np.linalg.norm(vector - centre)) for centre, _ in centres]
    if not distances or min(distances) > _GROUP_DISTANCE:
        centres.append((vector, 1))
        return f"v{len(centres)}"
    index = int(np.argmin(distances))
    centre, count = centres[index]
    centres[index] = (centre + (vector - centre) / (count + 1), count + 1)
    return f"v{index + 1}"


# @requirement REQ-FACT-006
def voices(
    film: Path,
    speech: Transcript,
    stop: Event,
    advance: Callable[[], None],
    classify: Callable[[Vector, frozenset[int]], Voice] | None = None,
) -> list[Voice]:
    centres: list[tuple[Vector, int]] = []
    result: list[Voice] = []
    with (
        source.prepare(film, speech["streamIndex"], stop) as audio,
        wave.open(str(audio.path), "rb") as wav,
    ):
        for segment in speech["segments"]:
            start = segment["startMs"] - audio.offset_ms
            end = segment["endMs"] - audio.offset_ms
            if not 0 <= start < end <= audio.duration_ms:
                raise ValueError("Фраза вне выбранной звуковой дорожки.")
            wav.setpos(start * 16)
            samples = np.frombuffer(wav.readframes((end - start) * 16), "<i2").astype(
                np.float64
            )
            vector, active, reason = _features(samples)
            if vector is None:
                result.append(Voice("", active, reason))
            elif classify is not None:
                result.append(classify(samples, active))
            else:
                result.append(Voice(_cluster(centres, vector), active, reason))
            advance()
    return result
