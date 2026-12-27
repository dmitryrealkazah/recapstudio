"""Разметка всей дорожки на шкале WAV и проекция на исходные фразы."""

import wave
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from itertools import accumulate
from pathlib import Path
from threading import Event

import numpy as np
from numpy.typing import NDArray

from backend.contracts.generation import Segment
from backend.generation import community, diarization
from backend.generation.speakers_audio import Vector, Voice
from backend.generation.speakers_wespeaker import _check, embedder


@dataclass(frozen=True)
class _Turn:
    start: int
    end: int
    label: str
    window: int = 0
    reason: str = ""
    short: bool = False


def _continuous() -> diarization.Detector:
    # faster-whisper 1.2.1 обнуляет h/c и контекст в каждом вызове.
    # Передаём их между блоками того же комплектного Silero v6.
    try:
        session = import_module("faster_whisper.vad").get_vad_model().session
    except (ImportError, OSError) as exc:
        raise ValueError("Для Silero VAD нужны зависимости speech.") from exc
    state = {
        "h": np.zeros((1, 1, 128), np.float32),
        "c": np.zeros((1, 1, 128), np.float32),
    }
    tail = np.zeros(64, np.float32)

    def detect(pcm: NDArray[np.float32]) -> NDArray[np.float32]:
        chunks = pcm.reshape(-1, 512)
        context = np.vstack((tail, chunks[:-1, -64:]))
        tail[:] = chunks[-1, -64:]
        output, state["h"], state["c"] = session.run(
            None, {"input": np.hstack((context, chunks)), **state}
        )
        return np.asarray(output, dtype=np.float32)

    return detect


def _activity(wav: wave.Wave_read, stop: Event) -> NDArray[np.intp]:
    detect = _continuous()
    # 16 с кратны шагам Silero (32 мс) и окон артикуляции (20 мс).
    blocks = []
    for offset in range(0, wav.getnframes(), 256000):
        _check(stop)
        pcm = np.frombuffer(wav.readframes(256000), "<i2").astype(np.float64)
        blocks.append(diarization._active(pcm, detect) + offset // 320)
    return np.concatenate(blocks)


# @requirement REQ-FACT-011
def _tracks(wav: wave.Wave_read, stop: Event) -> list[_Turn]:
    embed = embedder(stop, limited=True)
    active = _activity(wav, stop)
    _check(stop)
    if not active.size:
        return []
    profiles: dict[int, Vector] = {}
    windows: list[tuple[NDArray[np.intp], str]] = []
    # Как в T96: не объединяем через 240 мс тишины. Признаки снимаем
    # с 0.8–1.6 с активной речи, не растягивая короткую реплику тишиной.
    for run in np.split(active, np.flatnonzero(np.diff(active) > 12) + 1):
        for chunk in np.array_split(run, max(1, len(run) // 40)):
            _check(stop)
            # Захват соседних окон нужен для наложения на самом стыке.
            left = max(0, int(chunk[0]) - 7)
            right = int(chunk[-1]) + 8
            lo, hi = np.searchsorted(active, [left, right])
            context = active[lo:hi]
            wav.setpos(left * 320)
            pcm = np.frombuffer(wav.readframes((right - left) * 320), "<i2")
            frames = pcm[: pcm.size // 320 * 320].astype(np.float64).reshape(-1, 320)
            reason = ""
            if diarization._overlap(frames, context - left):
                reason = "Возможно наложение голосов."
            elif not np.any(chunk[7:] - chunk[:-7] == 7):
                reason = "Недостаточно устойчивой речи."
            elif len(chunk) >= 40:
                # Сверяем начало и конец окна до усреднения, иначе
                # смена без паузы породила бы профиль третьего голоса.
                size = max(30, (len(chunk) + 1) // 2)
                first = embed(frames[chunk[:size] - left].ravel())
                last = embed(frames[chunk[-size:] - left].ravel())
                if first is None or last is None:
                    reason = "Неустойчивые признаки голоса WeSpeaker."
                elif first @ last < diarization._PAIR:
                    reason = "Возможна смена голоса."
                else:
                    mean = first + last
                    profiles[len(windows)] = mean / np.linalg.norm(mean)
            windows.append((chunk, reason))

    labels: dict[int, str] = {}
    if profiles:
        names = diarization._labels(list(profiles.values()), stop)
        labels = dict(zip(profiles, names, strict=True))
    turns = []
    for i, (indices, reason) in enumerate(windows):
        _check(stop)
        if i in labels and not labels[i]:
            reason = "Неоднозначное сходство голосов."
        for span in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            turns.append(
                _Turn(
                    int(span[0]) * 20,
                    int(span[-1] + 1) * 20,
                    labels.get(i, ""),
                    i,
                    reason,
                    short=not reason and len(indices) < 40,
                )
            )
    return turns


def _match(start: int, end: int, hits: list[_Turn]) -> Voice:
    # Проверяем даже пересечение короче шага ASD. Окна ASD отсчитываются
    # от фразы (не от WAV), активность определяется по центру окна.
    windows: set[int] = set()
    previous = hits[0].start if hits else start
    mixed = False
    stable = False
    for turn in hits:
        mixed |= turn.start < previous
        previous = max(previous, turn.end)
        first = max(0, (turn.start - start + 9) // 20)
        last = min((end - start) // 20, (turn.end - start + 9) // 20)
        stable |= last - first >= 8
        windows.update(range(first * 20, last * 20, 20))
    active = frozenset(windows)
    if mixed:
        return Voice("", active, "Возможно наложение или смена голосов.")
    if not active:
        return Voice("", active, "Речь не обнаружена.")
    labels = {turn.label for turn in hits}
    if len(labels) != 1 or ("" in labels and len({t.window for t in hits}) > 1):
        return Voice("", active, "Не исключена смена голоса.")
    if hits[0].reason:
        return Voice("", active, hits[0].reason)
    # Экспериментальная граница: единичная активность в длинной фразе
    # не доказывает её принадлежность голосу.
    if len(active) * 40 < end - start:
        return Voice("", active, "Недостаточное покрытие фразы речью.")
    if "" in labels:
        if hits[0].short and stable:
            return Voice(
                "", active, "Слишком мало речи для WeSpeaker.", short_speech=True
            )
        return Voice("", active, "Недостаточно устойчивой речи.")
    return Voice(hits[0].label, active, "")


# @requirement REQ-FACT-011
def voices(
    path: Path,
    offset_ms: int,
    segments: list[Segment],
    model: str,
    stop: Event,
    advance: Callable[[], None],
) -> list[Voice]:
    _check(stop)
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("Нужен монофонический WAV PCM16 16 кГц.")
        duration = round(wav.getnframes() / 16)
        bounds = [(s["startMs"] - offset_ms, s["endMs"] - offset_ms) for s in segments]
        if not duration or any(not 0 <= a < b <= duration for a, b in bounds):
            raise ValueError("Фраза вне выбранной звуковой дорожки.")
        if model == "tracks":
            turns = _tracks(wav, stop)
        elif model == "community":
            turns = [_Turn(*row) for row in sorted(community.intervals(path, stop))]
        else:
            raise ValueError("Неизвестный способ разметки дорожки.")

    # Префиксный максимум не пропустит длинный интервал, внутри которого
    # другой говорящий уже закончил свою реплику.
    ends = list(accumulate((t.end for t in turns), max))
    result = []
    for start, end in bounds:
        _check(stop)
        hits = []
        for i in range(bisect_right(ends, start), len(turns)):
            turn = turns[i]
            if turn.start >= end:
                break
            if turn.end > start:
                hits.append(turn)
        result.append(_match(start, end, hits))
        advance()
    _check(stop)
    return result
