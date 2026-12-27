"""Локальная разметка речи Silero v6 и сравнение голосов по всему фильму."""

import wave
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from threading import Event

import numpy as np
from numpy.typing import NDArray

from backend.contracts.generation import Transcript
from backend.generation import source
from backend.generation.speakers_audio import Vector, Voice
from backend.generation.speakers_wespeaker import _check, embedder

type Detector = Callable[[NDArray[np.float32]], NDArray[np.float32]]
type Embed = Callable[[Vector], Vector | None]

# Экспериментальные границы косинуса: уверенная пара, допустимое
# сходство с остальными в группе и запас перед второй группой.
_PAIR = 0.55
_COMPATIBLE = 0.45
_MARGIN = 0.08


def _silero() -> Detector:
    # В faster-whisper 1.2.1 get_vad_model открывает комплектный ONNX
    # из assets, CPUExecutionProvider с одним потоком intra/inter.
    try:
        detector: Detector = import_module("faster_whisper.vad").get_vad_model()
    except (ImportError, OSError) as exc:
        raise ValueError("Для Silero VAD нужны зависимости speech.") from exc
    return detector


def _active(samples: Vector, detector: Detector) -> NDArray[np.intp]:
    # Silero: вероятность на 512 отсчётов. Для губ сохраняем начала
    # исходных окон 20 мс от начала фразы, не от начала первого звука.
    pcm = np.pad(samples, (0, -samples.size % 512)).astype(np.float32)
    pcm /= 32768
    probabilities = detector(pcm).reshape(-1)
    frames = samples[: samples.size // 320 * 320].reshape(-1, 320)
    centres = np.arange(len(frames)) * 320 + 160
    speech = probabilities[centres // 512] >= 0.5
    # Не переносим остаточную активность VAD на тишину после речи.
    return np.flatnonzero(speech & (frames.std(axis=1) > 10))


# @requirement REQ-FACT-010
def _overlap(frames: Vector, indices: NDArray[np.intp]) -> bool:
    # Только положительное свидетельство наложения: две сравнимые
    # негармонические вершины, устойчивые не менее 160 мс. Отсутствие
    # основного тона или его изменение сами по себе не мешают WeSpeaker.
    if len(indices) < 8:
        return False
    windows = np.lib.stride_tricks.sliding_window_view(frames.ravel(), 1280)[::320]
    starts = indices[:-3][indices[3:] - indices[:-3] == 3]
    spectrum = abs(np.fft.rfft(windows[starts] * np.hanning(1280), n=2048))
    band = spectrum[:, 9:52]
    peaks = (band > spectrum[:, 8:51]) & (band >= spectrum[:, 10:53])
    power = np.where(peaks, band, 0)
    top = np.argsort(power, axis=1)[:, -2:]
    heights = np.take_along_axis(power, top, axis=1)
    low, high = (np.sort(top, axis=1) + 9).T
    ratio = high / low
    mixed = (
        (heights[:, 0] > 0.65 * heights[:, 1])
        & (high - low >= 5)
        & (abs(ratio - np.rint(ratio)) > 0.13)
        & (heights[:, 0] > 0.1 * spectrum.max(axis=1))
    )
    if len(starts) < 5:
        return False
    spans = np.lib.stride_tricks.sliding_window_view
    stable = (
        (starts[4:] - starts[:-4] == 4)
        & spans(mixed, 5).all(axis=1)
        & (np.ptp(spans(low, 5), axis=1) <= 1)
        & (np.ptp(spans(high, 5), axis=1) <= 1)
    )
    return bool(stable.any())


def _profile(
    samples: Vector, detector: Detector, embed: Embed
) -> tuple[Voice, Vector | None]:
    indices = _active(samples, detector)
    active = frozenset(int(i * 20) for i in indices)
    if not active:
        return Voice("", active, "Silero не обнаружил речь."), None
    frames = samples[: samples.size // 320 * 320].reshape(-1, 320)
    if _overlap(frames, indices):
        return Voice("", active, "Возможно наложение голосов."), None
    # Через паузу в 240 мс не склеиваем даже короткие реплики. Если
    # для отдельного участка нет 600 мс, смену голоса проверить нельзя.
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 12) + 1)
    if len(runs) > 1 and any(len(run) < 30 for run in runs):
        return Voice("", active, "Не исключена смена голоса после паузы."), None
    if len(active) < 40:
        if not np.any(indices[7:] - indices[:-7] == 7):
            return Voice("", active, "Недостаточно устойчивой речи."), None
        return Voice(
            "", active, "Слишком мало речи для WeSpeaker.", short_speech=True
        ), None
    parts: list[Vector] = []
    for run in runs:
        for chunk in np.array_split(run, len(run) // 30):
            vector = embed(frames[chunk].reshape(-1))
            if vector is None:
                return Voice("", active, "Неустойчивые признаки голоса."), None
            if any(vector @ other < 0.35 for other in parts):
                return Voice("", active, "Возможна смена голоса или помехи."), None
            parts.append(vector)
    mean = np.mean(parts, axis=0)
    return Voice("", active, ""), mean / np.linalg.norm(mean)


# @requirement REQ-FACT-010
def _labels(vectors: list[Vector], stop: Event) -> list[str]:
    """Вход в порядке времени фильма."""
    matrix = np.stack(vectors)
    scores = matrix @ matrix.T
    np.fill_diagonal(scores, -1)
    # Исключаем «мост» ещё до формирования групп: две почти одинаково
    # близкие опоры сами не похожи друг на друга.
    ambiguous = np.zeros(len(scores), dtype=bool)
    for i, row in enumerate(scores):
        _check(stop)
        best = row.argmax()
        rivals = row >= max(_COMPATIBLE, row[best] - _MARGIN)
        rivals[best] = False
        ambiguous[i] = np.any(scores[best, rivals] < _COMPATIBLE)
    scores[:, ambiguous] = -1
    scores[ambiguous] = -1
    # Начинаем с самых плотных окрестностей, при равенстве — по времени.
    # Нужна сильная пара и совместимость со ВСЕЙ группой: цепочка
    # промежуточных совпадений не может склеить два разных голоса.
    order = np.argsort(-(scores >= _PAIR).sum(axis=1), kind="stable")
    groups: list[list[int]] = []
    membership = np.full(len(scores), -1)
    for index in order:
        _check(stop)
        if ambiguous[index]:
            continue
        nearby = np.unique(membership[scores[index] >= _PAIR])
        matches = [
            int(g)
            for g in nearby
            if g >= 0 and scores[index, groups[g]].min() >= _COMPATIBLE
        ]
        if len(matches) == 1:
            membership[index] = matches[0]
            groups[matches[0]].append(int(index))
        elif not matches:
            membership[index] = len(groups)
            groups.append([int(index)])

    labels = [""] * len(vectors)
    number = 0
    for group in groups:
        _check(stop)
        # Повторный проход видит и более поздние группы. Не используем
        # пограничную фразу как доказательство для одного из двух голосов.
        outside = np.ones(len(vectors), dtype=bool)
        outside[group] = False
        kept: list[int] = []
        for i in group:
            _check(stop)
            best = scores[i, group].max()
            rival = scores[i, outside].max(initial=-1)
            if rival < max(_COMPATIBLE, best - _MARGIN):
                kept.append(i)
        # Удалённая опора не должна соединять оставшиеся фразы.
        # Выделяем компоненты сильных связей только среди принятых.
        unseen = set(kept)
        for seed in kept:
            _check(stop)
            if seed not in unseen:
                continue
            unseen.remove(seed)
            component = [seed]
            for i in component:
                _check(stop)
                neighbours = unseen.intersection(np.flatnonzero(scores[i] >= _PAIR))
                component.extend(neighbours)
                unseen.difference_update(neighbours)
            if len(component) == 1 and len(group) > 1:
                continue
            number += 1
            for i in component:
                _check(stop)
                labels[i] = f"v{number}"
    return labels


# @requirement REQ-FACT-006
# @requirement REQ-FACT-010
def voices(
    film: Path,
    speech: Transcript,
    stop: Event,
    advance: Callable[[], None],
) -> list[Voice]:
    _check(stop)
    embed = embedder(stop, limited=True)
    detector = _silero()
    result: list[Voice] = []
    profiles: dict[int, Vector] = {}
    segments = speech["segments"]
    with (
        source.prepare(film, speech["streamIndex"], stop) as audio,
        wave.open(str(audio.path), "rb") as wav,
    ):
        for index, segment in enumerate(segments):
            _check(stop)
            start = segment["startMs"] - audio.offset_ms
            end = segment["endMs"] - audio.offset_ms
            if not 0 <= start < end <= audio.duration_ms:
                raise ValueError("Фраза вне выбранной звуковой дорожки.")
            wav.setpos(start * 16)
            samples = np.frombuffer(wav.readframes((end - start) * 16), "<i2")
            voice, vector = _profile(samples.astype(np.float64), detector, embed)
            result.append(voice)
            if vector is not None:
                profiles[index] = vector
            advance()
    _check(stop)
    if profiles:
        order = sorted(
            profiles, key=lambda i: (segments[i]["startMs"], segments[i]["segmentId"])
        )
        labels = _labels([profiles[i] for i in order], stop)
        for i, label in zip(order, labels, strict=True):
            _check(stop)
            reason = "" if label else "Неоднозначное сходство голосов."
            result[i] = Voice(label, result[i].active_ms, reason)
    _check(stop)
    return result
