"""Разметка всей дорожки на шкале WAV и проекция на исходные фразы."""

import wave
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib import import_module
from itertools import accumulate
from pathlib import Path
from threading import Event

import numpy as np
from numpy.typing import NDArray

from backend.contracts.generation import Alignment, Segment, VoicedWord, Word
from backend.generation import community, diarization
from backend.generation.alignment import _words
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
    local: bool = False
    region: int = 0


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


@dataclass(frozen=True)
class _Interval:
    indices: NDArray[np.intp]
    profile: Vector | None = None
    reason: str = ""


# Как в T96, различаем противоречие и отсутствие сильной пары.
_CONFLICT = 0.35
_MISSING = "Неустойчивые признаки голоса WeSpeaker."
_UNSTABLE = "Неустойчивый голос внутри участка."


def _refine(
    start: int,
    end: int,
    boundary: int,
    vector: Callable[[int, int], Vector | None],
) -> tuple[float, int] | None:
    # Уточняем только подозрительный стык, вплоть до шага VAD.
    # 800 мс с каждой стороны уменьшают примесь третьего участка в A–B–A.
    def compare(cut: int, width: int) -> float | None:
        left = vector(max(start, cut - width), cut)
        right = vector(cut, min(end, cut + width))
        if left is None or right is None:
            return None
        return float(left @ right)

    scores: dict[int, float] = {}
    for step in (20, 10, 5, 2, 1):
        for cut in (boundary, boundary - step, boundary + step):
            if cut < start + 40 or cut > end - 40 or cut in scores:
                continue
            score = compare(cut, 40)
            if score is None:
                return None
            scores[cut] = score
        boundary = min(scores, key=scores.__getitem__)
    best = scores[boundary]
    if best >= _CONFLICT:
        return best, boundary

    # У края 800 мс захватывают начало соседней реплики. Внутри A–B–A
    # одно и то же количество B может попасть в несколько соседних окон.
    # Только уже подтверждённую смену уточняем на меньшем контексте.
    tied = any(cut != boundary and score == best for cut, score in scores.items())
    if tied or min(boundary - start, end - boundary) == 40:
        for step in (10, 5, 3, 2, 1):
            for cut in (boundary - step, boundary + step):
                if cut < start + 30 or cut > end - 30:
                    continue
                score = compare(cut, 40)
                if score is None:
                    return None
                if score == best:
                    old = compare(boundary, 30)
                    new = compare(cut, 30)
                    if old is None or new is None:
                        return None
                    if new < old:
                        boundary = cut
                if score < best:
                    best, boundary = score, cut
    return best, boundary


def _returning_voice(
    cuts: list[tuple[int, int, int, int]], probes: list[Vector]
) -> int | None:
    # В короткой вставке B даже самое непохожее окно содержит часть A.
    # Сравниваем уже измеренные соседние опоры A–B–A: если края ближе
    # друг к другу, чем к середине, уточняем наиболее заметный провал.
    before: dict[int, Vector] = {}
    best = diarization._MARGIN
    boundary = None
    for i, (a, cut, _, _) in enumerate(cuts):
        middle, right = probes[2 * i : 2 * i + 2]
        before[cut] = middle
        if a not in before:
            continue
        left = before[a]
        outside = float(left @ right)
        contrast = outside - max(float(left @ middle), float(middle @ right))
        if outside >= diarization._PAIR and contrast > best:
            best, boundary = contrast, cut
    return boundary


# @requirement REQ-FACT-011
def _intervals(
    run: NDArray[np.intp], samples: Vector, embed: diarization.Embed, stop: Event
) -> list[_Interval]:
    """Границы в отсчётах активной речи (20 мс), не по фразам или группам."""
    cache: dict[tuple[int, int], Vector | None] = {}

    def vector(a: int, b: int) -> Vector | None:
        _check(stop)
        if (a, b) not in cache:
            cache[a, b] = embed(samples[a * 320 : b * 320])
        return cache[a, b]

    result = []
    pending = [(0, len(run))]
    while pending:
        start, end = pending.pop()
        indices = run[start:end]
        if not np.any(indices[7:] - indices[:-7] == 7):
            result.append(_Interval(indices, reason="Недостаточно устойчивой речи."))
            continue
        if len(indices) < 40:
            result.append(_Interval(indices))
            continue

        # По обе стороны пробного стыка берём до 1.2 с. При сдвиге
        # стыка на 200 мс соседние измерения используют общий контекст.
        # Короткий участок проверяем целиком с двух концов, не дробим.
        if len(indices) < 80:
            width = max(30, (len(indices) + 1) // 2)
            cuts = [(start, start + width, end - width, end)]
        else:
            cuts = []
            for cut in sorted({*range(start + 40, end - 40, 10), end - 40}):
                size = min(60, cut - start, end - cut)
                cuts.append((cut - size, cut, cut, cut + size))
        scores: list[tuple[float, int]] = []
        probes: list[Vector] = []
        for a, cut, b, finish in cuts:
            left = vector(a, cut)
            right = vector(b, finish)
            if left is None or right is None:
                break
            scores.append((float(left @ right), cut))
            probes.extend((left, right))
        if len(scores) != len(cuts):
            result.append(_Interval(indices, reason=_MISSING))
            continue

        score, boundary = min(scores)
        if score < _CONFLICT and len(indices) < 80:
            result.append(_Interval(indices, reason="Возможна смена голоса."))
            continue
        # Короткий B в A–B–A может дать лишь неоднозначное сходство
        # на 1.2 с. Отсутствие сильной пары — повод уточнить, не разрезать.
        if len(indices) >= 80:
            candidate = (
                boundary
                if score < diarization._PAIR
                else _returning_voice(cuts, probes)
            )
        else:
            candidate = None
        if candidate is not None:
            refined = _refine(start, end, candidate, vector)
            if refined is None:
                result.append(_Interval(indices, reason=_MISSING))
                continue
            best, boundary = refined
            if best < _CONFLICT:
                # Снова проверяем обе стороны без примеси соседнего
                # голоса. Стек сохраняет хронологию даже для A–B–A.
                pending.extend(((boundary, end), (start, boundary)))
                continue
            if score < _CONFLICT:
                result.append(_Interval(indices, reason=_UNSTABLE))
                continue

        # Плавная цепочка переходных окон может скрыть два разных
        # голоса. Если обе крайние пары противоречат друг другу, но
        # найти стык не удалось, не подтверждаем даже локальный голос.
        if len(scores) >= 4 and all(
            head @ tail < _CONFLICT
            for head in (probes[0], probes[2])
            for tail in (probes[-3], probes[-1])
        ):
            result.append(_Interval(indices, reason=_UNSTABLE))
            continue
        profile = vector(start, end)
        if profile is None:
            result.append(_Interval(indices, reason=_MISSING))
        elif any(profile @ probe < _CONFLICT for probe in probes):
            result.append(_Interval(indices, reason=_UNSTABLE))
        else:
            result.append(_Interval(indices, profile))
    return result


def _analyse_run(
    wav: wave.Wave_read, run: NDArray[np.intp], embed: diarization.Embed, stop: Event
) -> list[_Interval]:
    start = int(run[0])
    wav.setpos(start * 320)
    pcm = np.frombuffer(wav.readframes(int(run[-1] - start + 1) * 320), "<i2")
    frames = pcm.astype(np.float64).reshape(-1, 320)
    # Ограничиваем память спектральной проверки. Её блоки не являются
    # границами голоса: отделяем лишь блоки с наложением, учитывая
    # необходимые для _overlap восемь окон даже поперёк стыка.
    mixed = np.zeros(len(run), dtype=bool)
    for pos in range(0, len(run), 80):
        _check(stop)
        context = run[max(0, pos - 7) : pos + 87] - start
        mixed[pos : pos + 80] = diarization._overlap(frames, context)

    intervals: list[_Interval] = []
    for positions in np.split(np.arange(len(run)), np.flatnonzero(np.diff(mixed)) + 1):
        indices = run[positions]
        if mixed[positions[0]]:
            intervals.append(_Interval(indices, reason="Возможно наложение голосов."))
        else:
            samples = frames[indices - start].ravel()
            intervals.extend(_intervals(indices, samples, embed, stop))
    return intervals


def _tracks(wav: wave.Wave_read, stop: Event) -> list[_Turn]:
    embed = embedder(stop, limited=True)
    active = _activity(wav, stop)
    _check(stop)
    if not active.size:
        return []
    profiles: dict[int, Vector] = {}
    windows: list[tuple[_Interval, int]] = []
    region = 0
    for run in np.split(active, np.flatnonzero(np.diff(active) > 12) + 1):
        _check(stop)
        for index, interval in enumerate(_analyse_run(wav, run, embed, stop)):
            if index:
                region += 1
            if interval.profile is not None:
                profiles[len(windows)] = interval.profile
            windows.append((interval, region))

    labels: dict[int, str] = {}
    if profiles:
        names = diarization._labels(list(profiles.values()), stop)
        labels = dict(zip(profiles, names, strict=True))
    turns = []
    for i, (interval, region) in enumerate(windows):
        _check(stop)
        indices = interval.indices
        for span in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            turns.append(
                _Turn(
                    int(span[0]) * 20,
                    int(span[-1] + 1) * 20,
                    labels.get(i, ""),
                    i,
                    interval.reason,
                    short=not interval.reason and len(indices) < 40,
                    local=i in labels and not labels[i],
                    region=region,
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
    if hits[0].region != hits[-1].region:
        return Voice("", active, "Возможна смена голоса.")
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
        if hits[0].local and stable:
            return Voice(
                "", active, "Неоднозначное сходство голосов.", local_speech=True
            )
        if hits[0].short and stable:
            return Voice(
                "", active, "Слишком мало речи для WeSpeaker.", short_speech=True
            )
        return Voice("", active, "Недостаточно устойчивой речи.")
    return Voice(hits[0].label, active, "")


# @requirement REQ-FACT-011
# @requirement REQ-ASR-013
def _word(word: Word, hits: list[_Turn], offset: int) -> VoicedWord:
    result = VoicedWord(**word, voice="", reason="Нет времени слова.")
    if "startMs" not in word or "endMs" not in word:
        return result
    start, end = word["startMs"] - offset, word["endMs"] - offset
    if start >= end:
        return result
    cursor = start
    label = ""
    result["reason"] = "Речь не покрывает всё слово."
    for turn in hits:
        if turn.end <= start or turn.start >= end:
            continue
        left = max(start, turn.start)
        if left < cursor:
            result["reason"] = "Наложение голосов."
            return result
        if label and label != turn.label:
            result["reason"] = "Смена голоса внутри слова."
            return result
        if left > cursor or not turn.label:
            return result
        label = turn.label
        cursor = min(end, turn.end)
    if cursor == end:
        result.update({"voice": label, "reason": ""})
    return result


# @requirement REQ-FACT-011
def voices(
    path: Path,
    offset_ms: int,
    segments: list[Segment],
    model: str,
    stop: Event,
    advance: Callable[[], None],
    alignment: Alignment | None = None,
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
    aligned = alignment["segments"] if alignment and model == "community" else None
    if aligned is not None and len(aligned) != len(segments):
        raise ValueError("Выравнивание не соответствует расшифровке.")
    for index, (start, end) in enumerate(bounds):
        _check(stop)
        hits = []
        for i in range(bisect_right(ends, start), len(turns)):
            turn = turns[i]
            if turn.start >= end:
                break
            if turn.end > start:
                hits.append(turn)
        group = _match(start, end, hits)
        if aligned is not None:
            row = aligned[index]
            segment = segments[index]
            # CTC пропускает отдельные знаки, сохраняя исходные индексы слов.
            expected = _words(segment["text"])
            if row["segmentId"] != segment["segmentId"] or [
                (w["index"], w["raw"]) for w in row["words"]
            ] != [(w["index"], w["raw"]) for w in expected]:
                raise ValueError("Слова не соответствуют исходной фразе.")
            words = tuple(_word(w, hits, offset_ms) for w in row["words"])
            # Не усиливаем решение по фразе. При полном пропуске CTC
            # оставляем прежнюю проверку фразы, но не наследуем её метку.
            if (
                group.label
                and any("startMs" in w for w in words)
                and any(w["voice"] != group.label for w in words)
            ):
                group = replace(group, label="", reason="Не все слова покрыты речью.")
            group = replace(group, words=words)
        result.append(group)
        advance()
    _check(stop)
    return result
