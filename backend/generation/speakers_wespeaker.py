"""Локальное сравнение голосов WeSpeaker ResNet34-LM."""

from collections.abc import Callable
from importlib import import_module
from threading import Event

import numpy as np

from backend import models
from backend.generation.speakers_audio import Vector, Voice

# Экспериментальные границы косинусного сходства. В промежутке не
# присоединяем фразу к группе и не утверждаем, что это новый голос.
_MATCH = 0.55
_DISTINCT = 0.35


def _unknown(reason: str) -> Voice:
    return Voice("", frozenset(), reason)


def _check(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Сопоставление голосов остановлено.")


# @requirement REQ-FACT-006
def embedder(stop: Event, *, limited: bool) -> Callable[[Vector], Vector | None]:
    _check(stop)
    path = models.verified_comparison_path("wespeaker", stop)
    _check(stop)
    try:
        ort = import_module("onnxruntime")
        torch = import_module("torch")
        kaldi = import_module("torchaudio.compliance.kaldi")
    except (ImportError, OSError) as exc:
        raise ValueError("Для WeSpeaker нужны зависимости speech.") from exc
    _check(stop)
    options = {}
    if limited:
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        options["sess_options"] = settings
    session = ort.InferenceSession(
        str(path), providers=["CPUExecutionProvider"], **options
    )

    def embedding(pcm: Vector) -> Vector | None:
        _check(stop)
        # Амплитуда PCM16 уже в шкале Kaldi. На выводе нет случайного шума.
        bank = kaldi.fbank(
            torch.from_numpy(pcm.astype(np.float32)[None, :]),
            sample_frequency=16000,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            window_type="hamming",
            use_energy=False,
            dither=0.0,
        ).numpy()
        feats = bank - bank.mean(axis=0, keepdims=True)
        _check(stop)
        (output,) = session.run(["embs"], {"feats": feats[None, :, :]})
        _check(stop)
        if output.shape != (1, 256):
            raise ValueError("Неверная размерность признаков WeSpeaker.")
        vector = np.asarray(output[0], dtype=np.float64)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm < 1e-8:
            return None
        return vector / norm

    return embedding


# @requirement REQ-FACT-006
def classifier(stop: Event) -> Callable[[Vector, frozenset[int]], Voice]:
    embedding = embedder(stop, limited=False)
    centres: list[Vector] = []

    def candidate(vector: Vector) -> int | None:
        """Индекс существующей или следующей группы; None при сомнении."""
        scores = [float(vector @ centre) for centre in centres]
        close = [i for i, score in enumerate(scores) if score > _DISTINCT]
        if not close:
            return len(centres)
        if len(close) != 1 or scores[close[0]] < _MATCH:
            return None
        return close[0]

    def classify(samples: Vector, active: frozenset[int]) -> Voice:
        _check(stop)
        if samples.size < 12800 or len(active) < 20:
            return _unknown("Слишком короткий голосовой фрагмент для WeSpeaker.")
        # Сравниваем части длинной фразы до обновления групп: смена
        # говорящего возможна и без скачка основного тона.
        parts: list[Vector] = []
        group: int | None = None
        start = 0
        for chunk in np.array_split(samples, max(1, samples.size // 12800)):
            end = start + chunk.size
            windows = range((start + 319) // 320, (end + 319) // 320)
            start = end
            if sum(i * 20 in active for i in windows) < 12:
                return _unknown(
                    "В части фразы недостаточно чистого голосового сигнала."
                )
            vector = embedding(chunk)
            if vector is None:
                return _unknown("Не удалось получить устойчивые признаки голоса.")
            current = candidate(vector)
            if current is None:
                return _unknown(
                    "Неоднозначное сходство части фразы с группами голосов."
                )
            if (group is not None and current != group) or any(
                vector @ other < _MATCH for other in parts
            ):
                return _unknown("Возможна смена голоса или помехи внутри фразы.")
            group = current
            parts.append(vector)
        assert group is not None
        mean = np.mean(parts, axis=0)
        voice = mean / np.linalg.norm(mean)
        if len(parts) > 1 and candidate(voice) != group:
            return _unknown("Неоднозначное сходство с группами голосов.")
        if group == len(centres):
            centres.append(voice)
        return Voice(f"v{group + 1}", active, "")

    return classify
