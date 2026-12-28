"""Прямой CTC T119: один путь для всей фразы, без декодирования новой речи."""

import json
import os
import re
import subprocess
import sys
import unicodedata
import wave
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np
from numpy.typing import NDArray

from backend.contracts.generation import (
    AlignedSegment,
    AudioSource,
    Segment,
    SpeechProgress,
    Word,
)

SETTINGS = "direct-ctc-v1:ru-cardinal-0-9999:phrase:pcm16-mono-16k:cuda:fp32"
type Emissions = Callable[[bytes], NDArray[np.float32]]


def _cardinal(n: int) -> str:
    small = [
        "ноль",
        "один",
        "два",
        "три",
        "четыре",
        "пять",
        "шесть",
        "семь",
        "восемь",
        "девять",
        "десять",
        "одиннадцать",
        "двенадцать",
        "тринадцать",
        "четырнадцать",
        "пятнадцать",
        "шестнадцать",
        "семнадцать",
        "восемнадцать",
        "девятнадцать",
    ]
    if n < 20:
        return small[n]
    if n < 100:
        k, n = divmod(n, 10)
        first = [
            "_",
            "_",
            "двадцать",
            "тридцать",
            "сорок",
            "пятьдесят",
            "шестьдесят",
            "семьдесят",
            "восемьдесят",
            "девяносто",
        ][k]
    elif n < 1000:
        k, n = divmod(n, 100)
        first = [
            "_",
            "сто",
            "двести",
            "триста",
            "четыреста",
            "пятьсот",
            "шестьсот",
            "семьсот",
            "восемьсот",
            "девятьсот",
        ][k]
    else:
        k, n = divmod(n, 1000)
        first = {1: "одна", 2: "две"}.get(k, small[k])
        first += " тысяча" if k == 1 else " тысячи" if k <= 4 else " тысяч"
    return first + (" " + _cardinal(n) if n else "")


# @requirement REQ-ASR-013
def _words(text: str) -> list[Word]:
    result: list[Word] = []
    for index, raw in enumerate(text.split()):
        value = (
            unicodedata.normalize("NFC", raw).strip(",.?!").lower().replace("‑", "-")
        )
        if not value:
            continue
        if re.fullmatch("0|[1-9][0-9]{0,3}", value):
            value = _cardinal(int(value))
        valid = re.fullmatch("[а-яё]+(?:[- ][а-яё]+)*", value)
        result.append(Word(index=index, raw=raw, normalized=value if valid else None))
    return result


def _ctc(lp: NDArray[np.float32], target: list[int]) -> list[tuple[int, int]] | None:
    states = np.zeros(2 * len(target) + 1, dtype=int)
    states[1::2] = target
    # Между одинаковыми соседними метками blank (0) обязателен.
    skip = np.zeros_like(states, dtype=bool)
    skip[2:] = (states[2:] != 0) & (states[2:] != states[:-2])
    back = np.empty((len(lp), len(states)), dtype=np.int8)
    scores = np.full((3, len(states)), -np.inf)
    scores[0, 0] = 0
    for t, frame in enumerate(lp):
        scores[1, 1:] = scores[0, :-1]
        scores[2, 2:] = scores[0, :-2]
        scores[2, ~skip] = -np.inf
        back[t] = scores.argmax(axis=0)
        scores[0] = scores.max(axis=0) + frame[states]
    j = len(states) - 2 + int(scores[0, -2:].argmax())
    if not np.isfinite(scores[0, j]):
        return None
    path = np.empty(len(lp), dtype=int)
    for t in reversed(range(len(lp))):
        path[t] = j
        j -= int(back[t, j])
    return [
        (int(path.searchsorted(k)), int(path.searchsorted(k + 1)))
        for k in range(1, len(states), 2)
    ]


# @requirement REQ-ASR-013
# @requirement REQ-FACT-011
def _phrase(
    wav: wave.Wave_read,
    offset: int,
    segment: Segment,
    vocab: dict[str, int],
    emit: Emissions,
) -> AlignedSegment:
    words = _words(segment["text"])
    result = AlignedSegment(segmentId=segment["segmentId"], words=words)

    def miss(reason: str) -> AlignedSegment:
        result["reason"] = reason
        return result

    if not words:
        return miss("empty")
    normalized = [word["normalized"] or "" for word in words]
    if not all(normalized):
        return miss("unsupported-word")
    start = segment["startMs"]
    a, b = start - offset, segment["endMs"] - offset
    if not 0 <= a < b or b * 16 > wav.getnframes():
        return miss("outside")
    samples = (b - a) * 16
    if samples < 400:
        return miss("short")
    frames = (samples - 400) // 320 + 1
    target = [vocab[c] for c in " ".join(normalized).replace(" ", "|")]
    if len(target) > frames:
        return miss("too-fast")
    wav.setpos(a * 16)
    raw = wav.readframes(samples)
    if len(raw) != samples * 2:
        raise ValueError("Оборван WAV выравнивания")
    lp = emit(raw)
    if lp.shape != (frames, len(vocab)) or not np.isfinite(lp).all():
        raise ValueError("Некорректный выход Wav2Vec2")
    spans = _ctc(lp, target)
    if spans is None:
        return miss("no-ctc-path")
    k = 0
    for word, text in zip(words, normalized, strict=True):
        word["startMs"] = start + round(spans[k][0] * (b - a) / frames)
        k += len(text)
        word["endMs"] = start + round(spans[k - 1][1] * (b - a) / frames)
        k += 1
    return result


# @requirement REQ-GEN-002
def _load(directory: Path) -> tuple[dict[str, int], Emissions]:
    try:
        torch = import_module("torch")
        transformers = import_module("transformers")
    except ImportError as exc:
        raise RuntimeError(
            "Для выравнивания выполните uv sync --locked --extra speech"
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Для выравнивания нужна CUDA")
    processor = transformers.Wav2Vec2Processor.from_pretrained(
        directory, local_files_only=True
    )
    model = (
        transformers.Wav2Vec2ForCTC.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        )
        .eval()
        .cuda()
    )
    vocab: dict[str, int] = json.loads((directory / "vocab.json").read_bytes())
    if (
        processor.tokenizer.get_vocab() != vocab
        or len(vocab) != 39
        or model.config.vocab_size != 39
        or vocab["<pad>"] != 0
        or model.config.pad_token_id != 0
    ):
        raise ValueError("Несовместимый словарь Wav2Vec2")

    def emit(raw: bytes) -> NDArray[np.float32]:
        samples = np.frombuffer(raw, "<i2").astype("float32") / 32768
        x = processor.feature_extractor(
            samples, sampling_rate=16000, return_tensors="pt"
        ).input_values
        with torch.inference_mode():
            lp: NDArray[np.float32] = (
                model(x.cuda()).logits.log_softmax(-1)[0].cpu().numpy()
            )
        return lp

    return vocab, emit


def _main(root: Path, directory: Path, audio: str, offset: int) -> None:
    try:
        segments: list[Segment] = json.loads((root / "input").read_bytes())
        vocab, emit = _load(directory)
        with wave.open(audio, "rb") as wav, (root / "output").open("ab") as out:
            if wav.getparams()[:3] != (1, 2, 16000):
                raise ValueError("Нужен моно WAV PCM16 16000 Гц")
            for segment in segments:
                row = _phrase(wav, offset, segment, vocab, emit)
                out.write(json.dumps(row).encode() + b"\n")
                out.flush()
    except Exception as exc:
        (root / "error").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise


# @requirement REQ-GEN-015
def align(
    audio: AudioSource,
    segments: list[Segment],
    directory: Path,
    stop: Event,
    progress: SpeechProgress,
) -> list[AlignedSegment]:
    # Отмена должна прерывать и загрузку весов, и нативный вызов CUDA.
    with TemporaryDirectory(prefix="recap-ctc-") as tmp:
        root = Path(tmp)
        (root / "input").write_bytes(json.dumps(segments).encode())
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        executable = sys.executable
        if sys.platform == "win32":
            executable = getattr(sys, "_base_executable", sys.executable)
            env["__PYVENV_LAUNCHER__"] = sys.executable
        command = [
            executable,
            "-m",
            "backend.generation.alignment",
            tmp,
            str(directory),
            str(audio.path),
            str(audio.offset_ms),
        ]
        rows: list[AlignedSegment] = []
        with (
            (root / "output").open("w+b") as output,
            subprocess.Popen(
                command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL
            ) as process,
        ):
            try:
                while True:
                    finished = process.poll() is not None
                    while not stop.is_set():
                        position = output.tell()
                        line = output.readline()
                        if not line.endswith(b"\n"):
                            output.seek(position)
                            break
                        segment = segments[len(rows)]
                        row: AlignedSegment = json.loads(line)
                        if row["segmentId"] != segment["segmentId"]:
                            raise ValueError("Нарушен порядок фраз выравнивания")
                        rows.append(row)
                        done = segment["endMs"] - audio.offset_ms
                        progress(
                            max(0, min(done, audio.duration_ms)), audio.duration_ms
                        )
                    if stop.is_set():
                        raise InterruptedError("Выравнивание остановлено")
                    if finished:
                        break
                    stop.wait(0.1)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if (root / "error").exists():
            raise RuntimeError((root / "error").read_text(encoding="utf-8"))
        if process.returncode or len(rows) != len(segments):
            raise RuntimeError(f"Выравнивание не завершено, код {process.returncode}")
        return rows


if __name__ == "__main__":
    _main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
