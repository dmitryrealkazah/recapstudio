"""GigaAM-v4 RNNT. Один запуск в отдельном процессе T32."""

import hashlib
import os
import sys
from importlib import import_module
from importlib.abc import InspectLoader
from pathlib import Path
from threading import Event
from types import ModuleType

from backend.contracts.generation import AudioSource, RawSegment, SpeechProgress
from backend.models.speech_catalog import GIGAAM

# @requirement REQ-ASR-009
SETTINGS: str = (
    f"{GIGAAM.model.bundle_id}@{GIGAAM.model.revision}:v1:"
    "longform:ru:e2e:cuda:fp32:batch=4:vad=bundled-defaults"
)


def _check(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Распознавание GigaAM остановлено.")


# @requirement REQ-ASR-004
def _verified_code(paths: tuple[Path, ...], stop: Event) -> bytes:
    if len(paths) != len(GIGAAM.files):
        raise ValueError("Неполный комплект GigaAM.")
    directory = paths[0].parent
    source = b""
    for path, file in zip(paths, GIGAAM.files, strict=True):
        _check(stop)
        if (
            path != directory / file.filename
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != file.size_bytes
        ):
            raise ValueError(f"Отсутствует или повреждён файл GigaAM: {file.filename}")
        digest = hashlib.sha256()
        if file.filename == "modeling_gigaam.py":
            source = path.read_bytes()
            digest.update(source)
        else:
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    _check(stop)
                    digest.update(block)
        if digest.hexdigest() != file.sha256:
            raise ValueError(f"Не совпадает SHA-256 GigaAM: {file.filename}")
    if set(directory.iterdir()) - set(paths) - {directory / ".verified"}:
        raise ValueError("Посторонние файлы в каталоге GigaAM.")
    return source


class _VerifiedLoader(InspectLoader):
    """Загружает только проверенный снимок исходника, без поиска .py или .pyc."""

    def __init__(self, source: bytes) -> None:
        self.source = source

    def get_source(self, fullname: str) -> str:
        return self.source.decode("utf-8")


# @requirement REQ-GEN-002
# @requirement REQ-ASR-008
def _recognize(
    audio: AudioSource, directory: Path, source: bytes, stop: Event
) -> tuple[RawSegment, ...]:
    # До первого импорта HF в дочернем процессе, включая импорт из кода модели.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    torch = import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("Для GigaAM требуется доступная CUDA в PyTorch.")
    _check(stop)
    # dataclasses нужен sys.modules. Не добавляем каталог в sys.path, не читаем
    # .pyc и не открываем исходник повторно после проверки SHA.
    module = ModuleType("_recap_gigaam_v4")
    module.__file__ = str(directory / "modeling_gigaam.py")
    sys.modules[module.__name__] = module
    try:
        _VerifiedLoader(source).exec_module(module)
        _check(stop)
        model = module.GigaAMModel.from_pretrained(
            str(directory),
            local_files_only=True,
            use_safetensors=True,
            device="cuda",
        ).eval()
        _check(stop)

        # Штатный load_audio запускает ffmpeg. У T30 уже готов моно WAV.
        def read_wav(path: str) -> object:
            samples, rate = module.sf.read(path, dtype="float32")
            if rate != 16000 or samples.ndim != 1:
                raise ValueError("Для GigaAM нужен моно WAV 16000 Гц.")
            _check(stop)
            return torch.from_numpy(samples)

        vars(module)["load_audio"] = read_wav
        with model.model.encoder.register_forward_pre_hook(lambda *_: _check(stop)):
            result = model.transcribe_longform(
                str(audio.path), language="ru", fr_batch_size=4, fr_num_workers=0
            )
        _check(stop)
        # @requirement REQ-GEN-003
        # Обе головы описывают одну речь. Границы e2e уже от начала WAV.
        return tuple(
            RawSegment(round(item.start * 1000), round(item.end * 1000), text)
            for item in result["e2e"].segments
            if (text := item.text.strip())
        )
    finally:
        del sys.modules[module.__name__]


def transcribe(
    audio: AudioSource, paths: tuple[Path, ...], stop: Event, progress: SpeechProgress
) -> tuple[RawSegment, ...]:
    _check(stop)
    progress(0, audio.duration_ms)
    try:
        source = _verified_code(paths, stop)
        segments = _recognize(audio, paths[0].parent, source, stop)
    except InterruptedError:
        raise
    except Exception as exc:
        _check(stop)
        raise RuntimeError(f"Ошибка распознавания GigaAM: {exc}") from exc
    _check(stop)
    progress(audio.duration_ms, audio.duration_ms)
    _check(stop)
    return segments
