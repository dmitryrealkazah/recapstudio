"""Локальный Community-1. Этот файл также запускается в отдельном Python."""

import hashlib
import json
import os
import subprocess
import sys
import wave
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

# pyannote/speaker-diarization-community-1, HF metadata
# 3533c8cf8e369892e6b79ff1bf80f7b0286a54ee: Git blob и четыре объекта LFS.
_FILES = {
    "config.yaml": (444, "4022db43960736338378fdb6b5a85cfdae198910"),
    "embedding/pytorch_model.bin": (
        26646242,
        "6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929",
    ),
    "segmentation/pytorch_model.bin": (
        5906507,
        "7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e",
    ),
    "plda/plda.npz": (
        133852,
        "9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255",
    ),
    "plda/xvec_transform.npz": (
        134376,
        "325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f",
    ),
}


def _snapshot(root: Path, target: Path, stop: Event) -> None:
    # Не передаём загрузчику каталог пользователя: читаем только известные
    # файлы, загружаем ровно те байты, для которых проверили хэши.
    for name, (size, expected) in _FILES.items():
        if stop.is_set():
            raise InterruptedError("Разметка Community-1 остановлена.")
        source = root / name
        if not source.is_file() or source.stat().st_size != size:
            raise ValueError(f"Нет полного файла Community-1: {name}")
        data = source.read_bytes()
        if name == "config.yaml":
            digest = hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest()
        else:
            digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise ValueError(f"Не совпадает хэш Community-1: {name}")
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


# @requirement REQ-FACT-011
def _infer(root: Path, audio: Path, result: Path) -> None:
    torch = import_module("torch")
    torch.set_num_threads(2)
    pipeline = import_module("pyannote.audio").Pipeline.from_pretrained(root)
    pipeline.to(torch.device("cpu"))
    with wave.open(str(audio), "rb") as wav:
        pcm = bytearray(wav.readframes(wav.getnframes()))
    waveform = torch.frombuffer(pcm, dtype=torch.int16).float().div_(32768)
    del pcm
    output = pipeline({"waveform": waveform.unsqueeze(0), "sample_rate": 16000})
    # exclusive_speaker_diarization теряет одновременную речь.
    rows = [
        (round(span.start * 1000), round(span.end * 1000), str(label))
        for span, _, label in output.speaker_diarization.itertracks(yield_label=True)
    ]
    result.write_text(json.dumps(rows), encoding="utf-8")


def intervals(path: Path, stop: Event) -> list[tuple[int, int, str]]:
    root = Path(os.getenv("RECAP_PYANNOTE", ""))
    python = Path(os.getenv("RECAP_PYANNOTE_PYTHON", sys.executable))
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Укажите абсолютный путь к Community-1 в RECAP_PYANNOTE.")
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Укажите абсолютный путь к Python в RECAP_PYANNOTE_PYTHON.")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        PYANNOTE_METRICS_ENABLED="0",
        CUDA_VISIBLE_DEVICES="",
    )
    with TemporaryDirectory() as tmp:
        model = Path(tmp) / "model"
        result = Path(tmp) / "intervals.json"
        _snapshot(root, model, stop)
        args: list[str | Path] = [
            python,
            "-I",
            Path(__file__).resolve(),
            model,
            path.resolve(),
            result,
        ]
        if stop.is_set():
            raise InterruptedError("Разметка Community-1 остановлена.")
        with subprocess.Popen(
            args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL
        ) as process:
            while process.poll() is None:
                if stop.wait(0.1):
                    process.kill()
                    raise InterruptedError("Разметка Community-1 остановлена.")
            if process.returncode:
                raise ValueError(
                    "Ошибка Community-1. Проверьте pyannote.audio 4 и RECAP_PYANNOTE_PYTHON."
                )
        return [
            (start, end, label)
            for start, end, label in json.loads(result.read_text(encoding="utf-8"))
        ]


if __name__ == "__main__":
    _infer(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
