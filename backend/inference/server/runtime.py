import os
import re
import subprocess
from pathlib import Path
from threading import Event
from typing import BinaryIO

from backend import models
from backend.contracts import AnalysisSettings

HOST = "127.0.0.1"


class ServerError(Exception):
    pass


class Cancelled(ServerError):
    pass


class ContextOverflow(ServerError):
    pass


class OutOfVRAM(ServerError):
    pass


# @requirement REQ-MDL-008
def memory_error() -> OutOfVRAM:
    return OutOfVRAM(
        "Qwen: недостаточно видеопамяти (VRAM). Уменьшите контекст, число "
        "или разрешение изображений либо выберите меньшую модель."
    )


# b13604: M.ss.mmm.uuu E <функция>: ... . Без уровня допускаем только
# собственную диагностику CUDA, не произвольную строку из промпта.
_CUDA_LOG = re.compile(
    r"^(?:\d+\.\d{2}\.\d{3}\.\d{3}\s+)?"
    r"(?:E\s+|ggml_(?:backend_)?cuda\w*:|CUDA error:|cudaMalloc(?:Async)? failed:)"
)


def allocation_failed(text: str) -> bool:
    return bool(
        re.match(
            r"^(?:\d+\.\d{2}\.\d{3}\.\d{3}\s+)?(?:E\s+)?"
            r"(?:ggml_(?:backend_)?cuda\w*:\s+(?:allocating [\d.]+ MiB on device \d+:\s+)?)?"
            r"(?:CUDA(?: error)?:?\s+out of memory|CUDA_ERROR_OUT_OF_MEMORY|"
            r"cudaErrorMemoryAllocation|cudaMalloc(?:Async)? failed: out of memory|"
            r"failed to allocate [\d.]+ (?:MiB|bytes) on (?:CUDA\d|GPU)|"
            r"out of (?:device|gpu|video) memory|insufficient VRAM)\b",
            text.strip(),
            re.IGNORECASE,
        )
    )


# @requirement REQ-RUN-001
def command(settings: AnalysisSettings, alias: str) -> list[str]:
    exe = Path(os.getenv("RECAP_LLAMA_SERVER", ""))
    if not exe.is_absolute() or not exe.is_file():
        raise ServerError(
            "Запуск Qwen: укажите абсолютный путь к llama-server в RECAP_LLAMA_SERVER."
        )
    try:
        language, projector = models.verified_paths(settings.model)
    except models.ModelError as error:
        raise ServerError(f"Проверка весов Qwen: {error}") from None
    return [
        str(exe),
        "-m",
        str(language),
        "--mmproj",
        str(projector),
        "--alias",
        alias,
        "--host",
        HOST,
        "--port",
        "0",
        "--offline",
        "--no-ui",
        "--log-colors",
        "off",
        "--log-verbosity",
        "4",
        "--device",
        "CUDA0",
        "--parallel",
        "1",
        "--ctx-size",
        str(settings.context_tokens),
        "--no-context-shift",
        "--fit",
        "off",
        "--n-gpu-layers",
        "all",
        "--mmproj-offload",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
    ]


def launch(args: list[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith("LLAMA_ARG_")
        },
    )


class Diagnostics:
    """Читаем канал до EOF, не сохраняем лог с содержимым запросов."""

    def __init__(self) -> None:
        self.port = 0
        self.layers = False
        self.projector = False
        self.kv = False
        self.cpu = False
        self.oom = Event()
        self.started = Event()

    def read(self, stream: BinaryIO) -> None:
        with stream:
            while line := stream.readline(65536):
                text = line.decode(errors="replace")
                if _CUDA_LOG.match(text) and allocation_failed(text):
                    self.oom.set()
                if self.started.is_set():
                    continue
                listener = re.search(
                    r"listening on http://(?:localhost|127\.0\.0\.1):(\d{1,5})\s", text
                )
                if listener and not self.port and 0 < int(listener[1]) <= 65535:
                    self.port = int(listener[1])
                if match := re.search(r"offloaded (\d+)/(\d+) layers to GPU", text):
                    self.layers = match[1] == match[2] and match[1] != "0"
                    self.cpu |= not self.layers
                if "mtmd_backends: using " in text:
                    self.projector = "using CUDA0 backend" in text
                    self.cpu |= not self.projector
                if "KV buffer size =" in text:
                    self.kv = "CUDA0 KV buffer size =" in text
                    self.cpu |= not self.kv

    # @requirement REQ-MDL-006
    def check_gpu(self) -> None:
        self.started.set()
        if self.cpu or not (self.layers and self.projector and self.kv):
            raise ServerError(
                "Запуск Qwen: не подтверждено размещение всех слоёв, "
                "KV и mmproj на CUDA0. Проверьте драйвер и сборку CUDA."
            )
