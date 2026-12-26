"""Локальное распознавание PNG через Windows PowerShell и WinRT."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from backend.generation.dialogue import _check

# Один процесс на всю выборку. Пути и содержимое кадров не попадают в код.
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.FileAccessMode, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Resolve-Operation($operation, [Type]$type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    return $task.GetAwaiter().GetResult()
}
foreach ($tag in 'ru', 'en-US') {
    $language = [Windows.Globalization.Language]::new($tag)
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
    if ($engine) { break }
}
if (!$engine) { exit 2 }
foreach ($path in [IO.Directory]::GetFiles($env:RECAP_OCR_DIR, '*.png')) {
    $file = Resolve-Operation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
    $stream = Resolve-Operation ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    try {
        $decoder = Resolve-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Resolve-Operation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        try {
            $result = Resolve-Operation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            [IO.File]::WriteAllText($path + '.txt', $result.Text)
        } finally { $bitmap.Dispose() }
    } finally { $stream.Dispose() }
}
"""


# @requirement REQ-FACT-005
def recognize(images: list[bytes], stop: Event) -> list[str]:
    _check(stop)
    if os.name != "nt":
        raise OSError("Локальное распознавание требует Windows OCR.")
    shell = (
        Path(os.environ["SystemRoot"])
        / "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    with TemporaryDirectory() as directory:
        paths = [Path(directory, f"{i}.png") for i in range(len(images))]
        for path, image in zip(paths, images, strict=True):
            path.write_bytes(image)
        _check(stop)
        with subprocess.Popen(
            [str(shell), "-NoProfile", "-NonInteractive", "-Command", _SCRIPT],
            env={**os.environ, "RECAP_OCR_DIR": directory},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            _wait(process, stop)
        return [p.with_suffix(".png.txt").read_text(encoding="utf-8") for p in paths]


def _wait(process: subprocess.Popen[bytes], stop: Event) -> None:
    deadline = monotonic() + 30
    try:
        while process.poll() is None:
            _check(stop)
            if monotonic() >= deadline:
                raise TimeoutError("Windows OCR не ответил за 30 секунд.")
            stop.wait(0.1)
        _check(stop)
        if process.returncode == 2:
            raise OSError(
                "В Windows OCR нет русского или английского языкового пакета."
            )
        if process.returncode:
            raise OSError(
                f"Ошибка запуска или обработки Windows OCR ({process.returncode})."
            )
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
