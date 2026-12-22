"""Подготовка озвучки из уже сопоставленных записей."""

import os
import subprocess
import wave
from collections.abc import Sequence
from pathlib import Path
from sys import platform
from tempfile import NamedTemporaryFile
from threading import Event

from backend.contracts import Phrase, VoiceInterval, VoiceTrack

_RATE = 48_000
_WIDTH = 2


class RecordingError(Exception):
    def __init__(self, phrase_id: str, reason: str) -> None:
        self.phrase_id = phrase_id
        super().__init__(f"Реплика {phrase_id}: {reason}")


def _check(stop: Event | None) -> None:
    if stop is not None and stop.is_set():
        raise InterruptedError("Подготовка озвучки остановлена")


# @requirement REQ-RUN-005
def _run(command: list[str], stop: Event | None) -> subprocess.CompletedProcess[bytes]:
    if stop is None:
        return subprocess.run(command, capture_output=True, check=False)
    _check(stop)
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        try:
            while True:
                _check(stop)
                try:
                    pcm, errors = process.communicate(timeout=0.1)
                    return subprocess.CompletedProcess(
                        command, process.returncode, pcm, errors
                    )
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            process.kill()
            # На Windows communicate дожидается обоих потоков чтения каналов.
            process.communicate()
            raise


# @requirement REQ-AUD-001
# @requirement REQ-AUD-002
def _decode(phrase: Phrase, stop: Event | None = None) -> bytes:
    source = phrase.recording
    fmt = source.suffix.lower().removeprefix(".")
    if fmt not in ("wav", "mp3"):
        raise RecordingError(phrase.phrase_id, "ожидается WAV или MP3")

    try:
        result = _run(
            [
                os.environ.get("RECAP_FFMPEG", "ffmpeg"),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-f",
                fmt,
                "-i",
                str(source.absolute()),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(_RATE),
                "-f",
                "s16le",
                "pipe:1",
            ],
            stop,
        )
    except InterruptedError:
        raise
    except OSError as exc:
        raise RecordingError(
            phrase.phrase_id, f"не удалось запустить FFmpeg: {exc}"
        ) from exc
    _check(stop)
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise RecordingError(
            phrase.phrase_id, f"не удалось декодировать {source}: {detail}"
        )
    if not result.stdout or len(result.stdout) % _WIDTH:
        raise RecordingError(phrase.phrase_id, "пустой или неполный PCM")
    return result.stdout


# @requirement REQ-AUD-003
def prepare_voice(
    phrases: Sequence[Phrase], destination: Path, *, stop: Event | None = None
) -> VoiceTrack:
    """Записать новый WAV в существующий каталог, не заменяя прежний результат."""
    _check(stop)
    if not phrases:
        raise ValueError("Нет реплик для озвучки")
    if destination.exists():
        raise FileExistsError(destination)

    intervals: list[VoiceInterval] = []
    pending: str | None = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            pending = temp.name
            with wave.open(temp, "wb") as track:
                track.setparams((1, _WIDTH, _RATE, 0, "NONE", "not compressed"))
                for phrase in phrases:
                    # @requirement REQ-EDIT-001
                    start = track.tell()
                    track.writeframesraw(_decode(phrase, stop))
                    intervals.append(
                        VoiceInterval(phrase.phrase_id, start, track.tell())
                    )

        # На Windows rename не заменяет занятое имя и работает на exFAT.
        # На POSIX такую защиту даёт link, а не rename.
        _check(stop)
        if platform == "win32":
            os.rename(temp.name, destination)
            pending = None
        else:
            os.link(temp.name, destination)
    finally:
        if pending is not None:
            os.unlink(pending)
    return VoiceTrack(destination, _RATE, tuple(intervals))
