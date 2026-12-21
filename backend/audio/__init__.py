"""Подготовка озвучки из уже сопоставленных записей."""

import os
import subprocess
import wave
from collections.abc import Sequence
from pathlib import Path
from sys import platform
from tempfile import NamedTemporaryFile

from backend.contracts import Phrase, VoiceInterval, VoiceTrack

_RATE = 48_000
_WIDTH = 2


class RecordingError(Exception):
    def __init__(self, phrase_id: str, reason: str) -> None:
        self.phrase_id = phrase_id
        super().__init__(f"Реплика {phrase_id}: {reason}")


# @requirement REQ-AUD-001
# @requirement REQ-AUD-002
def _decode(phrase: Phrase) -> bytes:
    source = phrase.recording
    fmt = source.suffix.lower().removeprefix(".")
    if fmt not in ("wav", "mp3"):
        raise RecordingError(phrase.phrase_id, "ожидается WAV или MP3")

    try:
        result = subprocess.run(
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
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise RecordingError(
            phrase.phrase_id, f"не удалось запустить FFmpeg: {exc}"
        ) from exc
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise RecordingError(
            phrase.phrase_id, f"не удалось декодировать {source}: {detail}"
        )
    if not result.stdout or len(result.stdout) % _WIDTH:
        raise RecordingError(phrase.phrase_id, "пустой или неполный PCM")
    return result.stdout


# @requirement REQ-AUD-003
def prepare_voice(phrases: Sequence[Phrase], destination: Path) -> VoiceTrack:
    """Записать новый WAV в существующий каталог, не заменяя прежний результат."""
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
                    track.writeframesraw(_decode(phrase))
                    intervals.append(
                        VoiceInterval(phrase.phrase_id, start, track.tell())
                    )

        # На Windows rename не заменяет занятое имя и работает на exFAT.
        # На POSIX такую защиту даёт link, а не rename.
        if platform == "win32":
            os.rename(temp.name, destination)
            pending = None
        else:
            os.link(temp.name, destination)
    finally:
        if pending is not None:
            os.unlink(pending)
    return VoiceTrack(destination, _RATE, tuple(intervals))
