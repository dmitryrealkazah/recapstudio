"""Синтетические материалы и фиксированные ответы для T27, не путь сборки."""

import csv
import hashlib
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from backend.contracts import (
    AnalysisSettings,
    Candidate,
    Clip,
    EditPlan,
    Frames,
    Image,
    Issue,
    Match,
    ModelVersion,
    Phrase,
    PhraseInterval,
    Placement,
    Project,
    Selection,
    VoiceInterval,
    VoiceTrack,
)

RATE = 48_000
FPS = Fraction(25)
WIDTH, HEIGHT = 320, 180
VOICE = (
    VoiceInterval("001", 0, 48768),
    VoiceInterval("002", 48768, 97536),
    VoiceInterval("003", 97536, 145536),
    VoiceInterval("004", 145536, 192384),
)
PLACEMENTS = (
    Placement("001", "B1", "blue", Frames(50, 75), Frames(0, 25)),
    Placement("002", "B2", "blue", Frames(75, 101), Frames(25, 51)),
    Placement("003", "R1", "red", Frames(0, 15), Frames(51, 66)),
    Placement("004", "R2", "red", Frames(15, 40), Frames(76, 101)),
)
GAP = Issue("gap", "003", Frames(66, 76), "Конфликт за кадры с репликой 004")
CLIPS = (
    Clip("c1", Frames(50, 101), Frames(0, 51), PLACEMENTS[:2]),
    Clip("c2", Frames(0, 15), Frames(51, 66), PLACEMENTS[2:3]),
    Clip("c3", Frames(15, 40), Frames(76, 101), PLACEMENTS[3:]),
)
PHRASE_INTERVALS = (
    PhraseInterval("001", 0, 25),
    PhraseInterval("002", 25, 51),
    PhraseInterval("003", 51, 76),
    PhraseInterval("004", 76, 101),
)


@dataclass(frozen=True)
class Example:
    project: Project
    phrases: tuple[Phrase, ...]
    candidates: dict[str, tuple[Candidate, ...]]
    selections: dict[str, Selection]
    expected: EditPlan


# Растровые цифры 3×5 не требуют системного шрифта и фильтра drawtext.
DIGITS = (
    "111101101101111",
    "010110010010111",
    "111001111100111",
    "111001111001111",
    "101101111001001",
    "111100111001111",
    "111100111101111",
    "111001010010010",
    "111101111101111",
    "111101111001111",
)


def frame_rgb(frame: int) -> bytes:
    color = b"\xb0\x20\x20" if frame < 40 else b"\x10\x30\xa0"
    pixels = bytearray(color * WIDTH * HEIGHT)
    for column, digit in enumerate(f"{frame:03}"):
        for cell, bit in enumerate(DIGITS[int(digit)]):
            if bit == "1":
                x = 50 + column * 80 + cell % 3 * 20
                y = 40 + cell // 3 * 20
                for row in range(y, y + 20):
                    start = (row * WIDTH + x) * 3
                    pixels[start : start + 60] = b"\xff" * 60
    return bytes(pixels)


def ffmpeg(*args: str, data: bytes = b"") -> bytes:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-n", *args],
        input=data,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def materials(project: Project, phrases: tuple[Phrase, ...], reference: Path) -> None:
    ffmpeg(
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(project.film),
        data=b"".join(frame_rgb(i) for i in range(125)),
    )
    with project.csv.open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter=";")
        writer.writerow(("id", "time", "text"))
        for phrase in phrases:
            time = f"00:00:{phrase.anchor_ms / 1000:06.3f}"
            writer.writerow((phrase.phrase_id, time, phrase.text))

    with wave.open(str(reference), "wb") as track:
        track.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for phrase, interval in zip(phrases, VOICE, strict=True):
            frequency = 330 + 110 * int(phrase.phrase_id)
            samples = interval.end_sample - interval.start_sample
            codec = "libmp3lame" if phrase.recording.suffix == ".mp3" else "pcm_s16le"
            ffmpeg(
                "-f",
                "lavfi",
                "-i",
                f"sine=f={frequency}:r={RATE}",
                "-af",
                f"atrim=end_sample={samples}",
                "-c:a",
                codec,
                str(phrase.recording),
            )
            pcm = ffmpeg("-i", str(phrase.recording), "-f", "s16le", "pipe:1")
            if len(pcm) != samples * 2:
                raise ValueError(f"Неожиданная длина записи {phrase.recording}")
            track.writeframes(pcm)


def describe(root: Path) -> Example:
    """Эталон для проверок монтажа в памяти, без запуска медиапрограмм."""
    project = Project(
        root / "film.mkv",
        root / "recap.csv",
        root / "voice",
        2,
        AnalysisSettings(
            ModelVersion("synthetic", "1"), 320, "fixed", 2, 4, 8192, 1536, 0.0, 1.0, 42
        ),
    )
    phrases = (
        Phrase("001", 2, "Синий фон; число 060.", 2400, project.voice_dir / "001.wav"),
        Phrase("002", 3, "Счёт дошёл до 090.", 3600, project.voice_dir / "002.mp3"),
        Phrase("003", 4, "На красном фоне 005.", 200, project.voice_dir / "003.wav"),
        Phrase("004", 5, "От 015 до 039.", 1000, project.voice_dir / "004.mp3"),
    )
    reference = root / "reference.wav"
    expected = EditPlan(
        FPS, project.film, VoiceTrack(reference, RATE, VOICE), CLIPS, (GAP,)
    )
    candidates: dict[str, tuple[Candidate, ...]] = {}
    selections = {}
    for phrase, placement, available, core in zip(
        phrases,
        PLACEMENTS,
        (Frames(40, 110), Frames(40, 125), Frames(0, 40), Frames(0, 40)),
        (Frames(59, 61), Frames(89, 91), Frames(4, 6), Frames(15, 40)),
        strict=True,
    ):
        cid = placement.candidate_id
        images = tuple(
            Image(f"{cid}-{i}", i, hashlib.sha256(frame_rgb(i)).hexdigest())
            for i in (core.start, core.end - 1)
        )
        candidates[phrase.phrase_id] = (
            Candidate(cid, placement.shot_id, available, images),
        )
        match = Match(cid, core, "direct", "irrelevant", phrase.text)
        selections[phrase.phrase_id] = Selection((match,), ())
    return Example(project, phrases, candidates, selections, expected)


def generate(parent: Path | None = None) -> Example:
    root = Path(tempfile.mkdtemp(prefix="recap-test-", dir=parent)).resolve()
    example = describe(root)
    example.project.voice_dir.mkdir()
    materials(example.project, example.phrases, example.expected.voice.wav)
    return example


if __name__ == "__main__":
    print(generate().project.film.parent)
