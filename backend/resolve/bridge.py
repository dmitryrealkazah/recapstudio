"""Изолированный процесс локального API Resolve. Только стандартная библиотека."""

import importlib
import json
import os
import sys
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import UUID


@contextmanager
def exclusive_transfer() -> Iterator[None]:
    """Блокировку держит сам процесс API, даже если его родитель завершится."""
    busy = "Уже выполняется передача в Resolve"
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = [
            wintypes.LPVOID,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        ]
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        # Единственный открытый дескриптор именованного объекта в сеансе.
        # Windows закроет его и при аварийном выходе нативной библиотеки.
        handle = kernel.CreateMutexW(None, False, r"Local\RecapStudio.Resolve.Transfer")
        error = ctypes.get_last_error()
        if not handle:
            raise ctypes.WinError(error)
        try:
            if error == 183:  # ERROR_ALREADY_EXISTS
                raise RuntimeError(busy)
            yield
        finally:
            kernel.CloseHandle(handle)
    else:
        import fcntl

        with Path(__file__).open("rb") as script:
            try:
                fcntl.flock(script, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(busy) from exc
            yield


@dataclass(frozen=True)
class Build:
    film: Path
    wav: Path | None
    captions: Path
    rate: float
    cuts: list[tuple[int, int, int]]
    cues: list[tuple[int, int, str]]
    duration: int


def frame(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Недопустимый номер кадра: {value!r}")
    return value


def timestamp(n: int, ratio: tuple[int, int]) -> str:
    num, den = ratio
    ms = (n * 1000 * den + num // 2) // num
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def read_build(folder: Path) -> Build:
    report = json.loads((folder / "report.json").read_bytes())
    if (
        report["mode"] != "subtitles"
        or report.get("drop_frame", False) is not False
        or report.get("start_timecode", "01:00:00:00") != "01:00:00:00"
        or report["build_id"] != folder.name
        or UUID(folder.name).hex != folder.name
    ):
        raise ValueError("Отчёт не соответствует версии с субтитрами")
    film = Path(report["film"])
    if not film.is_absolute() or film.suffix.lower() != ".mkv" or not film.is_file():
        raise ValueError(f"Недоступен исходный MKV: {film}")
    stat = film.stat()
    if (stat.st_size, stat.st_mtime_ns) != (
        report["film_size"],
        report["film_mtime_ns"],
    ):
        raise ValueError("Исходный MKV изменился после сборки")
    captions = folder / "captions.srt"
    data = captions.read_bytes()
    if not data or sha256(data).hexdigest() != report["srt_sha256"]:
        raise ValueError("Субтитры не соответствуют отчёту")
    fps = report["fps"]
    ratio = (frame(fps["numerator"]), frame(fps["denominator"]))
    if ratio not in ((25, 1), (24000, 1001)):
        raise ValueError("Нужна частота 25 или 23.976 NDF")
    rate = 25.0 if ratio == (25, 1) else 23.976
    duration = frame(report["duration_frames"])
    cues = []
    blocks = []
    cursor = 0
    for phrase in report["phrases"]:
        if frame(phrase["start_frame"]) != cursor or not phrase["cues"]:
            raise ValueError("Неверное начало или пустая реплика")
        for cue in phrase["cues"]:
            end, text = frame(cue["end_frame"]), cue["text"]
            if frame(cue["start_frame"]) != cursor or end <= cursor or not text.strip():
                raise ValueError("Неверные границы или текст субтитра")
            cues.append((cursor, end, text.replace("\n", "\u2028")))
            blocks.append(
                f"{len(cues)}\n{timestamp(cursor, ratio)} --> {timestamp(end, ratio)}\n{text}"
            )
            cursor = end
        if frame(phrase["end_frame"]) != cursor:
            raise ValueError("Неверный конец реплики")
    if not cues or cursor != duration:
        raise ValueError("Длительность субтитров не совпала с отчётом")
    if data.decode("utf-8-sig").replace("\r\n", "\n").rstrip("\n") != "\n\n".join(
        blocks
    ):
        raise ValueError("Текст или время SRT не соответствуют отчёту")

    cuts = []
    cursor = 0
    for clip in report["clips"]:
        src, dst = clip["source"], clip["timeline"]
        first, last = frame(src["start"]), frame(src["end"])
        start, end = frame(dst["start"]), frame(dst["end"])
        if not cursor <= start < end <= duration or last - first != end - start:
            raise ValueError("Неверные границы клипа")
        cuts.append((start, end, first))
        cursor = end

    wav = folder / "film.wav"
    track = report["audio_track"]
    if track is None:
        if wav.exists():
            raise ValueError("Лишний WAV в версии без звука")
        return Build(film, None, captions, rate, cuts, cues, duration)
    frame(track["index"])
    with wave.open(str(wav), "rb") as audio:
        samples = audio.getnframes()
        needed = max((first + end - start for start, end, first in cuts), default=0)
        if (
            audio.getparams()[:3] != (2, 2, 48000)
            or samples < needed * (1920 if rate == 25 else 2002)
            or wav.stat().st_size != 44 + samples * 4
        ):
            raise ValueError("Повреждён или слишком короток WAV фильма")
    return Build(film, wav, captions, rate, cuts, cues, duration)


def connect() -> Any:
    if sys.platform != "win32":
        raise RuntimeError("Для передачи нужен Resolve Studio на Windows")
    root = Path(os.environ["ProgramFiles"]) / "Blackmagic Design/DaVinci Resolve"
    sdk = (
        Path(os.environ["ProgramData"])
        / "Blackmagic Design/DaVinci Resolve/Support/Developer/Scripting/Modules"
    )
    sys.path.insert(0, str(sdk))
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", str(root / "fusionscript.dll"))
    library = Path(os.environ["RESOLVE_SCRIPT_LIB"])
    os.environ["PATH"] = str(library.parent) + os.pathsep + os.environ["PATH"]
    try:
        with os.add_dll_directory(str(library.parent)):
            resolve = importlib.import_module("DaVinciResolveScript").scriptapp(
                "Resolve"
            )
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Недоступен API Resolve Studio: {exc}") from exc
    if not resolve:
        raise RuntimeError("Запустите Resolve Studio и разрешите внешние скрипты Local")
    return resolve


def import_one(pool: Any, path: Path) -> Any:
    items = pool.ImportMedia([str(path)])
    if not items or len(items) != 1:
        raise RuntimeError(f"Ошибка импорта {path}")
    item = items[0]
    name = path.stem if path.suffix == ".srt" else path.name
    if item.GetName() != name or Path(item.GetClipProperty("File Path")) != path:
        raise RuntimeError(f"Resolve вернул другое медиа вместо {path}")
    return item


# @requirement REQ-OUT-002
def check_track(timeline: Any, kind: str, build: Build, path: Path | None) -> list[Any]:
    origin = timeline.GetStartFrame()
    items = sorted(
        timeline.GetItemListInTrack(kind, 1) or [], key=lambda i: i.GetStart()
    )
    actual = [
        (
            i.GetStart() - origin,
            i.GetEnd() - origin,
            i.GetLeftOffset(),
            Path(i.GetMediaPoolItem().GetClipProperty("File Path")),
        )
        for i in items
    ]
    expected = [(*cut, path) for cut in build.cuts] if path else []
    if actual != expected:
        raise RuntimeError(f"Не совпали интервалы или медиа дорожки {kind} 1")
    return items


# @requirement REQ-OUT-001
def populate(
    manager: Any, project_id: str, pool: Any, timeline: Any, build: Build
) -> None:
    origin = round(build.rate) * 3600
    if timeline.GetStartTimecode() != "01:00:00:00" and not timeline.SetStartTimecode(
        "01:00:00:00"
    ):
        raise RuntimeError("Не удалось задать старт 01:00:00:00")
    if (
        timeline.GetStartFrame() != origin
        or timeline.GetStartTimecode() != "01:00:00:00"
    ):
        raise RuntimeError("Неверный старт таймлайна, нужен 01:00:00:00 NDF")

    timeline_id = timeline.GetUniqueId()

    def check_current() -> None:
        active = manager.GetCurrentProject()
        if not active or active.GetUniqueId() != project_id:
            raise RuntimeError("Текущий проект изменился")
        current = active.GetCurrentTimeline()
        if not timeline_id or not current or current.GetUniqueId() != timeline_id:
            raise RuntimeError("Текущий таймлайн изменился")

    check_current()
    caps = import_one(pool, build.captions)
    video = import_one(pool, build.film)
    audio = import_one(pool, build.wav) if build.wav else None
    if float(timeline.GetSetting("timelineFrameRate")) != build.rate:
        raise RuntimeError("После импорта частота таймлайна отличается от сборки")
    # @requirement REQ-OUT-009
    # SRT с параметрами клипа может аварийно завершить Resolve.
    check_current()
    pool.AppendToTimeline([caps])
    for kind, item in ((1, video), (2, audio)):
        if item is not None and build.cuts:
            batch = [
                {
                    "mediaPoolItem": item,
                    "mediaType": kind,
                    "trackIndex": 1,
                    "recordFrame": origin + start,
                    "startFrame": first,
                    "endFrame": first + end - start,
                }
                for start, end, first in build.cuts
            ]
            check_current()
            pool.AppendToTimeline(batch)
    for track in ("video", "audio", "subtitle"):
        for index in range(2, timeline.GetTrackCount(track) + 1):
            if timeline.GetItemListInTrack(track, index):
                raise RuntimeError(f"Лишние клипы на дорожке {track} {index}")
    pictures = check_track(timeline, "video", build, build.film)
    sounds = check_track(timeline, "audio", build, build.wav)
    # @requirement REQ-AUD-006
    if build.wav:
        for picture, sound in zip(pictures, sounds, strict=True):
            if not timeline.SetClipsLinked([picture, sound], True):
                raise RuntimeError(f"Не удалось связать пару на {picture.GetStart()}")
    subtitles = sorted(
        (i.GetStart() - origin, i.GetEnd() - origin, i.GetName())
        for i in timeline.GetItemListInTrack("subtitle", 1) or []
    )
    if subtitles != build.cues or timeline.GetEndFrame() - origin != build.duration:
        raise RuntimeError("Не совпали субтитры или длительность таймлайна")
    check_current()


def run(target: Path) -> None:
    with exclusive_transfer():
        transfer_locked(target)


def transfer_locked(target: Path) -> None:
    build = read_build(target.parent)
    resolve = connect()
    manager = resolve.GetProjectManager()
    project = manager.GetCurrentProject()
    if not project:
        raise RuntimeError("Откройте проект в Resolve Studio")
    project_id = project.GetUniqueId()
    if float(project.GetSetting("timelineFrameRate")) != build.rate:
        raise RuntimeError(f"Нужен проект с частотой {build.rate:g} кадров/с NDF")
    name = target.stem
    if os.path.lexists(target) or any(
        project.GetTimelineByIndex(i).GetName() == name
        for i in range(1, project.GetTimelineCount() + 1)
    ):
        raise RuntimeError(f"Имя {name} уже занято")
    pool = project.GetMediaPool()
    active = manager.GetCurrentProject()
    if not project_id or not active or active.GetUniqueId() != project_id:
        raise RuntimeError("Текущий проект изменился")
    try:
        timeline = pool.CreateEmptyTimeline(name)
        if (
            not timeline
            or timeline.GetName() != name
            or not project.SetCurrentTimeline(timeline)
        ):
            raise RuntimeError("Не удалось создать или выбрать новый таймлайн")
        populate(manager, project_id, pool, timeline, build)
        # @requirement REQ-OUT-012
        if os.path.lexists(target) or not timeline.Export(
            str(target), resolve.EXPORT_DRT
        ):
            raise RuntimeError(f"Не удалось экспортировать {target}")
        if not target.is_file() or not target.stat().st_size:
            raise RuntimeError(f"Нет готового DRT: {target}")
    except Exception as exc:
        raise RuntimeError(f"Возможна частичная передача {name}: {exc}") from exc


if __name__ == "__main__":
    status = Path(sys.argv[2])
    try:
        run(Path(sys.argv[1]))
    except Exception as error:  # noqa: BLE001 — граница отдельного процесса
        status.write_text(f"Ошибка передачи в Resolve: {error}", encoding="utf-8")
        sys.exit(1)
    status.write_text("ok", encoding="utf-8")
