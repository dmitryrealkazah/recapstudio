"""Опыт D6: собрать один таймлайн в открытом тестовом проекте Resolve Studio."""

import argparse
import importlib
from pathlib import Path
from typing import Any

CUTS = ((0, 150), (50, 25))
SUBTITLES = [
    (0, 25, "Привет, мир!"),
    (25, 75, "Строка один\u2028Строка два"),
    (75, 100, "Ёж и ёлка"),
    (100, 125, "Конец — без видео"),
]


def import_one(pool: Any, path: Path) -> Any:
    items = pool.ImportMedia([str(path)])
    if not items or len(items) != 1:
        raise RuntimeError(f"Ожидался один результат импорта: {path}")
    item = items[0]
    name = path.stem if path.suffix == ".srt" else path.name
    actual = item.GetClipProperty("File Path")
    if item.GetName() != name or not actual or Path(actual) != path:
        raise RuntimeError(f"Вместо {path} получен {item.GetName()!r}: {actual!r}")
    return item


def check_track(timeline: Any, kind: str, source: Path | None) -> list[Any]:
    clips = sorted(
        timeline.GetItemListInTrack(kind, 1) or [], key=lambda clip: clip.GetStart()
    )
    origin = timeline.GetStartFrame()
    actual = [
        (
            clip.GetStart() - origin,
            clip.GetEnd() - origin,
            clip.GetLeftOffset(),
            Path(clip.GetMediaPoolItem().GetClipProperty("File Path")),
        )
        for clip in clips
    ]
    expected = [(pos, pos + 50, first, source) for pos, first in CUTS] if source else []
    if actual != expected:
        raise RuntimeError(f"{kind} 1: ожидалось {expected}, получено {actual}")
    return clips


def run(folder: Path, variant: str) -> None:
    if variant not in ("sound", "silent"):
        raise ValueError(variant)
    folder = folder.resolve(strict=True)
    captions = folder / "captions.srt"
    movie = folder / f"{variant}.mkv"
    wav = folder / "second.wav" if variant == "sound" else None
    for path in (captions, movie, wav):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)

    resolve = importlib.import_module("DaVinciResolveScript").scriptapp("Resolve")
    if not resolve:
        raise RuntimeError("Нет подключения к Resolve")
    project = resolve.GetProjectManager().GetCurrentProject()
    if not project or not project.GetName().startswith("RecapStudio D6 "):
        raise RuntimeError("Откройте отдельный проект с префиксом «RecapStudio D6 »")
    if float(project.GetSetting("timelineFrameRate")) != 25:
        raise RuntimeError("Нужен проект 25 кадров/с")
    name = f"D6 {variant}"
    for index in range(1, project.GetTimelineCount() + 1):
        if project.GetTimelineByIndex(index).GetName() == name:
            raise RuntimeError(f"Таймлайн {name} уже существует")

    pool = project.GetMediaPool()
    timeline = pool.CreateEmptyTimeline(name)
    if not timeline or timeline.GetName() != name:
        raise RuntimeError(f"Не удалось создать {name}")
    if not project.SetCurrentTimeline(timeline):
        raise RuntimeError(f"Не удалось выбрать {name}")
    origin = timeline.GetStartFrame()
    if origin != 90000 or timeline.GetStartTimecode() != "01:00:00:00":
        raise RuntimeError("Ожидался старт 01:00:00:00 (90000)")

    caps = import_one(pool, captions)
    video = import_one(pool, movie)
    audio = import_one(pool, wav) if wav else None

    def check_current() -> None:
        current = project.GetCurrentTimeline()
        if not current or current.GetUniqueId() != timeline.GetUniqueId():
            raise RuntimeError(f"Текущий таймлайн изменился, ожидался {name}")

    # SRT с параметрами клипа может аварийно завершить Resolve.
    check_current()
    pool.AppendToTimeline([caps])
    for kind, item in ((1, video), (2, audio)):
        if item is not None:
            check_current()
            pool.AppendToTimeline(
                [
                    {
                        "mediaPoolItem": item,
                        "recordFrame": origin + pos,
                        "mediaType": kind,
                        "startFrame": first,
                        "endFrame": first + 50,
                        "trackIndex": 1,
                    }
                    for pos, first in CUTS
                ]
            )

    for track_type in ("audio", "video", "subtitle"):
        for index in range(2, timeline.GetTrackCount(track_type) + 1):
            if timeline.GetItemListInTrack(track_type, index):
                raise RuntimeError(f"Лишние клипы на дорожке {track_type} {index}")

    pictures = check_track(timeline, "video", movie)
    sounds = check_track(timeline, "audio", wav)
    if wav:
        for picture, sound in zip(pictures, sounds, strict=True):
            if not timeline.SetClipsLinked([picture, sound], True):
                raise RuntimeError(f"Не удалось связать пару на {picture.GetStart()}")
    subtitles = sorted(
        (clip.GetStart() - origin, clip.GetEnd() - origin, clip.GetName())
        for clip in timeline.GetItemListInTrack("subtitle", 1) or []
    )
    if subtitles != SUBTITLES:
        raise RuntimeError(f"Не совпали субтитры: {subtitles!r}")
    duration = timeline.GetEndFrame() - origin
    if duration != 125:
        raise RuntimeError(f"Вместо 125 кадров получено {duration}")
    print(f"{name}: {duration} кадров, V1={len(pictures)}, A1={len(sounds)}")
    print(subtitles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("variant", choices=("sound", "silent"))
    args = parser.parse_args()
    run(args.folder, args.variant)
