"""Выгрузка сохранённой расшифровки без изменения материалов проекта."""

import csv
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from backend.generation.transcription import read_transcript_by_id
from backend.project import ProjectFile


def _time(start_ms: int) -> str:
    seconds, ms = divmod(max(0, start_ms), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 99:
        raise ValueError("Время начала сегмента не помещается в формат ЧЧ:ММ:СС.ммм")
    return f"{hours:02}:{minutes:02}:{seconds:02}.{ms:03}"


# @requirement REQ-GEN-015
def _publish(pending: Path, stem: str, selected: Path | None) -> Path:
    reserved = selected.resolve() if selected else None
    index = 0
    while True:
        index += 1
        target = pending.with_name(f"{stem}-{index:03}.csv")
        if target == reserved:
            continue
        try:
            # На Windows rename исключает замену, на POSIX для этого нужен link.
            if sys.platform == "win32":
                pending.rename(target)
            else:
                target.hardlink_to(pending)
        except FileExistsError:
            continue
        return target


# @requirement REQ-ASR-010
def export_transcript(project: ProjectFile, transcript_id: str) -> tuple[Path, int]:
    result = read_transcript_by_id(project, transcript_id)
    if result is None:
        raise ValueError("Расшифровка устарела или удалена. Повторите распознавание.")
    segments = result["segments"]
    if not isinstance(segments, list) or not segments:
        raise ValueError("Нет речи для выгрузки")
    model = re.sub(r"[^a-zA-Z0-9_-]", "-", str(result["bundleId"]))
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        dir=project.path.parent,
        delete_on_close=False,
    ) as stream:
        pending = Path(stream.name)
        # @requirement REQ-TEXT-005
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(("id", "time", "text"))
        for index, segment in enumerate(segments, 1):
            writer.writerow((f"{index:03}", _time(segment["startMs"]), segment["text"]))
        stream.close()
        path = _publish(pending, f"transcript-{model}", project.draft.csv)
    return path, len(segments)
