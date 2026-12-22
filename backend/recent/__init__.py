"""История успешных открытий в профиле приложения."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from backend.project import ProjectFile


class Entry(TypedDict):
    name: str
    path: str
    openedAt: str


def _file() -> Path:
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA", ""))
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share")
    if not base.is_absolute():
        raise ValueError("Недоступен каталог данных приложения")
    return base / "RecapStudio" / "recent.json"


def _load() -> list[Entry]:
    try:
        rows = json.loads(_file().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(rows, list) or not all(
        isinstance(row, dict)
        and row.keys() == {"name", "path", "openedAt"}
        and all(isinstance(v, str) and v and "\0" not in v for v in row.values())
        and Path(row["path"]).is_absolute()
        for row in rows
    ):
        raise ValueError("Повреждён список недавних проектов")
    return rows


def remember(project: ProjectFile) -> None:
    file = _file()
    directory = project.path.parent
    rows = [row for row in _load() if Path(row["path"]) != directory]
    rows.insert(
        0,
        Entry(
            name=project.draft.name,
            path=str(directory),
            openedAt=datetime.now(UTC).isoformat(),
        ),
    )
    file.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=file.parent) as tmp:
        pending = Path(tmp) / file.name
        pending.write_text(json.dumps(rows), encoding="utf-8")
        pending.replace(file)


def _available(directory: str) -> bool:
    path = Path(directory) / "project.json"
    try:
        if path.is_symlink() or not path.is_file():
            return False
        with path.open("rb"):
            return True
    except OSError:
        return False


# @requirement REQ-UI-001
def listing() -> list[dict[str, object]]:
    return [{**row, "available": _available(row["path"])} for row in _load()]
