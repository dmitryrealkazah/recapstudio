import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from threading import BrokenBarrierError, Event
from typing import Any
from unittest.mock import patch

import pytest

from backend.cache.files import cache_size, clear_cache
from backend.cast import store
from backend.project import Draft, ProjectFile, create_project, open_project


def _faces() -> list[dict[str, Any]]:
    return [
        {
            "faceId": f"f{frame}:1",
            "groupId": group,
            "frame": frame,
            "timeMs": frame * 40,
            "box": [0.1, 0.1, 0.2, 0.3],
            "quality": 0.8,
            "jpeg": "YWJj",
        }
        for frame, group in ((123, "P001"), (200, "P001"), (300, "P002"), (400, "P001"))
    ]


def _save(project: ProjectFile, faces: list[dict[str, Any]]) -> None:
    store.save(project, store.film_key(project), faces, Event(), os.replace)


# @verifies REQ-CAST-003
# @verifies REQ-CAST-004
def test_edit_flow(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    p = create_project(tmp_path, Draft("Серия", 5, film))
    assert store.catalog(p) is None
    with pytest.raises(ValueError):
        store.annotations(p)
    _save(p, [])
    assert store.catalog(p) == {"castId": store.cast_id(p), "groups": []}
    _save(p, _faces())
    old = store.cast_id(p)
    renamed = store.edit(
        p, {"castId": old, "id": "P001", "action": "rename", "name": "Анна"}
    )
    assert renamed["castId"] != old
    assert renamed["groups"][0]["name"] == "Анна"
    with pytest.raises(ValueError, match="устарел"):
        store.edit(
            p, {"castId": old, "id": "P001", "action": "rename", "name": "Чужое"}
        )
    with pytest.raises(ValueError, match="устарел"):
        store.page(p, {"castId": old, "id": "P001", "offset": 0})
    assert store.catalog(open_project(tmp_path)) == renamed

    def change(action: str, group: str, **fields: object) -> dict[str, Any]:
        result = store.edit(
            p, dict(fields, castId=store.cast_id(p), id=group, action=action)
        )
        assert store.catalog(open_project(tmp_path)) == result
        return result

    change("merge", "P002", targetId="P001")
    change("split", "P001", faceIds=["f300:1"])
    change("move", "P001", faceIds=["f200:1"], targetId="P003")
    version, frames = store.annotations(p)
    assert version == store.cast_id(p)
    assert frames[123] == [{"id": "P001", "name": "Анна", "box": [0.1, 0.1, 0.2, 0.3]}]
    assert frames[200] == frames[300] and frames[200][0]["id"] == "P003"
    change("exclude", "P003", excluded=True)
    assert set(store.annotations(p)[1]) == {123, 400}
    change("exclude", "P001", excluded=True)
    with pytest.raises(ValueError):
        store.annotations(p)
    change("exclude", "P001", excluded=False)
    final = change("rename", "P001", name="")
    assert store.annotations(p)[1][123][0]["name"] == ""
    clear_cache(p)
    _save(p, list(reversed(_faces())))
    assert store.catalog(p) == final


# @verifies REQ-CAST-005
def test_restore_only_matching_detections(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    draft = Draft("Серия", 5, film)
    p = create_project(tmp_path / "one", draft)
    other = create_project(tmp_path / "two", draft)
    snapshot = p.path.read_bytes()
    _save(p, _faces())
    _save(other, _faces())
    initial = store.cast_id(p)
    assert store.cast_id(other) != initial
    edited = store.edit(
        p, {"castId": initial, "id": "P001", "action": "rename", "name": "Анна"}
    )
    assert store.annotations(other)[1][123][0]["name"] == ""
    assert cache_size(p).size_bytes > 0
    assert clear_cache(p).size_bytes == 0
    assert store.catalog(p) is None
    (sidecar,) = p.path.parent.glob("*.edits")
    assert not any(
        key in sidecar.read_bytes() for key in (b"YWJj", b"box", b"quality", b"jpeg")
    )
    p = open_project(p.path.parent)
    refreshed = _faces()
    refreshed[0].update(jpeg="ZGVm", quality=0.25)
    _save(p, refreshed)
    current = store.catalog(p)
    assert current and current["castId"] == edited["castId"]
    assert current["groups"][0]["name"] == "Анна"
    assert current["groups"][0]["samples"][0]["jpeg"] == "ZGVm"
    changed = _faces()
    changed[0]["box"] = [0.5, 0.5, 0.2, 0.3]
    _save(p, changed)
    assert store.annotations(p)[1][123][0]["name"] == ""
    _save(p, _faces())
    assert store.catalog(p) == edited
    assert film.read_bytes() == b"film" and p.path.read_bytes() == snapshot
    info = film.stat()
    replacement = tmp_path / "replacement.mkv"
    replacement.write_bytes(b"swap")
    os.utime(replacement, ns=(info.st_atime_ns, info.st_mtime_ns))
    replacement.replace(film)
    assert store.cast_id(p) is None
    _save(p, _faces())
    assert store.annotations(p)[1][123][0]["name"] == ""


def _race_edit(directory: Path, version: str, name: str, barrier: Any) -> str | None:
    project = open_project(directory)
    replace = os.replace

    def publish(source: Path, target: Path) -> None:
        # Без блокировки обе правки пройдут последнюю проверку версии
        # до первой замены. С блокировкой сюда попадёт только победитель.
        try:
            barrier.wait(timeout=1)
        except BrokenBarrierError:
            pass
        replace(source, target)

    with patch("backend.cast.store.os.replace", publish):
        barrier.wait(timeout=15)
        try:
            return str(
                store.edit(
                    project,
                    {"castId": version, "id": "P001", "action": "rename", "name": name},
                )["castId"]
            )
        except ValueError as exc:
            if "устарел" not in str(exc):
                raise
            return None


# @verifies REQ-CAST-004
def test_concurrent_edits_of_existing_journal(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    _save(project, _faces())
    version = store.edit(
        project,
        {
            "castId": store.cast_id(project),
            "id": "P001",
            "action": "rename",
            "name": "Анна",
        },
    )["castId"]
    entries = set(tmp_path.iterdir())
    snapshot = project.path.read_bytes()
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager, ProcessPoolExecutor(2, mp_context=ctx) as pool:
        barrier = manager.Barrier(2)
        jobs = {
            name: pool.submit(_race_edit, tmp_path, version, name, barrier)
            for name in ("Ирина", "Ольга")
        }
        results = {name: job.result(timeout=30) for name, job in jobs.items()}
    assert list(results.values()).count(None) == 1
    final = store.catalog(open_project(tmp_path))
    assert final and final["castId"] == results[final["groups"][0]["name"]]
    assert set(tmp_path.iterdir()) == entries
    assert project.path.read_bytes() == snapshot
