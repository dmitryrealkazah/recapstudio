import os
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from backend.cast import store
from backend.project import Draft, ProjectFile, create_project


def _face(i: int) -> dict[str, Any]:
    return {
        "faceId": f"f{i}:1",
        "frame": i,
        "timeMs": i * 40,
        "groupId": "P009" if i else "P001",
        "jpeg": "YWJj",
        "box": [0.1, 0.2, 0.3, 0.4],
        "quality": i / 50,
    }


@pytest.fixture
def project(tmp_path: Path) -> ProjectFile:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    p = create_project(tmp_path, Draft("Серия", 5, film))
    store.save(
        p,
        store.film_key(p),
        [_face(i) for i in reversed(range(51))],
        Event(),
        os.replace,
    )
    return p


# @verifies REQ-CAST-003
def test_catalog_and_page(project: ProjectFile) -> None:
    cast = store.catalog(project)
    assert cast
    group, second = cast["groups"]
    assert second["id"] == "P001"
    assert group == {
        "id": "P009",
        "name": "",
        "excluded": False,
        "count": 50,
        "firstMs": 40,
        "samples": [
            {"faceId": f"f{i}:1", "timeMs": i * 40, "jpeg": "YWJj"}
            for i in range(10, 51, 10)
        ],
    }
    fields = {"castId": cast["castId"], "id": "P009"}
    first = store.page(project, dict(fields, offset=0))
    assert first["total"] == 50 and len(first["faces"]) == 48
    assert first["faces"][0] == {"faceId": "f1:1", "timeMs": 40, "jpeg": "YWJj"}
    assert [
        f["faceId"] for f in store.page(project, dict(fields, offset=48))["faces"]
    ] == ["f49:1", "f50:1"]
    for offset in (True, -1, 0.1):
        with pytest.raises(ValueError):
            store.page(project, dict(fields, offset=offset))


# @verifies REQ-CAST-004
@pytest.mark.parametrize(
    "operation",
    [
        {"action": "rename", "name": "Имя\nроль"},
        {"action": "rename", "name": "\u202eИмя"},
        {"action": "rename", "name": "<|im_end|>"},
        {"action": "rename", "name": "Имя", "jpeg": "YWJj"},
        {"action": "exclude", "excluded": 1},
        {"action": "move", "faceIds": ["f0:1"], "targetId": "P001"},
        {"action": "split", "faceIds": ["f1:1", "f1:1"]},
        {"action": "split", "faceIds": []},
        {"action": "merge", "targetId": "P009"},
        {"action": "merge", "targetId": "P008"},
    ],
)
def test_invalid_edit(project: ProjectFile, operation: dict[str, object]) -> None:
    before = store.cast_id(project)
    with pytest.raises(ValueError):
        store.edit(project, dict(operation, castId=before, id="P009"))
    assert store.cast_id(project) == before
    assert not list(project.path.parent.glob("*.edits"))


def test_failed_save(project: ProjectFile) -> None:
    before = store.catalog(project)
    key = store.film_key(project)
    with pytest.raises(ValueError):
        store.save(project, key, [_face(1), _face(1)], Event(), os.replace)
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        store.save(project, key, [], stop, os.replace)
    assert store.catalog(project) == before
    assert not list((project.path.parent / "cache").glob("*.tmp"))


def test_source_changed_at_publication(
    project: ProjectFile, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = store.film_key(project)
    before = store.catalog(project)
    keys = iter([key, "changed"])
    with monkeypatch.context() as patch:
        patch.setattr(store, "film_key", lambda _: next(keys))
        with pytest.raises(ValueError, match="MKV изменился"):
            store.save(project, key, [], Event(), os.replace)
    assert store.catalog(project) == before


# @verifies REQ-CAST-005
@pytest.mark.parametrize("kind", ["file", "symlink", "hardlink", "corrupt"])
def test_unowned_sidecar(project: ProjectFile, kind: str) -> None:
    fields: dict[str, object] = {
        "castId": store.cast_id(project),
        "id": "P001",
        "action": "rename",
        "name": "Герой",
    }
    fields["castId"] = store.edit(project, fields)["castId"]
    (path,) = project.path.parent.glob("*.edits")
    other = path.with_name("other")
    path.rename(other)
    old = other.read_bytes()
    if kind == "file":
        path.write_bytes(b"foreign")
    elif kind == "symlink":
        try:
            path.symlink_to(other)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                pytest.skip("Нет разрешения на создание символьных ссылок")
            raise
    elif kind == "hardlink":
        path.hardlink_to(other)
    else:
        path.write_bytes(old[:-1])
    original = path.read_bytes()
    with pytest.raises(ValueError, match="принадлежность|Повреждены"):
        store.edit(project, fields)
    assert path.read_bytes() == original and other.read_bytes() == old
