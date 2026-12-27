import os
from pathlib import Path
from typing import Any

import pytest

from backend.cast import store
from backend.ipc.cast_commands import selection
from backend.project import Draft, ProjectFile, create_project
from tests.integration.test_cast_store_flow import _faces, _save


@pytest.fixture
def project(tmp_path: Path) -> ProjectFile:
    film = tmp_path / "film.mkv"
    film.touch()
    project = create_project(tmp_path, Draft("Серия", 5, film))
    _save(project, _faces())
    return project


@pytest.mark.parametrize(
    "fields",
    [
        {"operation": "names", "castId": "id", "transcriptId": "t"},
        {"operation": "regroup", "castId": "id", "transcriptId": "t"},
        {"operation": "names", "castId": "id", "transcriptId": "t", "target": {}},
        {"operation": "names", "castId": None},
        {"operation": "other", "castId": "id"},
    ],
)
def test_params(project: ProjectFile, fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        selection(project, fields)


def _catalog(project: ProjectFile) -> dict[str, Any]:
    result = store.catalog(project)
    assert result
    return result


# @verifies REQ-CAST-008
@pytest.mark.parametrize("manual", ["", "Ирина"])
def test_old_manual_edits(project: ProjectFile, manual: str) -> None:
    result = store.edit(
        project,
        {
            "action": "rename",
            "id": "P001",
            "name": manual,
            "castId": store.cast_id(project),
        },
    )
    result = store.edit(
        project,
        {
            "action": "exclude",
            "id": "P002",
            "excluded": True,
            "castId": result["castId"],
        },
    )
    assert not result["canRegroup"]
    store.automate(
        project,
        result["castId"],
        os.replace,
        names={gid: {"name": "Ира", "evidence": []} for gid in ("P001", "P002")},
    )
    assert _catalog(project) == result
    with pytest.raises(ValueError):
        store.automate(project, result["castId"], os.replace, merges=[("P001", "P002")])
    assert _catalog(project) == result


# @verifies REQ-CAST-008
@pytest.mark.parametrize(
    "operation",
    [
        {"action": "merge", "id": "P002", "targetId": "P001"},
        {"action": "split", "id": "P001", "faceIds": ["f123:1"]},
        {"action": "move", "id": "P001", "targetId": "P002", "faceIds": ["f123:1"]},
    ],
)
def test_group_changes(project: ProjectFile, operation: store.Fields) -> None:
    store.automate(
        project,
        _catalog(project)["castId"],
        os.replace,
        names={
            gid: {"name": name, "evidence": []}
            for gid, name in (("P001", "Ира"), ("P002", "Лена"))
        },
    )
    result = store.edit(project, dict(operation, castId=store.cast_id(project)))
    assert _catalog(project) == result
    for group in result["groups"]:
        untouched = operation["action"] == "split" and group["id"] == "P002"
        assert group["name"] == ("Лена" if untouched else "")
        assert bool(group.get("autoName")) == untouched


# @verifies REQ-CAST-005
def test_merges_are_atomic(project: ProjectFile) -> None:
    before = _catalog(project)
    assert before["canRegroup"]
    with pytest.raises(ValueError):
        store.automate(
            project,
            before["castId"],
            os.replace,
            merges=[("P001", "P002"), ("P002", "P001")],
        )
    store.automate(project, before["castId"], os.replace, merges=[])
    assert _catalog(project) == before
    assert not list(project.path.parent.glob("*.edits"))
