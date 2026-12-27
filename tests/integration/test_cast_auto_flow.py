import json
import os
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from threading import Event
from typing import Any, TextIO, cast
from unittest.mock import patch

import pytest

from backend.cache.files import Files, clear_cache
from backend.cast import store
from backend.generation.transcription import _key
from backend.ipc import cast_commands, serve
from backend.project import Draft, ProjectFile, create_project, open_project
from tests.integration.test_cast_store_flow import _faces, _save
from tests.integration.test_model_ipc import HELLO
from tests.integration.test_speech_model_ipc import BUNDLES
from tests.integration.test_transcription_ipc import EXAMPLE

SPEECH = EXAMPLE[5]["result"]["transcript"]
TARGET = {
    "baseUrl": "http://localhost:9000/v1",
    "model": "events",
    "context": 32768,
    "reasoning": "off",
}
ROW = {
    "name": "Ира",
    "segmentId": "s1",
    "text": "Я Ира",
    "timeMs": 4900,
    "frameId": "f123",
    "jpeg": "YWJj",
    "speaker": "P001",
    "addressee": "P002",
    "subject": "P001",
    "reason": "Представление",
    "conflict": False,
}
NAMES = {"P001": {"name": "Ира", "evidence": [ROW]}}


@pytest.fixture
def project(tmp_path: Path) -> ProjectFile:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    _save(project, _faces())
    Files(project).put(_key(film, 2, BUNDLES[0].model), json.dumps(SPEECH).encode())
    return project


def _catalog(project: ProjectFile) -> dict[str, Any]:
    result = store.catalog(open_project(project.path.parent))
    assert result
    return result


def _choice(project: ProjectFile) -> cast_commands.Selection:
    return cast_commands.selection(
        project,
        {
            "operation": "names",
            "castId": store.cast_id(project),
            "target": TARGET,
            "transcriptId": SPEECH["transcriptId"],
        },
    )


def _names(project: ProjectFile, names: dict[str, Any]) -> dict[str, Any]:
    choice = _choice(project)
    with patch("backend.cast.names.identify", return_value=names) as identify:
        result = cast_commands.run(choice, "run", Event(), lambda _: None, os.replace)
        assert result["event"] == "castReady"
        assert identify.call_args.args[:3] == (project, SPEECH, TARGET)
    return _catalog(project)


# @verifies REQ-RUN-005
def test_stop_after_unchanged_result(project: ProjectFile) -> None:
    before = _catalog(project)
    output = StringIO()
    ready = Event()
    run = cast_commands.run

    def pause(*args: Any) -> object:
        result = run(*args)
        assert result["event"] == "castReady"
        ready.set()
        assert args[2].wait(10)
        return result

    def command(method: str, **params: object) -> str:
        return json.dumps(
            {"type": "command", "requestId": method, "method": method, "params": params}
        )

    def commands() -> Iterator[str]:
        yield command("hello", **HELLO)
        yield command("open", path=str(project.path.parent))
        opened = json.loads(output.getvalue().splitlines()[-1])["result"]
        yield command(
            "recognizeCast",
            inputRevision=opened["inputRevision"],
            operation="names",
            castId=before["castId"],
            target=TARGET,
            transcriptId=SPEECH["transcriptId"],
        )
        assert ready.wait(10)
        started = json.loads(output.getvalue().splitlines()[-1])["result"]
        yield command("stop", runId=started["runId"])

    with (
        patch("backend.cast.names.identify", return_value={}),
        patch.object(cast_commands, "run", pause),
    ):
        serve(cast(TextIO, commands()), output)
    _, _, started, accepted, terminal = map(json.loads, output.getvalue().splitlines())
    assert accepted["result"]["accepted"]
    assert terminal == dict(
        started["result"], type="event", stage="cast", event="stopped"
    )
    assert _catalog(project) == before


# @verifies REQ-CAST-008
# @verifies REQ-CAST-009
@pytest.mark.parametrize("role", ["speaker", "addressee", "subject"])
@pytest.mark.parametrize(
    "operation",
    [
        {"action": "merge", "id": "P002", "targetId": "P003"},
        {"action": "move", "id": "P002", "targetId": "P003", "faceIds": ["f300:1"]},
        {"action": "move", "id": "P003", "targetId": "P002", "faceIds": ["f400:1"]},
        {"action": "split", "id": "P002", "faceIds": ["f300:1"]},
        {"action": "exclude", "id": "P002", "excluded": True},
    ],
)
def test_changed_role_invalidates_other_group(
    project: ProjectFile, role: str, operation: store.Fields
) -> None:
    faces = _faces()
    faces[1]["groupId"] = "P002"
    faces[3]["groupId"] = "P003"
    _save(project, faces)
    row = dict(ROW, addressee="")
    row[role] = "P002"
    named = _names(project, {"P001": {"name": "Ира", "evidence": [row]}})
    assert store.annotations(project)[1][123][0]["name"] == "Ира"
    edited = store.edit(project, dict(operation, castId=named["castId"]))
    restored = _catalog(project)
    assert restored == edited
    group = next(g for g in restored["groups"] if g["id"] == "P001")
    assert not group["name"] and not group.get("autoName") and not group.get("evidence")
    assert not store.annotations(project)[1][123][0]["name"]


# @verifies REQ-CAST-005
# @verifies REQ-CAST-009
def test_reopen_and_refresh_thumbnails(project: ProjectFile) -> None:
    initial = _catalog(project)
    assert _names(project, {}) == initial
    named = _names(project, NAMES)
    assert named["castId"] != initial["castId"] and not named["canRegroup"]
    group = named["groups"][0]
    assert group["autoName"] and group["evidence"] == [ROW]
    assert _names(project, NAMES) == named
    journal = next(project.path.parent.glob("*.edits")).read_bytes()
    assert b"jpeg" not in journal and b"YWJj" not in journal
    clear_cache(project)
    faces = _faces()
    faces[0]["jpeg"] = "eHl6"
    _save(project, faces)
    restored = _catalog(project)
    assert restored["castId"] == named["castId"]
    assert restored["groups"][0]["evidence"] == [dict(ROW, jpeg="eHl6")]
    faces[0]["box"][0] = 0.3
    _save(project, faces)
    assert not _catalog(project)["groups"][0]["name"]


# @verifies REQ-CAST-006
# @verifies REQ-CAST-007
@pytest.mark.parametrize("conflict", [True, False])
def test_recompute(project: ProjectFile, conflict: bool) -> None:
    named = _names(project, NAMES)
    version, frames = store.annotations(project)
    assert version == named["castId"] and frames[123][0]["name"] == "Ира"
    rows = [dict(ROW, conflict=True)] if conflict else []
    updated = _names(
        project, {"P001": {"name": "", "evidence": rows}} if conflict else {}
    )
    assert updated["castId"] != version
    group = updated["groups"][0]
    assert not group.get("autoName") and not group["name"]
    assert group.get("evidence", []) == rows
    assert not store.annotations(project)[1][123][0]["name"]


# @verifies REQ-CAST-008
@pytest.mark.parametrize("manual", ["", "Ирина", "Ира"])
def test_manual_priority(project: ProjectFile, manual: str) -> None:
    named = _names(project, NAMES)
    edited = store.edit(
        project,
        {"action": "rename", "id": "P001", "name": manual, "castId": named["castId"]},
    )
    group = edited["groups"][0]
    assert (
        group["name"] == manual
        and not group.get("autoName")
        and not group.get("evidence")
    )
    assert _names(project, NAMES) == edited
    assert _names(project, {}) == edited


# @verifies REQ-CAST-005
@pytest.mark.parametrize(
    "failure", ["movie", "version", "cancel", "model", "transcript"]
)
def test_failed_recompute(project: ProjectFile, failure: str) -> None:
    old = _names(project, NAMES)
    choice = _choice(project)
    path = next(project.path.parent.glob("*.edits"))
    journal = path.read_bytes()
    stop = Event()

    def publish(tmp: Path, final: Path) -> None:
        if failure == "movie":
            assert project.draft.film
            project.draft.film.write_bytes(b"another movie")
        elif failure == "version":
            final.unlink()
        choice.check()
        os.replace(tmp, final)

    if failure == "transcript":
        choice = cast_commands.selection(
            project,
            {
                "operation": "names",
                "castId": old["castId"],
                "target": TARGET,
                "transcriptId": "missing",
            },
        )
    with patch("backend.cast.names.identify", return_value={}) as identify:
        if failure == "model":
            identify.side_effect = ValueError("Нет модели")
        elif failure == "cancel":

            def cancel(*args: object) -> dict[str, Any]:
                stop.set()
                return {}

            identify.side_effect = cancel
        result = cast_commands.run(choice, "run", stop, lambda _: None, publish)
        assert result["event"] == ("stopped" if failure == "cancel" else "failed")
        if failure == "transcript":
            identify.assert_not_called()
    if failure == "version":
        assert not path.exists()
    else:
        assert path.read_bytes() == journal
    if failure not in ("movie", "version"):
        assert _catalog(project) == old


# @verifies REQ-CAST-006
def test_regroup(project: ProjectFile) -> None:
    choice = cast_commands.selection(
        project, {"operation": "regroup", "castId": store.cast_id(project)}
    )
    paths = (Path("yunet"), Path("sface"))
    with (
        patch("backend.models.verified_face_paths", return_value=paths),
        patch(
            "backend.cast.regroup.regroup", return_value=[("P002", "P001")]
        ) as regroup,
    ):
        result = cast_commands.run(choice, "run", Event(), lambda _: None, os.replace)
        assert result["event"] == "castReady"
        assert set(regroup.call_args.args[1]) == {"P001", "P002"}
        assert regroup.call_args.args[2] == paths
        assert (
            cast_commands.run(choice, "stale", Event(), lambda _: None, os.replace)[
                "event"
            ]
            == "failed"
        )
        regroup.assert_called_once()
    assert _catalog(project)["groups"][0]["count"] == 4
    assert store.annotations(project)[1][300][0]["id"] == "P001"
    assert _names(project, NAMES)["groups"][0]["count"] == 4
    assert store.annotations(project)[1][300][0]["name"] == "Ира"
