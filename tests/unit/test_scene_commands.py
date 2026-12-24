import json
import os
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import Files
from backend.ipc import dialogue_commands, scene_commands
from backend.project import Draft, ProjectFile, create_project

SOURCE = {"transcriptId": "t1", "dialogueId": "d1", "mode": "dialogue"}


@pytest.fixture
def project(tmp_path: Path) -> ProjectFile:
    return create_project(tmp_path / "Проект", Draft("Серия", 5))


@pytest.mark.parametrize(
    "fields",
    [
        {"analysisId": "old"},
        {"mode": "unknown"},
        {"dialogueId": ""},
        {"transcriptId": None},
        {"extra": True},
    ],
)
def test_read_contract(project: ProjectFile, fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        scene_commands.selection(project, {**SOURCE, **fields}, "scenes")


# @verifies REQ-SCN-004
def test_explicit_version_and_source(project: ProjectFile) -> None:
    for field in SOURCE:
        with pytest.raises(ValueError):
            scene_commands.selection(
                project, {k: v for k, v in SOURCE.items() if k != field}, "scenes"
            )
    for method in ("generateScenes", "saveScenes"):
        with pytest.raises(ValueError):
            scene_commands.selection(project, dict(SOURCE), method)
        for invalid in ("", " ", False, 2):
            with pytest.raises(ValueError):
                scene_commands.selection(
                    project, {**SOURCE, "analysisId": invalid}, method
                )
    with pytest.raises(ValueError):
        scene_commands.selection(project, {**SOURCE, "analysisId": None}, "saveScenes")
    first = scene_commands.selection(
        project, {**SOURCE, "analysisId": None}, "generateScenes"
    )
    edit = scene_commands.selection(
        project, {**SOURCE, "analysisId": "version"}, "saveScenes"
    )
    assert first.key == edit.key
    for change in (
        {"mode": "characters"},
        {"dialogueId": "d2"},
        {"transcriptId": "t2"},
    ):
        assert (
            first.key
            != scene_commands.selection(project, {**SOURCE, **change}, "scenes").key
        )


# @verifies REQ-SCN-001
def test_empty_story_never_starts_generation(project: ProjectFile) -> None:
    choice = scene_commands.selection(
        project, {**SOURCE, "analysisId": None}, "generateScenes"
    )
    story = dict(SOURCE, events=[], lines=[])
    Files(project).put(choice.source.key, json.dumps(story).encode())
    with (
        patch.object(dialogue_commands, "read", return_value=story),
        patch("backend.generation.scenes.generate_scenes") as generate,
    ):
        assert scene_commands.sources(project) == []
        result = scene_commands.run(choice, "run", Event(), Mock(), os.replace)
        assert result["event"] == "failed"
        generate.assert_not_called()
    assert Files(project).get(choice.key) is None


# @verifies REQ-SCN-004
def test_edit_checks_version_again_after_validation(project: ProjectFile) -> None:
    choice = scene_commands.selection(
        project, {**SOURCE, "analysisId": "old"}, "saveScenes"
    )
    story = dict(SOURCE, events=[{"eventId": "e1"}])
    files = Files(project)
    original = {
        "analysisId": "old",
        "dialogueId": "d1",
        "scenes": [],
        "elapsedMs": 50,
        "edited": False,
    }
    files.put(choice.key, json.dumps(original).encode())
    newer = json.dumps(dict(original, analysisId="new")).encode()

    def concurrent_save(scenes: object, dialogue: object) -> object:
        files.put(choice.key, newer)
        return scenes

    with (
        patch.object(dialogue_commands, "read", return_value=story),
        patch("backend.generation.scenes.validate_scenes", concurrent_save),
        pytest.raises(ValueError, match="Версия"),
    ):
        scene_commands.save(choice, [])
    assert files.get(choice.key) == newer
    assert not list(files.root.glob("*.tmp"))
