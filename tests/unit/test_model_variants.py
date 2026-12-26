import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

import pytest

from backend.ipc import dialogue_commands, narrative_commands, scene_commands
from backend.project import Draft, ProjectFile, create_project

TARGET = {
    "baseUrl": "http://localhost:9000/v1",
    "model": "тест",
    "context": 12288,
    "reasoning": "off",
}
SOURCE = {"transcriptId": "t1", "dialogueId": "d1", "mode": "dialogue"}


@pytest.fixture
def project(tmp_path: Path) -> ProjectFile:
    return create_project(tmp_path / "Проект", Draft("Серия", 5))


# @verifies REQ-LLM-003
@pytest.mark.parametrize("mode", ["dialogue", "multimodal", "characters"])
def test_legacy_keys(project: ProjectFile, mode: str) -> None:
    identity = b"t1" if mode == "dialogue" else b"t1\0" + mode.encode()
    dialogue = "dialogue-" + sha256(identity).hexdigest()
    scenes = "scenes-" + sha256(json.dumps([dialogue, "d1"]).encode()).hexdigest()
    fields: Mapping[str, object]
    for fields in ({}, {"models": {}, "sceneModels": {}}):
        choice = scene_commands.selection(
            project, {**SOURCE, "mode": mode, **fields}, "scenes"
        )
        assert choice.source.key == dialogue and choice.key == scenes


# @verifies REQ-LLM-002
# @verifies REQ-LLM-003
def test_full_profile(project: ProjectFile) -> None:
    def key(**fields: object) -> str:
        return narrative_commands.selection(
            project, {**SOURCE, "analysisId": "a", **fields}
        ).key

    assert key() == key(models={}, sceneModels={}, storyModels={})
    reversed_target = dict(reversed(list(TARGET.items())))
    both = key(storyModels={"threads": TARGET, "plan": TARGET})
    assert both == key(
        storyModels={"plan": reversed_target, "threads": reversed_target}
    )
    assert (
        len(
            {
                both,
                key(),
                key(analysisId="b"),
                key(dialogueId="d2"),
                key(models={"events": TARGET}),
                key(models={"draft": TARGET}),
                key(sceneModels={"blocks": TARGET}),
                key(sceneModels={"scenes": TARGET}),
                key(storyModels={"recap": TARGET}),
                key(storyModels={"plan": TARGET}),
                key(storyModels={"plan": dict(TARGET, reasoning="low")}),
                key(storyModels={"plan": dict(TARGET, context=32768)}),
                key(storyModels={"plan": dict(TARGET, context=65536)}),
                key(storyModels={"plan": dict(TARGET, context=131072)}),
            }
        )
        == 14
    )


def test_invalid_profile_and_version(project: ProjectFile) -> None:
    fields: Mapping[str, object]
    for fields in (
        {"analysisId": None},
        {"analysisId": " "},
        {"models": None},
        {"models": {"blocks": TARGET}},
        {"sceneModels": {"recap": TARGET}},
        {"storyModels": {"draft": TARGET}},
        {"storyModels": {"plan": {}}},
    ):
        with pytest.raises(ValueError):
            narrative_commands.selection(
                project, {**SOURCE, "analysisId": "a", **fields}
            )
    with pytest.raises(ValueError):
        narrative_commands.selection(project, dict(SOURCE))
    with pytest.raises(ValueError):
        dialogue_commands.selection(project, {**SOURCE, "sceneModels": {}}, True)
