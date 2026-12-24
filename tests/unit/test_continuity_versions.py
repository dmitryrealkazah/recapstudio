from collections.abc import Callable
from pathlib import Path

import pytest

from backend.ipc import continuity_commands
from backend.project import Draft, create_project
from tests.unit.test_model_variants import SOURCE, TARGET


@pytest.fixture
def select(tmp_path: Path) -> Callable[..., str]:
    project = create_project(tmp_path / "Проект", Draft("Серия", 5))

    def choose(**fields: object) -> str:
        params: dict[str, object] = dict(SOURCE, analysisId="a", narrativeId="n")
        params.update(fields)
        return continuity_commands.selection(project, params).key

    return choose


# @verifies REQ-LLM-003
def test_full_key(select: Callable[..., str]) -> None:
    default = select()
    assert default == select(continuityModels={})
    assert select(continuityModels={"states": TARGET, "arcs": TARGET}) == select(
        continuityModels={"arcs": TARGET, "states": TARGET}
    )
    assert (
        len(
            {
                default,
                select(transcriptId="other"),
                select(dialogueId="copy"),
                select(mode="characters"),
                select(models={"events": TARGET}),
                select(sceneModels={"blocks": TARGET}),
                select(analysisId="other"),
                select(storyModels={"recap": TARGET}),
                select(narrativeId="other"),
                select(continuityModels={"states": TARGET}),
                select(continuityModels={"arcs": TARGET}),
            }
        )
        == 11
    )


@pytest.mark.parametrize("version", [None, "", " ", "a\0b", False, 2])
def test_invalid_version(select: Callable[..., str], version: object) -> None:
    with pytest.raises(ValueError):
        select(narrativeId=version)


def test_invalid_stage(select: Callable[..., str]) -> None:
    with pytest.raises(ValueError):
        select(continuityModels={"threads": TARGET})
