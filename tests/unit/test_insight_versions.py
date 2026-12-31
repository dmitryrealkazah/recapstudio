from pathlib import Path

import pytest

from backend.ipc.insight_commands import prefix
from backend.ipc.recheck_commands import selection
from backend.project import Draft, create_project


# @verifies REQ-GEN-008
# @verifies REQ-FACT-008
def test_draft_goal_only_with_author_rate(tmp_path: Path) -> None:
    project = create_project(tmp_path / "project", Draft("Серия", 5))
    fields: dict[str, object] = {
        "kind": "draft",
        "memoryId": "memory",
        "transcriptId": "t",
        "dialogueId": "d",
        "analysisId": "edit",
        "mode": "dialogue",
    }
    for minutes in (1, 10):
        goal = {"minutes": minutes, "wordsPerMinute": 130, "theme": "Письмо"}
        params = dict(fields, draftGoal=goal)
        choice = selection(project, params, "generateInsight")
        assert not params and choice.scenes.analysis_id == "edit"
        assert choice.insight and choice.insight.options["draftGoal"] == goal
    for invalid in (
        {"minutes": 0, "wordsPerMinute": 30},
        {"minutes": 11, "wordsPerMinute": 30},
        {"minutes": True, "wordsPerMinute": 30},
        {"minutes": 1},
        {"wordsPerMinute": 30},
        {"minutes": 1, "wordsPerMinute": False},
        {"theme": 1},
        {"extra": 1},
        {"includeIds": ["a", "a"]},
        {"includeIds": ["a"], "excludeIds": ["a"]},
    ):
        with pytest.raises(ValueError):
            selection(project, dict(fields, draftGoal=invalid), "generateInsight")


# @verifies REQ-FACT-008
def test_version_scopes(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path / "project", Draft("Серия", 5, film))
    fields: dict[str, object] = {
        "transcriptId": "t",
        "dialogueId": "d",
        "mode": "dialogue",
        "analysisId": "a",
        "narrativeId": "n",
        "continuityId": "c",
    }
    target = {
        "baseUrl": "http://localhost:9000/v1",
        "model": "m",
        "context": 65536,
        "reasoning": "off",
    }

    def keys(**changes: object) -> tuple[str, str]:
        choice = selection(project, fields | changes, "insights")
        return prefix(choice, False), prefix(choice, True)

    base, review = keys()
    assert base != review
    assert keys(continuityId="other") == (base, review)
    for pair in (
        keys(analysisId="new"),
        keys(narrativeId="new"),
        keys(sceneModels={"blocks": target}),
        keys(storyModels={"recap": target}),
    ):
        assert pair[0] == base and pair[1] != review
    variants = [
        keys(transcriptId="new"),
        keys(dialogueId="copy"),
        keys(mode="characters"),
        keys(models={"events": target}),
    ]
    film.write_bytes(b"replacement")
    variants.append(keys())
    assert all(a != base and b != review for a, b in variants)


# @verifies REQ-REV-004
def test_strict_region(tmp_path: Path) -> None:
    project = create_project(tmp_path / "project", Draft("Серия", 5))
    fields: dict[str, object] = {
        "transcriptId": "t",
        "dialogueId": "d",
        "mode": "dialogue",
        "question": "Что видно?",
        "eventId": "e",
        "visual": True,
        "detail": True,
    }
    region = {"x": 0, "y": 0.1, "width": 1, "height": 0.9}
    assert selection(project, dict(fields, region=region), "generateRecheck").question
    for invalid in (
        dict(region, x=True),
        dict(region, y=-1),
        dict(region, width=0),
        dict(region, height=1),
        dict(region, width=float("nan")),
        dict(region, extra=1),
    ):
        with pytest.raises(ValueError):
            selection(project, dict(fields, region=invalid), "generateRecheck")
