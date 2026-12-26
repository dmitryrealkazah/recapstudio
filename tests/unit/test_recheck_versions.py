"""Граница выборки ответов — версии источников, а не текущая модель вопроса."""

from pathlib import Path

from backend.ipc.recheck_commands import selection
from backend.project import Draft, create_project


# @verifies REQ-REV-004
# @verifies REQ-LLM-003
def test_source_and_model_identity(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path / "Проект", Draft("Серия", 5, film))
    target = {
        "baseUrl": "http://localhost:9000/v1",
        "model": "тест",
        "reasoning": "low",
        "context": 32768,
    }
    source: dict[str, object] = {
        "transcriptId": "t1",
        "mode": "characters",
        "dialogueId": "d1",
        "analysisId": "a1",
        "narrativeId": "n1",
        "continuityId": "c1",
    }
    variants: list[dict[str, object]] = [
        {},
        {"transcriptId": "t2"},
        {"dialogueId": "corrected"},
        {"mode": "multimodal"},
        {"analysisId": "a2"},
        {"narrativeId": "n2"},
        {"continuityId": "c2"},
        {"models": {"events": target}},
        {"sceneModels": {"scenes": target}},
        {"storyModels": {"threads": target}},
        {"continuityModels": {"arcs": target}},
    ]
    prefixes = {
        selection(project, source | variant, "rechecks").prefix for variant in variants
    }
    assert len(prefixes) == len(variants)
    original = selection(project, source.copy(), "rechecks")
    ask = dict(source, question="Что видно?", eventId="e1", visual=True, target=target)
    assert selection(project, ask, "generateRecheck").prefix == original.prefix
    assert (
        selection(project, dict(source, recheckId="r1"), "recheck").prefix
        == original.prefix
    )
    film.write_bytes(b"replacement")
    assert selection(project, source.copy(), "rechecks").prefix not in prefixes
