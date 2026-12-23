import json
from hashlib import sha256
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import Files
from backend.ipc.dialogue_commands import read, run, selection
from backend.project import Draft, create_project


# @verifies REQ-GEN-016
@pytest.mark.parametrize("mode", [None, "", "video", True, [], {}])
def test_unknown_mode_is_not_dialogue(tmp_path: Path, mode: object) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    for reading in (False, True):
        with pytest.raises(ValueError, match="Способ анализа"):
            selection(project, {"transcriptId": "t1", "mode": mode}, reading)


# @verifies REQ-GEN-013
# @verifies REQ-GEN-016
def test_cache_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    params = {"transcriptId": "t1"}
    old = selection(project, dict(params), True)
    assert old.key == "dialogue-" + sha256(b"t1").hexdigest()
    assert selection(project, {**params, "mode": "dialogue"}, False).key == old.key
    visual = selection(project, {**params, "mode": "multimodal"}, True)
    assert visual.key != old.key
    monkeypatch.setattr(
        "backend.ipc.dialogue_commands.read_transcript_by_id", lambda *_: params
    )
    files = Files(project)
    for choice, wrong in (
        (visual, params),
        (visual, {"transcriptId": "t2", "mode": "multimodal"}),
        (old, {**params, "mode": "multimodal"}),
    ):
        files.put(choice.key, json.dumps(wrong).encode())
        assert read(choice) is None


# @verifies REQ-GEN-016
def test_failed_recheck_preserves_original_error(tmp_path: Path) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    choice = selection(project, {"transcriptId": "t1", "mode": "multimodal"}, False)
    publish = Mock()
    with (
        patch(
            "backend.ipc.dialogue_commands.read_transcript_by_id",
            side_effect=[{"segments": [{}]}, OSError("Кэш недоступен")],
        ) as lookup,
        patch(
            "backend.generation.visual_story.generate_visual_story",
            side_effect=ValueError("Ошибка декодирования"),
        ),
    ):
        result = run(choice, "r1", Event(), Mock(), publish)
    assert lookup.call_count == 2
    assert result["event"] == "failed"
    assert result["error"]["code"] == "dialogueFailed"
    assert result["error"]["message"] == "Ошибка декодирования"
    publish.assert_not_called()
