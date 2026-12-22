from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from backend.pipeline import build
from backend.project import Draft, create_project


# @verifies REQ-RUN-005
def test_stop_before_validation(tmp_path: Path) -> None:
    opened = create_project(tmp_path, Draft("Стоп", 1))
    stop = Event()
    stop.set()
    notify, publish = Mock(), Mock()
    with patch("backend.pipeline.admit") as admit:
        result = build(opened, "a", stop, notify, publish)
    assert result == {
        "type": "event",
        "event": "stopped",
        "runId": "a",
        "stage": "validate",
    }
    admit.assert_not_called()
    notify.assert_not_called()
    publish.assert_not_called()


# @verifies REQ-RUN-003
def test_stale_snapshot(tmp_path: Path) -> None:
    opened = create_project(tmp_path, Draft("Раньше", 1))
    opened.save(Draft("Теперь", 2))
    with patch("backend.pipeline.admit") as admit:
        result = build(opened, "b", Event(), Mock(), Mock())
    assert result["event"] == "failed"
    assert result["error"]["stage"] == "validate"
    assert "изменился" in result["error"]["message"]
    admit.assert_not_called()
