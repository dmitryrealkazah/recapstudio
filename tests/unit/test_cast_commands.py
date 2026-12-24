import os
from pathlib import Path
from threading import Event
from unittest.mock import patch

from backend.cast import store
from backend.contracts import ipc
from backend.ipc import cast_commands
from backend.project import Draft, create_project


# @verifies REQ-CAST-002
def test_progress_is_bounded_and_includes_last_frame(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.touch()
    project = create_project(tmp_path, Draft("Серия", 5, film))
    choice = cast_commands.selection(project, {})
    events: list[ipc.Progress] = []
    stop = Event()
    paths = (tmp_path / "yunet", tmp_path / "sface")
    with (
        patch("backend.models.verified_face_paths", return_value=paths) as verify,
        patch("backend.cast.detect.detect") as detect,
    ):

        def scan(*args: object) -> list[object]:
            callback = args[-1]
            assert callable(callback)
            for position in range(10001):
                callback(position, 10000)
            return []

        detect.side_effect = scan
        result = cast_commands.run(choice, "run", stop, events.append, os.replace)
        verify.assert_called_once_with(stop)
        assert detect.call_args.args[:3] == (project, paths, stop)
    assert result["event"] == "castReady"
    assert 2 <= len(events) <= 300
    assert events[0]["current"] == 0
    assert events[-1]["current"] == events[-1]["total"] == 10000
    assert cast_commands.read(project, "cast", {})["cast"] == {
        "groups": [],
        "castId": store.cast_id(project),
    }
