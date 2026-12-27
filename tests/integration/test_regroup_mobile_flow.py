import os
from base64 import b64encode
from importlib import import_module
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.cast import store
from backend.contracts import ipc
from backend.ipc import cast_commands
from backend.project import Draft, create_project, open_project
from tests.integration.test_cast_store_flow import _faces, _save


# @verifies REQ-CAST-002
@pytest.mark.parametrize(("size", "used"), [(2, 3), (24, 13)])
def test_mobile_choice_stop_and_commit(tmp_path: Path, size: int, used: int) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"not video")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    first, _, last, _ = _faces()
    rows = [
        dict(first, frame=i, timeMs=i * 40, faceId=f"f{i}:1")
        for i in range(1, size + 1)
    ] + [last]
    total = used + 2
    cv = import_module("cv2")
    ok, jpeg = cv.imencode(".jpg", np.full((112, 112, 3), 90, np.uint8))
    assert ok
    for row in rows:
        row["jpeg"] = b64encode(jpeg).decode("ascii")
    _save(project, rows)
    before = store.catalog(project)
    fields: dict[str, object] = {
        "operation": "regroup",
        "castId": store.cast_id(project),
    }
    for invalid in ("sface", "unknown", None):
        with pytest.raises(ValueError):
            cast_commands.selection(project, dict(fields, faceModel=invalid))
    choice = cast_commands.selection(project, dict(fields, faceModel="mobilefacenet"))
    stop = Event()
    calls = []

    def cancel(event: ipc.Progress) -> None:
        calls.append((event["current"], event["total"]))
        if event["current"] == 1:
            stop.set()

    ort = Mock()
    session = ort.InferenceSession.return_value
    session.run.return_value = [np.ones((2, 128), np.float32)]
    path = tmp_path / "лицо.onnx"
    with (
        patch("backend.models.verified_face_paths") as legacy,
        patch("backend.models.verified_comparison_path", return_value=path) as verify,
        patch.dict("sys.modules", {"onnxruntime": ort}),
    ):
        verify.side_effect = ValueError("Нет весов")
        failed = cast_commands.run(choice, "missing", stop, Mock(), os.replace)
        assert failed["event"] == "failed"
        assert store.catalog(open_project(tmp_path)) == before
        verify.side_effect = None
        result = cast_commands.run(choice, "cancel", stop, cancel, os.replace)
        assert result["event"] == "stopped"
        verify.assert_called_with("mobilefacenet", stop)
        assert calls == [(0, total), (1, total)]
        assert session.run.call_count == 1
        assert store.catalog(open_project(tmp_path)) == before
        session.run.reset_mock()
        progress = Mock()
        ready = cast_commands.run(choice, "run", Event(), progress, os.replace)
        assert ready["event"] == "castReady"
        assert ort.InferenceSession.call_args.args[0] == str(path)
        assert session.run.call_count == (used + 1) // 2
        assert [c.args[0]["current"] for c in progress.call_args_list] == list(
            range(total + 1)
        )
        legacy.assert_not_called()
    after = store.catalog(open_project(tmp_path))
    assert after and [g["count"] for g in after["groups"]] == [size + 1]
    assert store.annotations(project)[1][300][0]["id"] == "P001"


# @verifies REQ-CAST-005
def test_mobile_regroup_refused_after_manual_name(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"not video")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    _save(project, _faces())
    renamed = store.edit(
        project,
        {
            "castId": store.cast_id(project),
            "action": "rename",
            "id": "P001",
            "name": "Анна",
        },
    )
    choice = cast_commands.selection(
        project,
        {
            "operation": "regroup",
            "castId": renamed["castId"],
            "faceModel": "mobilefacenet",
        },
    )
    with patch("backend.models.verified_comparison_path") as verify:
        result = cast_commands.run(choice, "run", Event(), Mock(), os.replace)
        assert result["event"] == "failed"
        assert "Повторное сопоставление недоступно" in result["error"]["message"]
        verify.assert_not_called()
    reopened = store.catalog(open_project(tmp_path))
    assert reopened and reopened == renamed
    assert reopened["groups"][0]["id"] == "P001"
    assert reopened["groups"][0]["name"] == "Анна"
