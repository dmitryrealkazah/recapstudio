import os
from base64 import b64encode
from importlib import import_module
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.cast import store
from backend.cast.ensemble import compare
from backend.project import Draft, create_project, open_project
from tests.integration.test_cast_store_flow import _faces, _save


# @verifies REQ-CAST-002
# @verifies REQ-CAST-005
@pytest.mark.parametrize("quality", [0.8, 0.13])
def test_both_models_before_commit(tmp_path: Path, quality: float) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    cv = import_module("cv2")
    ok, jpeg = cv.imencode(".jpg", np.full((112, 112, 3), 90, np.uint8))
    assert ok
    rows = [
        dict(row, quality=quality, jpeg=b64encode(jpeg).decode("ascii"))
        for row in _faces()
    ]
    _save(project, rows)
    original = store.catalog(project)
    version = store.cast_id(project)
    assert version is not None
    cast = store._current(project, version)
    groups = {gid: g.ordered() for gid, g in cast.groups.items()}
    paths = (tmp_path / "yunet", tmp_path / "sface")
    paths[1].write_bytes(b"invalid")
    mobile = tmp_path / "mobile"
    with pytest.raises(cv.error):
        compare(groups, paths, mobile, Event(), Mock())

    ort = Mock()
    session = ort.InferenceSession.return_value
    stop = Event()
    calls: list[tuple[int, int]] = []

    def cancel(current: int, total: int) -> None:
        calls.append((current, total))
        if current == 5:
            stop.set()

    with (
        patch.object(cv, "FaceRecognizerSF") as recognizer,
        patch.dict("sys.modules", {"onnxruntime": ort}),
    ):
        recognizer.create.return_value.feature.return_value = np.ones(128, np.float32)
        session.run.return_value = [np.zeros((2, 128), np.float32)]
        with pytest.raises(ValueError, match="MobileFaceNet"):
            compare(groups, paths, mobile, Event(), Mock())
        session.run.return_value = [np.ones((2, 128), np.float32)]
        with pytest.raises(InterruptedError):
            compare(groups, paths, mobile, stop, cancel)
        assert calls == [(i, 10) for i in range(6)]
        assert store.catalog(open_project(tmp_path)) == original
        progress = Mock()
        merges, suggestions = compare(groups, paths, mobile, Event(), progress)
        assert [c.args for c in progress.call_args_list] == [(i, 10) for i in range(11)]
        assert store.catalog(project) == original
    store.automate(project, version, os.replace, merges=merges, suggestions=suggestions)
    after = store.catalog(open_project(tmp_path))
    if quality == 0.13:
        assert not merges and len(suggestions) == 1
        assert after and after["suggestions"] == suggestions
        assert store.annotations(project)[1][300][0]["id"] == "P002"
        return
    assert merges == [("P002", "P001")] and not suggestions
    assert after and [group["count"] for group in after["groups"]] == [4]
    assert store.annotations(project)[1][300][0]["id"] == "P001"
