import os
from base64 import b64encode
from importlib import import_module
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.cast import store
from backend.cast.regroup import regroup
from backend.project import Draft, create_project, open_project


# @verifies REQ-CAST-002
# @verifies REQ-CAST-005
def test_saved_thumbnails_to_sequential_merges(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"not video")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    cv = import_module("cv2")
    ok, jpeg = cv.imencode(".jpg", np.full((112, 112, 3), 80, np.uint8))
    assert ok
    rows = [
        {
            "frame": frame,
            "faceId": f"f{frame}:1",
            "groupId": f"P{frame:03}",
            "timeMs": frame * 40,
            "box": [0.2, 0.1, 0.3, 0.4],
            "quality": 1,
            "jpeg": b64encode(jpeg).decode("ascii"),
        }
        for frame in (1, 20, 40)
    ]
    store.save(project, store.film_key(project), rows, Event(), os.replace)
    cast = store._load(project)
    assert cast
    before = cast.catalog()
    groups = {key: group.ordered() for key, group in cast.groups.items()}
    weights = tmp_path / "веса.onnx"
    weights.write_bytes(b"model")
    paths = (tmp_path / "absent", weights)
    stop = Event()
    calls = []

    def cancel(done: int, total: int) -> None:
        calls.append((done, total))
        if done == 2:
            stop.set()

    with patch.object(cv, "FaceRecognizerSF") as factory:
        model = factory.create.return_value
        model.feature.return_value = [[3, 4]]
        with pytest.raises(InterruptedError):
            regroup(project, groups, paths, stop, cancel)
        assert calls == [(0, 6), (1, 6), (2, 6)]
        assert model.feature.call_count == 2
        assert model.feature.call_args.args[0].shape == (112, 112, 3)
        progress = Mock()
        operations = regroup(project, groups, paths, Event(), progress)
        progress.assert_called_with(6, 6)
        model.feature.return_value = [[0, 0]]
        with pytest.raises(ValueError, match="SFace"):
            regroup(project, groups, paths, Event(), progress)
    assert operations == [("P020", "P001"), ("P040", "P001")]
    assert cast.catalog() == before == store.catalog(open_project(tmp_path))
    assert not list(tmp_path.glob("*.edits"))
    for source, target in operations:
        cast.apply({"action": "merge", "id": source, "targetId": target})
    assert list(cast.groups) == ["P001"]
    assert len(cast.groups["P001"].faces) == 3
