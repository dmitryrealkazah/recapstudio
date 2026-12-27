from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.cast.regroup import Face, _mobile_features, regroup


# @verifies REQ-CAST-002
def test_pair_and_last_face() -> None:
    faces: list[Face] = [{"jpeg": "YWJj", "faceId": i} for i in range(3)]
    cv, ort = Mock(), Mock()
    cv.imdecode.side_effect = [
        np.full((112, 112, 3), (0, green, 255), np.uint8) for green in (10, 20, 30)
    ]
    session = ort.InferenceSession.return_value
    outputs = np.eye(4, 128, dtype=np.float32) * 5
    session.run.side_effect = [[outputs[:2]], [outputs[2:]]]
    with patch("backend.cast.regroup.import_module", return_value=ort):
        result = list(_mobile_features(cv, Path("m.onnx"), iter(faces), Mock()))
    options = ort.SessionOptions.return_value
    assert options.intra_op_num_threads == 2
    ort.InferenceSession.assert_called_once_with(
        "m.onnx", sess_options=options, providers=["CPUExecutionProvider"]
    )
    assert [face for face, _ in result] == faces
    np.testing.assert_array_equal([v for _, v in result], np.eye(3, 128))
    for call, greens in zip(
        session.run.call_args_list, [(10, 20), (30, 30)], strict=True
    ):
        names, inputs = call.args
        assert names == ["embeddings"]
        for key, green in zip(("img1", "img2"), greens, strict=True):
            image = inputs[key]
            assert image.dtype == np.float32
            assert image.shape == (1, 3, 112, 112)
            np.testing.assert_allclose(image[0, :, 0, 0], [1, green / 255, 0])


# @verifies REQ-CAST-002
@pytest.mark.parametrize("bad", [None, 0.0, np.nan])
def test_same_frame_or_invalid_features(bad: float | None) -> None:
    groups: dict[str, list[Face]] = {
        key: [{"groupId": key, "faceId": key, "frame": 1, "quality": 1}]
        for key in ("a", "b")
    }
    ort = Mock()
    vectors = np.ones((2, 128), np.float32)
    if bad is not None:
        vectors[1] = bad
    ort.InferenceSession.return_value.run.return_value = [vectors]
    with (
        patch("backend.cast.regroup.import_module", return_value=ort),
        patch(
            "backend.cast.regroup._image",
            return_value=np.zeros((112, 112, 3), np.uint8),
        ),
    ):
        if bad is None:
            assert regroup(Mock(), groups, Path("m"), Event(), Mock()) == []
        else:
            with pytest.raises(ValueError, match="MobileFaceNet"):
                regroup(Mock(), groups, Path("m"), Event(), Mock())
