import pytest

from backend import models
from backend.contracts import Weights
from backend.models.face_catalog import FACE
from backend.models.speech_catalog import WHISPER


# @verifies REQ-CAST-001
def test_pinned_opencv_zoo_pair() -> None:
    assert FACE.model.revision == "c8e943f3e42310eccbf2d6729fa4e823f976ff75"
    assert FACE.files == (
        Weights(
            "face_detection_yunet_2023mar.onnx",
            232589,
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        ),
        Weights(
            "face_recognition_sface_2021dec.onnx",
            38696353,
            "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        ),
    )
    assert [FACE.url(file) for file in FACE.files] == [
        (
            "https://huggingface.co/opencv/face_detection_yunet/resolve/"
            "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx"
        ),
        (
            "https://huggingface.co/opencv/face_recognition_sface/resolve/"
            "3d7082438a6e4551e840c9b2bb60b71e8da4b524/face_recognition_sface_2021dec.onnx"
        ),
    ]
    with pytest.raises(ValueError):
        FACE.url(WHISPER.files[0])
    revisions = [bundle.model.revision for bundle in models.install_bundles()]
    assert len(set(revisions)) == len(revisions)


# @verifies REQ-CAST-001
def test_face_bundle_not_selectable_for_speech_or_editing() -> None:
    with pytest.raises(models.ModelError, match="Неизвестный"):
        models.verified_paths(FACE.model)
    with pytest.raises(models.ModelError, match="Неизвестный"):
        models.verified_speech_paths(FACE.model)
