from threading import Event
from typing import cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from backend import models
from backend.generation import talknet


# @verifies REQ-FACT-012
def test_mfcc_grid_and_pcm_scale() -> None:
    audio = np.arange(640, dtype=np.int16)
    features = talknet._mfcc(audio)
    assert features.shape == (4, 13)
    np.testing.assert_allclose(
        features[0],
        [
            9.884652,
            20.117325,
            12.656739,
            10.698263,
            10.138886,
            9.253543,
            9.021502,
            7.725975,
            6.762952,
            5.418905,
            4.959629,
            3.983128,
            3.216051,
        ],
        rtol=1e-6,
    )
    # Импульс на последнем отсчёте попадает только в два последних окна.
    audio.fill(0)
    audio[-1] = -32768
    expected = np.log([np.finfo(float).eps] * 2 + [32768**2 * 257 / 512] * 2)
    np.testing.assert_allclose(talknet._mfcc(audio)[:, 0], expected)


# @verifies REQ-FACT-012
def test_reject_bad_inputs_and_outputs() -> None:
    faces = np.zeros((2, 112, 112), np.uint8)
    audio = np.zeros(1280, np.int16)
    stop = Event()
    with (
        patch.object(models, "verified_comparison_path"),
        patch.object(talknet, "_checkpoint"),
        patch.object(talknet, "import_module", return_value=MagicMock()),
        patch.object(talknet, "_network"),
        patch.object(talknet, "_predict") as predict,
    ):
        score = talknet.scorer(stop)
        for images, samples in (
            (faces[:0], audio[:0]),
            (faces[:, :-1], audio),
            (faces, audio[:-1]),
            (faces, audio.reshape(2, 640)),
            (faces, audio.view(np.uint16)),
            (faces.view(np.int8), audio),
        ):
            with pytest.raises(ValueError, match="ожидает"):
                score(cast(talknet.Faces, images), cast(talknet.Audio, samples))
        predict.assert_not_called()
        for bad in ([1], [1, np.inf], [np.nan, 0], [[1], [2]]):
            predict.return_value = np.array(bad, dtype=np.float32)
            with pytest.raises(ValueError, match="оценки"):
                score(faces, audio)
        stop.set()
        with pytest.raises(InterruptedError):
            score(faces, audio)
        with pytest.raises(InterruptedError):
            talknet.scorer(stop)
