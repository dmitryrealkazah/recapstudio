from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend import models
from backend.generation import speakers_wespeaker as we


# @verifies REQ-FACT-006
def test_cpu_recipe_groups_uncertainty_and_cancellation() -> None:
    stop = Event()
    ort, kaldi = Mock(), Mock()
    bank = np.arange(98 * 80, dtype=np.float32).reshape(98, 80)
    kaldi.fbank.return_value.numpy.return_value = bank
    run = ort.InferenceSession.return_value.run
    a, b = np.eye(256, dtype=np.float32)[:2]
    run.side_effect = [
        [v[None, :]] for v in (a, b, a * 4, a + b, a, b, a * np.nan, a * 0)
    ]
    with (
        patch.object(
            models, "verified_comparison_path", create=True, return_value=Path("v.onnx")
        ) as verify,
        patch.object(
            we,
            "import_module",
            side_effect={
                "onnxruntime": ort,
                "torch": Mock(from_numpy=np.asarray),
                "torchaudio.compliance.kaldi": kaldi,
            }.__getitem__,
        ),
    ):
        classify = we.classifier(stop)
    verify.assert_called_once_with("wespeaker", stop)
    ort.InferenceSession.assert_called_once_with(
        "v.onnx", providers=["CPUExecutionProvider"]
    )
    pcm = np.arange(16000, dtype=np.float64)
    active = frozenset(range(20, 1000, 20))
    for data, windows in ((pcm[:4000], active), (pcm, frozenset({20}))):
        unknown = classify(data, windows)
        assert not unknown.label and not unknown.active_ms and unknown.reason
    run.assert_not_called()
    assert [classify(pcm, active).label for _ in range(3)] == ["v1", "v2", "v1"]
    wave = kaldi.fbank.call_args.args[0]
    assert wave.dtype == np.float32
    np.testing.assert_array_equal(wave, pcm[None, :])
    assert kaldi.fbank.call_args.kwargs == {
        "sample_frequency": 16000,
        "num_mel_bins": 80,
        "frame_length": 25,
        "frame_shift": 10,
        "window_type": "hamming",
        "use_energy": False,
        "dither": 0.0,
    }
    outputs, inputs = run.call_args.args
    assert outputs == ["embs"] and set(inputs) == {"feats"}
    np.testing.assert_array_equal(inputs["feats"], (bank - bank.mean(axis=0))[None, :])
    for data in (pcm, np.tile(pcm, 2), pcm, pcm):
        unknown = classify(data, frozenset(range(20, data.size // 16, 20)))
        assert not unknown.label and not unknown.active_ms and unknown.reason

    def cancel(*_: object) -> object:
        stop.set()
        return [a[None, :]]

    run.side_effect = cancel
    with pytest.raises(InterruptedError):
        classify(pcm, active)


# @verifies REQ-FACT-006
def test_ambiguous_part_is_not_hidden_by_mean() -> None:
    ort, kaldi = Mock(), Mock()
    kaldi.fbank.return_value.numpy.return_value = np.ones((98, 80), dtype=np.float32)
    a, b = np.eye(256, dtype=np.float32)[:2]
    ort.InferenceSession.return_value.run.side_effect = [
        [v[None, :]] for v in (a, b, a, 0.8 * a + 0.6 * b, a, a)
    ]
    with (
        patch.object(
            models, "verified_comparison_path", create=True, return_value=Path("v.onnx")
        ),
        patch.object(we, "import_module", side_effect=[ort, Mock(), kaldi]),
    ):
        classify = we.classifier(Event())
    pcm = np.arange(16000, dtype=np.float64)
    active = frozenset(range(20, 1000, 20))
    assert [classify(pcm, active).label for _ in range(2)] == ["v1", "v2"]
    phrase = np.tile(pcm, 2)
    windows = frozenset(range(20, 2000, 20))
    unknown = classify(phrase, windows)
    assert not unknown.label and not unknown.active_ms
    assert "Неоднозначное" in unknown.reason
    assert classify(phrase, windows).label == "v1"


# @verifies REQ-FACT-006
def test_unverified_weights_never_load_or_fall_back() -> None:
    with (
        patch.object(
            models,
            "verified_comparison_path",
            create=True,
            side_effect=models.ModelError("Нет весов"),
        ),
        patch.object(we, "import_module") as load,
        pytest.raises(models.ModelError, match="Нет весов"),
    ):
        we.classifier(Event())
    load.assert_not_called()
