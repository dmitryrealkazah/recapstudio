import hashlib
import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from backend import models
from backend.generation import talknet
from backend.models.comparison import COMPARISON_BUNDLES, TALKNET
from tests.integration.test_model_ipc import small


# @verifies REQ-FACT-012
def test_verified_local_checkpoint_and_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    weights = small(TALKNET.files[0], b"abc")
    bundle = replace(TALKNET, files=(weights,))
    monkeypatch.setitem(COMPARISON_BUNDLES, "talknet", bundle)
    path = tmp_path / weights.filename
    path.write_bytes(b"abc")
    stop = Event()
    models.download(bundle.model, stop, existing=tmp_path)
    faces = np.zeros((151, 112, 112), np.uint8)
    faces[-1] = 123
    audio = np.arange(151 * 640, dtype=np.int16)
    torch = MagicMock()
    with (
        patch.object(models, "build_opener", side_effect=AssertionError),
        patch.object(talknet, "import_module", return_value=torch),
        patch.object(talknet, "_network") as network,
        patch.object(talknet, "_predict") as predict,
    ):
        predict.side_effect = [np.full(150, -3.0), np.array([4.5])]

        def load(
            checkpoint: BytesIO, *, map_location: str, weights_only: bool
        ) -> dict[str, object]:
            assert isinstance(checkpoint, BytesIO)
            assert checkpoint.read() == b"abc"
            assert map_location == "cpu" and weights_only is True
            return {}

        torch.load.side_effect = load
        score = talknet.scorer(stop)
        torch.load.assert_called_once()
        network.return_value.eval.assert_called_once()
        result = score(faces, audio)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, [-3.0] * 150 + [4.5])
        first, last = predict.call_args_list
        assert first.args[3].shape == (600, 13)
        np.testing.assert_array_equal(last.args[2], faces[-1:])
        np.testing.assert_allclose(last.args[3], talknet._mfcc(audio)[-4:])
        path.write_bytes(b"bad")
        with pytest.raises(models.Damaged, match="SHA-256"):
            talknet.scorer(stop)
        assert torch.load.call_count == 1


# @verifies REQ-FACT-012
@pytest.mark.parametrize(
    ("replacement", "error"), [(b"bad", "SHA-256"), (b"abc!", "размер")]
)
def test_replacement_after_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: bytes, error: str
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    weights = small(TALKNET.files[0], b"abc")
    bundle = replace(TALKNET, files=(weights,))
    monkeypatch.setitem(COMPARISON_BUNDLES, "talknet", bundle)
    path = tmp_path / weights.filename
    path.write_bytes(b"abc")
    stop = Event()
    models.download(bundle.model, stop, existing=tmp_path)
    verify = models.verified_comparison_path

    def swap(key: str, cancel: Event) -> Path:
        verified = verify(key, cancel)
        verified.write_bytes(replacement)
        return verified

    torch = MagicMock()
    with (
        patch.object(models, "verified_comparison_path", side_effect=swap),
        patch.object(talknet, "import_module", return_value=torch),
        pytest.raises(models.Damaged, match=error),
    ):
        talknet.scorer(stop)
    torch.load.assert_not_called()


# @verifies REQ-FACT-012
def test_cpu_forward_with_synthetic_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    net = talknet._network(torch)
    # Имена и формы 487 тензоров реального pretrain_TalkSet.model.
    shapes = {key: list(value.shape) for key, value in net.state_dict().items()}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "100009dff143fc801cbe9eb70a3d53e5ce02cad3bb9ac250091d61594e172eae"
    )
    with torch.no_grad():
        generator = torch.Generator().manual_seed(111)
        for key, value in sorted(net.state_dict().items()):
            if key.endswith("gamma"):
                value.fill_(1)
            elif key.endswith("beta"):
                value.zero_()
            elif value.ndim >= 2:
                value.normal_(0, 1.0 / np.sqrt(value[0].numel()), generator=generator)
            elif key.endswith(("weight", "running_var")):
                value.fill_(1)
            else:
                value.zero_()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    path = tmp_path / TALKNET.files[0].filename
    torch.save(net.state_dict(), path)
    weights = small(TALKNET.files[0], path.read_bytes())
    bundle = replace(TALKNET, files=(weights,))
    monkeypatch.setitem(COMPARISON_BUNDLES, "talknet", bundle)
    stop = Event()
    models.download(bundle.model, stop, existing=tmp_path)
    score = talknet.scorer(stop)

    # TaoRuijie/TalkNet-ASD 6d6821479af485e251c4991487e40573b42181b4,
    # torch 2.10.0 CPU eval, python_speech_features 0.6:
    # mfcc(np.pad(audio, (0, 240)), 16000)[:28]. Нулевой последний отсчёт
    # уравнивает дополнение до и после предыскажения.
    n = 7
    rng = np.random.default_rng(42)
    faces = rng.integers(0, 256, (n, 112, 112), dtype=np.uint8)
    audio = rng.integers(-12000, 12001, n * 640, dtype=np.int16)
    audio[-1] = 0
    np.testing.assert_allclose(
        score(faces, audio),
        [
            0.32862037420272827,
            0.6298627853393555,
            0.8009203672409058,
            1.0551778078079224,
            1.135805606842041,
            1.0407190322875977,
            0.7515014410018921,
        ],
        atol=1e-4,
        rtol=0,
    )
    single = score(faces[:1], audio[:640])
    assert single.shape == (1,) and np.isfinite(single).all()
