import sys
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from backend.contracts.generation import AudioSource
from backend.generation import gigaam
from backend.models.speech_catalog import GIGAAM


# @verifies REQ-ASR-009
def test_cache_settings_identify_actual_model_and_head() -> None:
    assert GIGAAM.model.bundle_id in gigaam.SETTINGS
    assert GIGAAM.model.revision in gigaam.SETTINGS
    assert ":ru:e2e:" in gigaam.SETTINGS


# @verifies REQ-ASR-004
def test_incomplete_bundle_never_starts_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = Mock()
    monkeypatch.setattr(gigaam, "import_module", load)
    paths = tuple(tmp_path / f.filename for f in GIGAAM.files[:-1])
    with pytest.raises(RuntimeError, match="Неполный комплект"):
        gigaam.transcribe(
            AudioSource(tmp_path / "a.wav", 0, 100), paths, Event(), Mock()
        )
    load.assert_not_called()


def test_stop_before_validation() -> None:
    stop = Event()
    stop.set()
    progress = Mock()
    with pytest.raises(InterruptedError):
        gigaam.transcribe(AudioSource(Path("a.wav"), 0, 100), (), stop, progress)
    progress.assert_not_called()


# @verifies REQ-ASR-008
@pytest.mark.parametrize("missing", [True, False])
def test_missing_dependency_or_cuda_does_not_fall_back(
    missing: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gigaam, "_verified_code", Mock(return_value=b""))
    load = Mock()
    if missing:
        load.side_effect = ImportError("torch")
    else:
        load.return_value.cuda.is_available.return_value = False
    monkeypatch.setattr(gigaam, "import_module", load)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "0")
    with pytest.raises(RuntimeError, match="torch" if missing else "CUDA"):
        gigaam.transcribe(
            AudioSource(tmp_path / "a.wav", 0, 100),
            (tmp_path / "config.json",),
            Event(),
            Mock(),
        )
    load.assert_called_once_with("torch")
    assert "_recap_gigaam_v4" not in sys.modules
