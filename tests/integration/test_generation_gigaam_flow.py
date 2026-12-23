import hashlib
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from backend.contracts import Weights
from backend.contracts.generation import AudioSource, RawSegment
from backend.generation import gigaam
from backend.models.speech_catalog import GIGAAM, SpeechBundle


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, ...]:
    files = []
    for file in GIGAAM.files:
        data = (
            b"from torch import GigaAMModel, sf\n"
            if file.filename == "modeling_gigaam.py"
            else file.filename.encode()
        )
        (tmp_path / file.filename).write_bytes(data)
        files.append(
            Weights(file.filename, len(data), hashlib.sha256(data).hexdigest())
        )
    (tmp_path / ".verified").touch()
    bundle = SpeechBundle(GIGAAM.model, GIGAAM.title, tuple(files))
    monkeypatch.setattr(gigaam, "GIGAAM", bundle)
    return tuple(tmp_path / file.filename for file in files)


@pytest.fixture
def torch(monkeypatch: pytest.MonkeyPatch) -> Mock:
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "0")
    fake = Mock()
    fake.cuda.is_available.return_value = True
    fake.sf.read.return_value = SimpleNamespace(ndim=1), 16000
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


# @verifies REQ-GEN-002
# @verifies REQ-GEN-003
@pytest.mark.parametrize("silence", [False, True])
def test_one_offline_longform_pass(
    paths: tuple[Path, ...], torch: Mock, silence: bool
) -> None:
    directory = paths[0].parent
    audio = AudioSource(directory.parent / "серия.wav", 1800, 3_600_125)
    model = torch.GigaAMModel.from_pretrained.return_value.eval.return_value
    hook = model.model.encoder.register_forward_pre_hook
    hook.return_value = nullcontext()
    items = (
        []
        if silence
        else [
            SimpleNamespace(start=28.05, end=29.995, text=" Начало. "),
            SimpleNamespace(start=30.25, end=31.0, text="Дальше."),
            SimpleNamespace(start=42.0, end=42.5, text=" "),
            SimpleNamespace(start=3599.8, end=3600.125, text="Конец!"),
        ]
    )

    def longform(path: str, **kwargs: object) -> dict[str, SimpleNamespace]:
        module = sys.modules["_recap_gigaam_v4"]
        assert module.load_audio(path) is torch.from_numpy.return_value
        return {
            "raw": SimpleNamespace(
                segments=[SimpleNamespace(start=28.05, end=29.995, text="начало")]
                if items
                else []
            ),
            "e2e": SimpleNamespace(segments=items),
        }

    model.transcribe_longform.side_effect = longform
    progress = Mock()
    result = gigaam.transcribe(audio, paths, Event(), progress)
    assert result == (
        ()
        if silence
        else (
            RawSegment(28050, 29995, "Начало."),
            RawSegment(30250, 31000, "Дальше."),
            RawSegment(3599800, 3600125, "Конец!"),
        )
    )
    assert progress.call_args_list == [call(0, 3600125), call(3600125, 3600125)]
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    torch.GigaAMModel.from_pretrained.assert_called_once_with(
        str(directory), local_files_only=True, use_safetensors=True, device="cuda"
    )
    model.transcribe_longform.assert_called_once_with(
        str(audio.path), language="ru", fr_batch_size=4, fr_num_workers=0
    )
    assert "_recap_gigaam_v4" not in sys.modules
    assert not (directory / "__pycache__").exists()


# @verifies REQ-ASR-004
# @verifies REQ-ASR-008
@pytest.mark.parametrize("name", ["modeling_gigaam.py", "vad.safetensors", "extra.py"])
def test_reject_modified_bundle_before_import(
    paths: tuple[Path, ...], torch: Mock, name: str
) -> None:
    path = paths[0].parent / name
    if name == "extra.py":
        path.write_text("raise AssertionError()")
    elif name == "vad.safetensors":
        path.unlink()
    else:
        path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(RuntimeError, match="SHA-256|vad.safetensors|Посторонние"):
        gigaam.transcribe(AudioSource(Path("a.wav"), 0, 10), paths, Event(), Mock())
    torch.cuda.is_available.assert_not_called()


def test_stop_between_batches(paths: tuple[Path, ...], torch: Mock) -> None:
    stop = Event()
    model = torch.GigaAMModel.from_pretrained.return_value.eval.return_value
    hook = model.model.encoder.register_forward_pre_hook
    hook.return_value = nullcontext()

    def cancel(*args: object, **kwargs: object) -> None:
        stop.set()
        hook.call_args.args[0](None, ())
        pytest.fail("Запущен ещё один пакет после отмены")

    model.transcribe_longform.side_effect = cancel
    progress = Mock()
    with pytest.raises(InterruptedError):
        gigaam.transcribe(AudioSource(Path("a.wav"), 0, 1000), paths, stop, progress)
    progress.assert_called_once_with(0, 1000)
    assert "_recap_gigaam_v4" not in sys.modules
