from threading import Event

import pytest

from backend import models
from backend.ipc import model_commands
from backend.models.comparison import COMPARISON_BUNDLES
from backend.models.speech_catalog import SPEECH_BUNDLES


# @verifies REQ-CAST-001
def test_pinned_comparison_models() -> None:
    expected = {
        "mobilefacenet": (
            "MobileFaceNet",
            "sangwan001/findly-mobilefacenet",
            "bf90e70d097084b45d8fd8337bec3c9d2d9ae2e7",
            "mobilefacenet.onnx",
            4319820,
            "de7150c674bf0102a5dd35967beec8c69b784051fed4de0ff0b685354dbd5b52",
        ),
        "wespeaker": (
            "WeSpeaker",
            "Wespeaker/wespeaker-voxceleb-resnet34-LM",
            "f0c48c298fd835726c27956a5d617bad7115627e",
            "voxceleb_resnet34_LM.onnx",
            26530309,
            "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
        ),
        "talknet": (
            "TalkNet",
            "taaranath/TalkNet_ASD",
            "553ce047dc2421debb30770a18e3251064ec6752",
            "pretrain_TalkSet.model",
            63227827,
            "d985ddd07dca08864a28337726f5b7d91b6426bebc7327f0e9b21cf9ff1cc937",
        ),
    }
    assert COMPARISON_BUNDLES.keys() == expected.keys()
    for key, bundle in COMPARISON_BUNDLES.items():
        title, repo, revision, filename, size, digest = expected[key]
        assert title in bundle.title
        assert bundle not in SPEECH_BUNDLES
        (file,) = bundle.files
        assert (file.size_bytes, file.sha256) == (size, digest)
        assert (
            bundle.url(file)
            == f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        )
        assert model_commands.selection({"bundleId": repo, "revision": "main"}) is None
        with pytest.raises(models.ModelError):
            models.verified_speech_paths(bundle.model)


def test_unknown_key_and_stop() -> None:
    stop = Event()
    with pytest.raises(models.ModelError, match="Неизвестная"):
        models.verified_comparison_path("whisper", stop)
    stop.set()
    with pytest.raises(models.Cancelled):
        models.verified_comparison_path("wespeaker", stop)
