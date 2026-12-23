import json
from pathlib import Path

import pytest

from backend.contracts import ModelVersion
from backend.models.speech_catalog import GIGAAM, SPEECH_BUNDLES, WHISPER, speech_bundle

CATALOG = json.loads(
    (Path(__file__).parents[1] / "fixtures/speech_models/catalog.json").read_text(
        encoding="utf-8"
    )
)


# @verifies REQ-ASR-001
def test_speech_catalog() -> None:
    assert len(SPEECH_BUNDLES) == 2
    assert {bundle.model.bundle_id for bundle in SPEECH_BUNDLES} == CATALOG.keys()
    assert "faster-whisper" in WHISPER.title
    assert "GigaAM-v4 RNNT" in GIGAAM.title
    for bundle in SPEECH_BUNDLES:
        expected = CATALOG[bundle.model.bundle_id]
        assert bundle.size_bytes == expected["size_bytes"]
        assert bundle.model.revision == expected["revision"]


# @verifies REQ-ASR-004
def test_complete_local_files() -> None:
    for bundle in SPEECH_BUNDLES:
        model = bundle.model
        expected = CATALOG[model.bundle_id]["files"]
        assert sorted(file.filename for file in bundle.files) == sorted(expected)
        for file in bundle.files:
            assert file.size_bytes == expected[file.filename]["size_bytes"]
            assert file.sha256 == expected[file.filename]["sha256"]
            assert bundle.url(file) == (
                f"https://huggingface.co/{model.bundle_id}/resolve/"
                f"{model.revision}/{file.filename}"
            )


def test_no_revision_or_model_fallback() -> None:
    for bundle in SPEECH_BUNDLES:
        assert speech_bundle(bundle.model) == bundle
    for model in (
        ModelVersion(GIGAAM.model.bundle_id, "rnnt"),
        ModelVersion(GIGAAM.model.bundle_id, WHISPER.model.revision),
        ModelVersion("unknown", GIGAAM.model.revision),
    ):
        with pytest.raises(ValueError):
            speech_bundle(model)
    config = next(file for file in WHISPER.files if file.filename == "config.json")
    with pytest.raises(ValueError):
        GIGAAM.url(config)
