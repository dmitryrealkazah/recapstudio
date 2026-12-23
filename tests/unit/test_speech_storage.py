import hashlib
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from backend import models
from backend.contracts import Weights
from backend.models.speech_catalog import SPEECH_BUNDLES, WHISPER, SpeechBundle


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    profile = tmp_path / "profile"
    monkeypatch.setenv("LOCALAPPDATA", str(profile))
    monkeypatch.setenv("XDG_DATA_HOME", str(profile))
    return profile / "RecapStudio/models"


# @verifies REQ-ASR-005
@pytest.mark.parametrize("bundle", SPEECH_BUNDLES)
def test_revision_belongs_to_profile_not_working_directory(
    bundle: SpeechBundle, root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("А", "Б"):
        project = tmp_path / name
        project.mkdir()
        monkeypatch.chdir(project)
        assert models._directory(bundle) == root / bundle.model.revision


# @verifies REQ-ASR-002
# @verifies REQ-ASR-004
def test_incomplete_directory_never_triggers_download(root: Path) -> None:
    directory = root / WHISPER.model.revision
    directory.mkdir(parents=True)
    marker = directory / ".verified"
    marker.write_bytes(b"stale")
    with patch.object(models, "build_opener", side_effect=AssertionError):
        assert [entry.status for entry in models.list_speech_models()] == [
            "damaged",
            "available",
        ]
        with pytest.raises(models.Damaged):
            models.verified_speech_paths(WHISPER.model)
    assert list(directory.iterdir()) == [marker]
    assert marker.read_bytes() == b"stale"


# @verifies REQ-ASR-003
def test_cancel_at_verification_boundary_stops_before_next_file(tmp_path: Path) -> None:
    first = Weights("first", 3, hashlib.sha256(b"abc").hexdigest())
    second = Weights("second", 1, hashlib.sha256(b"d").hexdigest())
    bundle = replace(WHISPER, files=(first, second))
    (tmp_path / first.filename).write_bytes(b"abc")
    cancel = Event()
    updates: list[tuple[str, int, int, str]] = []

    def progress(stage: str, current: int, total: int, filename: str) -> None:
        updates.append((stage, current, total, filename))
        if current == first.size_bytes:
            cancel.set()

    with pytest.raises(models.Cancelled):
        models._process(tmp_path, bundle, "verify", cancel, progress)
    assert updates == [("verify", 0, 4, "first"), ("verify", 3, 4, "first")]
