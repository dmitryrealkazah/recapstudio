import hashlib
from dataclasses import replace
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend import models
from backend.contracts import Weights
from backend.models.speech_catalog import GIGAAM, SPEECH_BUNDLES, WHISPER, SpeechBundle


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


# @verifies REQ-ASR-004
def test_http_eof_before_declared_length_retries_from_zero(tmp_path: Path) -> None:
    socket = Mock()
    socket.makefile.return_value = BytesIO(
        b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nx"
    )
    response = HTTPResponse(socket)
    response.begin()
    file = Weights("vad.safetensors", 3, hashlib.sha256(b"abc").hexdigest())
    bundle = replace(GIGAAM, files=(file,))
    cancel = Event()
    with (
        patch.object(models, "build_opener") as opener,
        patch.object(cancel, "wait", return_value=False),
    ):
        opener.return_value.open.side_effect = [response, BytesIO(b"abc")]
        models._process(tmp_path, bundle, "download", cancel, None)
    assert response.closed
    assert opener.return_value.open.call_count == 2
    assert (tmp_path / file.filename).read_bytes() == b"abc"
