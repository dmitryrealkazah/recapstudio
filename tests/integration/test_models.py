import hashlib
import os
import shutil
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch
from urllib.error import URLError

import pytest

from backend import models
from backend.cache import clear_cache
from backend.contracts import AnalysisSettings, Weights
from backend.models.catalog import CANDIDATES
from backend.project import Draft, create_project, open_project

PAIR = CANDIDATES[0]
VERSION = PAIR.model
DATA = (b"language", b"vision")


@pytest.fixture
def network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))

    def small(weights: Weights, data: bytes) -> Weights:
        return replace(
            weights, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
        )

    bundle = replace(
        PAIR, language=small(PAIR.language, DATA[0]), mmproj=small(PAIR.mmproj, DATA[1])
    )
    monkeypatch.setattr(models, "CANDIDATES", (bundle,))
    opener = Mock()
    opener.open.side_effect = [BytesIO(data) for data in DATA]
    monkeypatch.setattr(models, "build_opener", Mock(return_value=opener))
    result: Mock = opener.open
    return result


# @verifies REQ-MDL-001
# @verifies REQ-RUN-001
def test_explicit_download_and_offline_use(network: Mock, tmp_path: Path) -> None:
    assert models.list_models()[0].status == "available"
    with pytest.raises(models.ModelError, match=VERSION.revision):
        models.verified_paths(VERSION)
    network.assert_not_called()
    updates: list[tuple[str, int, int, str]] = []

    def progress(stage: str, current: int, total: int, name: str) -> None:
        assert models.list_models()[0].status == "available"
        updates.append((stage, current, total, name))

    entry = models.download(VERSION, Event(), progress)
    assert entry.status == "downloaded"
    assert updates == [
        (stage, count, 14, name)
        for stage in ("download", "verify")
        for name, counts in (
            (PAIR.language.filename, (0, 8)),
            (PAIR.mmproj.filename, (8, 14)),
        )
        for count in counts
    ]
    for call, weights in zip(
        network.call_args_list, (PAIR.language, PAIR.mmproj), strict=True
    ):
        assert call.args == (
            f"https://huggingface.co/{VERSION.bundle_id}/resolve/{VERSION.revision}/{weights.filename}",
        )
        assert call.kwargs["timeout"] > 0
    with patch.object(hashlib, "sha256", side_effect=AssertionError):
        assert models.list_models() == (entry,)
    paths = models.verified_paths(VERSION)
    assert paths[0].parent.parent == tmp_path / "RecapStudio/models"
    assert tuple(path.read_bytes() for path in paths) == DATA
    assert models.download(VERSION, Event()) == entry
    assert network.call_count == 2


# @verifies REQ-MDL-003
def test_two_projects_and_cleanup(network: Mock, tmp_path: Path) -> None:
    settings = AnalysisSettings(VERSION, 320, "fixed", 2, 4, 8192, 1536, 0.0, 1.0, 42)
    models.download(VERSION, Event())
    paths = models.verified_paths(VERSION)
    for name in ("А", "Б"):
        directory = tmp_path / name
        create_project(directory, Draft(name, 2.5, analysis=settings))
        project = open_project(directory)
        analysis = project.draft.analysis
        assert analysis and models.verified_paths(analysis.model) == paths
        clear_cache(project)
        assert models.verified_paths(analysis.model) == paths
        assert not list(directory.rglob("*.gguf"))
    assert network.call_count == 2


@pytest.mark.parametrize(
    "bad", [b"vis", b"vision!", b"wrong!", URLError("signed?secret")]
)
def test_second_file_failure_and_retry(
    network: Mock, tmp_path: Path, bad: bytes | URLError
) -> None:
    network.side_effect = [
        BytesIO(DATA[0]),
        BytesIO(bad) if isinstance(bad, bytes) else bad,
    ]
    with pytest.raises(models.ModelError) as error:
        models.download(VERSION, Event())
    assert "secret" not in str(error.value)
    assert models.list_models()[0].status == "available"
    assert not list((tmp_path / "RecapStudio/models").iterdir())
    network.side_effect = [BytesIO(data) for data in DATA]
    assert models.download(VERSION, Event()).status == "downloaded"


@pytest.mark.parametrize("stop", ["download", "verify"])
def test_cancel_before_publication(network: Mock, tmp_path: Path, stop: str) -> None:
    cancel = Event()

    def progress(stage: str, current: int, total: int, name: str) -> None:
        if stage == stop and current == (8 if stop == "download" else total):
            cancel.set()

    with pytest.raises(models.Cancelled):
        models.download(VERSION, cancel, progress)
    assert network.call_count == (1 if stop == "download" else 2)
    assert not list((tmp_path / "RecapStudio/models").iterdir())


@pytest.mark.parametrize("index", [0, 1])
def test_changed_after_download(network: Mock, index: int) -> None:
    models.download(VERSION, Event())
    path = models.verified_paths(VERSION)[index]
    before = path.stat()
    path.write_bytes(b"x" * before.st_size)
    os.utime(path, (1, 1))
    assert models.list_models()[0].status == "damaged"
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(models.Damaged, match="SHA-256"):
        models.verified_paths(VERSION)
    assert models.list_models()[0].status == "damaged"
    assert network.call_count == 2
    network.side_effect = [BytesIO(data) for data in DATA]
    models.download(VERSION, Event())
    assert models.verified_paths(VERSION)[index].read_bytes() == DATA[index]


def test_no_space(network: Mock) -> None:
    with (
        patch.object(shutil, "disk_usage", return_value=Mock(free=13)),
        pytest.raises(models.ModelError, match="места"),
    ):
        models.download(VERSION, Event())
    network.assert_not_called()


def test_cancel_between_blocks(network: Mock, tmp_path: Path) -> None:
    cancel = Event()

    class Slow(BytesIO):
        def read1(self, size: int | None = -1, /) -> bytes:
            assert size is not None and 0 < size <= 1024 * 1024
            assert not cancel.is_set()
            cancel.set()
            return self.read(1)

    network.side_effect = [BytesIO(DATA[0]), Slow(DATA[1])]
    with pytest.raises(models.Cancelled):
        models.download(VERSION, cancel)
    assert not list((tmp_path / "RecapStudio/models").iterdir())


def test_failed_repair_keeps_previous_files(network: Mock) -> None:
    models.download(VERSION, Event())
    language, vision = models.verified_paths(VERSION)
    vision.write_bytes(b"bad")
    network.side_effect = [BytesIO(DATA[0]), URLError("offline")]
    with pytest.raises(models.ModelError):
        models.download(VERSION, Event())
    assert (language.read_bytes(), vision.read_bytes()) == (DATA[0], b"bad")
    assert models.list_models()[0].status == "damaged"
