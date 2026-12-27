from pathlib import Path

from backend.ipc import model_commands
from backend.models import storage
from backend.models.speech_catalog import WHISPER


# @verifies REQ-MDL-013
def test_root_is_separate_from_managed_models(tmp_path: Path) -> None:
    standard = tmp_path / "profile/models"
    root = tmp_path / "offline"
    storage.save(standard, str(root))
    assert storage.configured(standard) == root
    assert not standard.exists()
    assert not root.exists()
    storage.save(standard, "")
    assert storage.configured(standard) is None


# @verifies REQ-MDL-014
def test_discovery_prefers_group_then_flat(tmp_path: Path) -> None:
    flat = tmp_path / WHISPER.model.revision
    grouped = tmp_path / "speech" / WHISPER.model.revision
    flat.mkdir()
    grouped.mkdir(parents=True)
    assert storage.discover(tmp_path, WHISPER, None) == grouped
    assert storage.discover(tmp_path, WHISPER, grouped) == flat
    grouped.rmdir()
    grouped.touch()
    assert storage.discover(tmp_path, WHISPER, None) == flat
    assert storage.discover(tmp_path, WHISPER, flat) is None


# @verifies REQ-MDL-015
def test_copy_requires_explicit_parent(tmp_path: Path) -> None:
    model = WHISPER.model
    select = {"bundleId": model.bundle_id, "revision": model.revision}
    for path in ("", "relative", str(tmp_path) + "\0"):
        assert model_commands.selection({**select, "copyTo": path}) is None
    assert model_commands.selection({**select, "copyTo": str(tmp_path)}) == model
