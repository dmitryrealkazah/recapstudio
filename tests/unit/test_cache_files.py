import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.cache import CacheReport, cache_size, clear_cache
from backend.cache.files import Files
from backend.project import Draft, create_project, open_project

KEY = "cuts-" + "0" * 64
OTHER = "cuts-" + "1" * 64


# @verifies REQ-CACHE-002
def test_legacy_revision_becomes_stable_id(tmp_path: Path) -> None:
    path = create_project(tmp_path, Draft("Черновик", 1)).path
    fields = json.loads(path.read_bytes())
    del fields["project_id"]
    path.write_text(json.dumps(fields), encoding="utf-8")
    legacy = open_project(tmp_path)
    assert legacy.project_id.hex == fields["revision"]
    assert json.loads(path.read_bytes()) == fields
    Files(legacy).put(KEY, b"legacy")
    current = legacy
    revision = fields["revision"]
    for _ in range(2):
        current = current.save(current.draft)
        persisted = json.loads(path.read_bytes())
        assert persisted["project_id"] == fields["revision"]
        assert persisted["revision"] != revision
        revision = persisted["revision"]
        current = open_project(tmp_path)
        assert current.project_id == legacy.project_id
        assert Files(current).get(KEY) == b"legacy"


@pytest.mark.parametrize("name", ["project_id", "revision"])
@pytest.mark.parametrize("invalid", [None, 42, "", "../cache", "0" * 32])
def test_invalid_identifier(tmp_path: Path, name: str, invalid: object) -> None:
    path = create_project(tmp_path, Draft("Черновик", 1)).path
    fields = json.loads(path.read_bytes())
    fields[name] = invalid
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        open_project(tmp_path)


# @verifies REQ-CACHE-002
# @verifies REQ-CACHE-007
def test_publish_only_complete_record(tmp_path: Path) -> None:
    opened = create_project(tmp_path, Draft("Черновик", 1))
    store = Files(opened)
    store.put(KEY, b'[{"start":0,"end":10},[]]')
    reader = Files(opened)
    reader.index()

    def interrupt(tmp: Path, destination: Path) -> None:
        assert tmp.parent == destination.parent
        assert tmp.read_bytes().endswith(b"new")
        assert reader.get(KEY) == b'[{"start":0,"end":10},[]]'
        assert reader.get(OTHER) is None
        raise InterruptedError

    with patch("backend.cache.files.os.replace", interrupt):
        for key in (KEY, OTHER):
            with pytest.raises(InterruptedError):
                store.put(key, b"new")
    assert not list(store.root.glob("*.tmp"))
    assert reader.get(KEY) == b'[{"start":0,"end":10},[]]'
    store.put(KEY, b"new")
    assert reader.get(KEY) == b"new"


# @verifies REQ-CACHE-008
# @verifies REQ-CACHE-009
def test_header_must_match_project_and_key(tmp_path: Path) -> None:
    opened = create_project(tmp_path, Draft("Черновик", 1))
    foreign = create_project(tmp_path / "other", opened.draft)
    assert cache_size(opened) == CacheReport(0, ())
    store = Files(opened)
    store.put(KEY, b"one")
    item = next(store.root.iterdir())
    copied = item.with_name(item.name.replace(KEY, OTHER))
    copied.write_bytes(item.read_bytes())
    second = Files(foreign)
    second.put(KEY, b"two")
    external = next(second.root.iterdir())
    moved = external.rename(store.root / external.name)
    assert store.get(OTHER) is None
    before = cache_size(opened)
    assert before.size_bytes == item.stat().st_size
    assert len(before.errors) == 1
    assert clear_cache(opened) == CacheReport(0, before.errors)
    assert set(store.root.iterdir()) == {copied, moved}
