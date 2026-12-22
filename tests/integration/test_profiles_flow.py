from dataclasses import asdict, replace
from pathlib import Path

import pytest

from backend.ipc.project_commands import Session
from backend.models import Damaged, verified_paths
from backend.models.catalog import QWEN_4B
from backend.models.profiles import default_settings, runtime
from backend.project import open_project
from tests.integration.test_project_ipc import Client

pytest_plugins = ("tests.integration.test_project_ipc",)


# @verifies REQ-MDL-002
def test_profile_does_not_certify_local_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    settings = default_settings()
    directory = tmp_path / "RecapStudio/models" / settings.model.revision
    directory.mkdir(parents=True)
    pair = runtime(settings)
    (directory / pair.language.filename).write_bytes(b"partial")
    (directory / pair.mmproj.filename).write_bytes(b"wrong projector")
    assert runtime(settings) == pair
    with pytest.raises(Damaged):
        verified_paths(pair.model)
    mixed = replace(settings.model, revision=QWEN_4B.model.revision)
    with pytest.raises(ValueError, match=QWEN_4B.model.revision):
        runtime(replace(settings, model=mixed))


# @verifies REQ-MDL-004
# @verifies REQ-MDL-005
def test_profiles_on_incomplete_projects(client: Client, tmp_path: Path) -> None:
    path = tmp_path / "A"
    state = client.call("create", path=str(path), name="A", radiusSeconds=2)
    defaults = asdict(default_settings())
    assert state["analysis"] == defaults
    assert open_project(path).draft.analysis is None
    file = path / "project.json"
    before = file.read_bytes()
    state = client.call("refresh", inputRevision=state["inputRevision"])
    assert state["analysis"] == defaults
    legacy = {key: state[key] for key in ("film", "csv", "voiceDir", "radiusSeconds")}
    options = {
        key: state[key]
        for key in ("mode", "readingSpeed", "lineLimit", "audioStream", "allowSilent")
    }
    request = legacy | {"inputRevision": state["inputRevision"]}
    client.call("materials", **request, analysis=defaults, error="projectError")
    for bad in (
        None,
        defaults | {"extra": 1},
        defaults | {"reply_tokens": 8192},
        defaults | {"seed": False},
        defaults | {"model": defaults["model"] | {"revision": "main"}},
    ):
        client.call(
            "materials", **request, **options, analysis=bad, error="projectError"
        )
    assert file.read_bytes() == before
    custom = replace(default_settings(), model=QWEN_4B.model, sampling="fixed", seed=7)
    state = client.call("materials", **request, **options, analysis=asdict(custom))
    assert state["analysis"] == asdict(custom)
    for fields in (legacy, legacy | options):
        state = client.call("materials", inputRevision=state["inputRevision"], **fields)
        assert state["analysis"] == asdict(custom)
    assert open_project(path).draft.analysis == custom
    other = client.call("create", path=str(tmp_path / "B"), name="B", radiusSeconds=2)
    assert other["analysis"] == defaults
    assert client.call("open", path=str(path))["analysis"] == asdict(custom)


def test_snapshot_bound_to_session_and_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    session = Session()
    path = tmp_path / "A"
    state = session.execute(
        "create", {"path": str(path), "name": "A", "radiusSeconds": 2}
    )
    request = {"inputRevision": state["inputRevision"]}
    assert session.snapshot(request) is session.current
    with pytest.raises(ValueError):
        Session().snapshot(request)
    with pytest.raises(ValueError):
        session.snapshot(request | {"path": str(path)})
    refreshed = session.execute("refresh", request)
    with pytest.raises(ValueError):
        session.snapshot(request)
    file = path / "project.json"
    file.write_bytes(file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="изменился"):
        session.snapshot({"inputRevision": refreshed["inputRevision"]})
