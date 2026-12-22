from pathlib import Path
from unittest.mock import Mock

import pytest

from backend import resolve
from backend.resolve import bridge


# @verifies REQ-OUT-008
def test_repeat_transfer_isolated_from_native_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(resolve, "__file__", str(tmp_path / "__init__.py"))
    script = tmp_path / "bridge.py"
    script.write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "os.write(1, b'not JSONL\\n')\n"
        "Path(sys.argv[1]).write_bytes(b'drt')\n"
        "Path(sys.argv[2]).write_text('ok')\n",
        encoding="utf-8",
    )
    first = resolve.transfer(tmp_path)
    first.write_bytes(b"old")
    second = resolve.transfer(tmp_path)
    assert first.read_bytes() == b"old"
    assert second.parent == tmp_path and second.read_bytes() == b"drt"
    script.write_text("import os; os._exit(7)", encoding="utf-8")
    with pytest.raises(RuntimeError, match="частичная передача"):
        resolve.transfer(tmp_path)
    assert capfd.readouterr().out == ""


def test_invalid_version_before_connect(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text('{"mode":"voice"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Отчёт не соответствует"):
        resolve.transfer(tmp_path)


def test_exclusive_between_processes(tmp_path: Path) -> None:
    with (
        bridge.exclusive_transfer(),
        pytest.raises(RuntimeError, match="Уже выполняется"),
    ):
        resolve.transfer(tmp_path)
    with pytest.raises(RuntimeError, match="report.json"):
        resolve.transfer(tmp_path)


# @verifies REQ-OUT-011
# @verifies REQ-OUT-012
@pytest.mark.parametrize("export", [True, False])
def test_export_requires_new_timeline_and_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, export: bool
) -> None:
    target = tmp_path / "new.drt"
    api = Mock()
    project = api.GetProjectManager().GetCurrentProject()
    project.GetTimelineCount.return_value = 0
    project.GetSetting.return_value = "25"
    pool = project.GetMediaPool()
    timeline = pool.CreateEmptyTimeline.return_value
    timeline.GetName.return_value = "new"
    timeline.Export.return_value = export
    monkeypatch.setattr(bridge, "read_build", lambda folder: Mock(rate=25))
    monkeypatch.setattr(bridge, "connect", lambda: api)
    monkeypatch.setattr(bridge, "populate", Mock())
    with pytest.raises(RuntimeError, match="частичная передача"):
        bridge.run(target)
    pool.CreateEmptyTimeline.assert_called_once_with("new")
    project.SetCurrentTimeline.assert_called_once_with(timeline)
    timeline.Export.assert_called_once_with(str(target), api.EXPORT_DRT)
