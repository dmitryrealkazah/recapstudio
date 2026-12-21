import hashlib
import json
import os
import subprocess
import sys
import wave
import xml.etree.ElementTree as ET
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from backend.contracts import BuildReport, ipc
from backend.export import export_build
from experiments.vertical import build

PARAMS: dict[str, object] = {"inputRevision": "recapstudio:test:t27:v1"}


def _check_xml(xml: Path) -> None:
    # @verifies REQ-OUT-001
    # @verifies REQ-OUT-002
    tree = ET.parse(xml)
    root = xml.parents[2]
    assert tree.getroot().attrib["version"] == "5"
    assert tree.findtext("sequence/timecode/string") == "01:00:00:00"
    assert tree.findtext("sequence/timecode/displayformat") == "NDF"
    assert tree.findtext("sequence/rate/timebase") == "25"
    clips = tree.findall(".//video/track/clipitem")
    assert clips[0].findtext("file/pathurl") == (root / "film.mkv").as_uri()
    assert all(c.find("file[@id='film']") is not None for c in clips)
    # @verifies REQ-EDIT-010
    # @verifies REQ-EDIT-005
    assert [[c.findtext(k) for k in ("start", "end", "in", "out")] for c in clips] == [
        ["0", "51", "50", "101"],
        ["51", "66", "0", "15"],
        ["76", "101", "15", "40"],
    ]

    # @verifies REQ-OUT-003
    # @verifies REQ-AUD-003
    wav = xml.with_name("narration.wav")
    (audio,) = tree.findall(".//audio/track/clipitem")
    assert audio.findtext("file/pathurl") == wav.as_uri()
    assert (audio.findtext("start"), audio.findtext("end")) == ("0", "101")
    with (
        wave.open(str(wav)) as actual,
        wave.open(str(root / "reference.wav")) as expected,
    ):
        assert actual.getnframes() == 192384
        assert actual.readframes(192384) == expected.readframes(192384)


# @verifies REQ-RUN-003
def test_native_entry_point(tmp_path: Path) -> None:
    home = tmp_path / "Тест профиля"
    home.mkdir()
    root = home / "RecapStudio-Test-T27"
    with subprocess.Popen(
        [sys.executable, "-X", "utf8", "-u", "-m", "backend"],
        env={**os.environ, "HOME": str(home), "USERPROFILE": str(home)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ) as child:

        def read() -> dict[str, Any]:
            assert child.stdout
            message: dict[str, Any] = json.loads(child.stdout.readline())
            return message

        def call(method: str, params: dict[str, object]) -> dict[str, Any]:
            assert child.stdin
            command = ipc.Command(
                type="command", method=method, requestId=method, params=params
            )
            print(json.dumps(command), file=child.stdin, flush=True)
            reply = read()
            assert reply["requestId"] == method
            return reply

        def run() -> dict[str, Any]:
            attempt = call("build", PARAMS)["result"]["runId"]
            while True:
                event = read()
                assert event["runId"] == attempt
                if event["event"] != "progress":
                    return event

        try:
            hello = call("hello", {"protocolVersion": 1})
            assert hello["result"]["protocolVersion"] == 1
            rejected: list[dict[str, object]] = [
                {},
                {"inputRevision": "v1"},
                {**PARAMS, "path": str(home)},
            ]
            for params in rejected:
                assert call("build", params)["error"]["code"] == "notImplemented"
                assert not root.exists()
            first = run()
            assert first["event"] == "completed", first
            xml = Path(first["timelineFile"])
            assert xml == root / "exports" / first["buildId"] / "timeline.xml"
            _check_xml(xml)
            report = json.loads(xml.with_name("report.json").read_text("utf-8"))
            assert report["build_id"] == first["buildId"]
            assert report["timeline_file"] == str(xml)
            assert report["gap_frames"] == 10
            assert report["issues"][0]["start_timecode"] == "01:00:02:16"
            assert report["issues"][0]["end_timecode"] == "01:00:03:01"
            recording = root / "voice" / "004.mp3"
            original = recording.read_bytes()
            recording.unlink()
            failure = run()
            assert failure["event"] == "failed"
            assert failure["error"]["stage"] == "voice"
            assert failure["error"]["phraseId"] == "004"
            assert failure["error"]["message"] == "Не найден файл озвучки 004.mp3."
            assert "buildId" not in failure and "timelineFile" not in failure
            assert not recording.exists()
            assert list(xml.parents[1].iterdir()) == [xml.parent]
            _check_xml(xml)
            recording.write_bytes(original)
            film = root / "film.mkv"
            marker = root / ".t27-film.sha256"
            digest = hashlib.sha256(film.read_bytes()).hexdigest()
            assert marker.read_text("ascii") == digest
            film.write_bytes(b"")
            failure = run()
            assert failure["event"] == "failed"
            assert failure["error"]["stage"] == "materials"
            assert "film.mkv" in failure["error"]["message"]
            assert "buildId" not in failure and "timelineFile" not in failure
            assert film.read_bytes() == b""
            assert marker.read_text("ascii") == digest
            assert list(xml.parents[1].iterdir()) == [xml.parent]
        finally:
            rest, _ = child.communicate(timeout=10)
            assert not rest and child.returncode == 0


# @verifies REQ-RUN-003
@pytest.mark.parametrize("case", ["missing_marker", "root_link", "film_link"])
def test_refuse_foreign_materials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / "RecapStudio-Test-T27"
    first = build(PARAMS, "r1", Event(), lambda _: None)
    assert first["event"] == "completed"
    folder = root
    try:
        if case == "missing_marker":
            (root / ".t27-film.sha256").unlink()
        elif case == "root_link":
            folder = root.rename(tmp_path / "Чужая папка")
            root.symlink_to(folder, target_is_directory=True)
        else:
            film = root / "film.mkv"
            target = film.rename(tmp_path / "Другой фильм.mkv")
            film.symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows не разрешает создание символических ссылок")
        raise

    before = set(folder.rglob("*"))
    stages: list[str] = []
    result = build(PARAMS, "r2", Event(), lambda e: stages.append(e["stage"]))
    assert result["event"] == "failed"
    assert result["error"]["stage"] == "materials"
    assert stages == ["materials"]
    assert set(folder.rglob("*")) == before
    assert (root / "film.mkv").is_file()


def test_stop_before_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    stop = Event()
    stages: list[str] = []

    def receive(event: ipc.Progress) -> None:
        stages.append(event["stage"])
        if event["stage"] == "edit":
            stop.set()

    result = build(PARAMS, "r", stop, receive)
    assert result["event"] == "stopped"
    assert stages == ["materials", "voice", "edit"]
    assert not (tmp_path / "RecapStudio-Test-T27" / "exports").exists()


def test_stop_after_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    stop = Event()

    def publish(*args: Any, **kwargs: Any) -> BuildReport:
        report = export_build(*args, **kwargs)
        stop.set()
        return report

    monkeypatch.setattr("experiments.vertical.export_build", publish)
    result = build(PARAMS, "r", stop, lambda _: None)
    assert result["event"] == "completed"
    assert stop.is_set()
    assert Path(result["timelineFile"]).is_file()
