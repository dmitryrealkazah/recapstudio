import json
import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest

from experiments.vertical import build


@pytest.fixture
def xml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "Профиль M1"
    home.mkdir()
    return build_in(home, monkeypatch)


def build_in(home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(home))
    result = build(
        {"inputRevision": "recapstudio:test:t27:v1"}, "m1", Event(), lambda _: None
    )
    assert result["event"] == "completed", result
    return Path(result["timelineFile"])


def run(xml: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "tests.integration.vertical.check",
            str(xml),
        ],
        check=False,
        capture_output=True,
        encoding="utf-8",
    )


def link_directory(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
        )
    else:
        link.symlink_to(target, target_is_directory=True)


def test_redirected_profile_not_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "Профиль M1"
    home.mkdir()
    alias = tmp_path / "Профиль через ссылку"
    link_directory(alias, home)
    xml = build_in(alias, monkeypatch)
    assert xml.parents[2] == (home / "RecapStudio-Test-T27").resolve(strict=True)
    result = run(xml)
    assert result.returncode == 0, result.stderr

    other = tmp_path / "Другой профиль"
    other.mkdir()
    link_directory(other / "RecapStudio-Test-T27", xml.parents[2])
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(other))
    result = run(xml)
    assert result.returncode == 1 and "Недопустимая ссылка" in result.stderr


def test_read_only_and_missing_film(xml: Path) -> None:
    root = xml.parents[2]

    def snapshot() -> dict[Path, tuple[int, bytes]]:
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes())
            for p in root.rglob("*")
            if p.is_file()
        }

    before = snapshot()
    result = run(xml)
    assert result.returncode == 0, result.stderr
    assert str(xml) in result.stdout
    assert snapshot() == before
    film = root / "film.mkv"
    film.unlink()
    result = run(xml)
    assert result.returncode == 1 and "film.mkv" in result.stderr
    assert not film.exists()


def test_wrong_media_or_interval(xml: Path) -> None:
    original = xml.read_bytes()
    wav = xml.with_name("narration.wav")
    for old, new, diagnostic in (
        ("<ntsc>FALSE", "<ntsc>TRUE", "rate/ntsc"),
        ("<start>76", "<start>75", "clipitem/start"),
        (wav.as_uri(), (xml.parents[2] / "reference.wav").as_uri(), "file/pathurl"),
    ):
        xml.write_bytes(original.replace(old.encode(), new.encode(), 1))
        result = run(xml)
        assert result.returncode == 1 and diagnostic in result.stderr, result
    xml.write_bytes(original)
    data = bytearray(wav.read_bytes())
    data[-1] ^= 1
    wav.write_bytes(data)
    result = run(xml)
    assert result.returncode == 1 and "PCM" in result.stderr


def test_foreign_or_inconsistent_report(xml: Path) -> None:
    path = xml.with_name("report.json")
    original = path.read_text("utf-8")
    for key, value, diagnostic in (
        ("build_id", "other", "build_id"),
        ("timeline_file", "other.xml", "timeline_file"),
        ("phrase_id", "004", "phrase_id"),
        ("reason", "", "reason"),
        ("start_timecode", "00:00:02:16", "начало пробела"),
        ("end_timecode", "01:00:03:00", "конец пробела"),
    ):
        report = json.loads(original)
        row = report if key in ("build_id", "timeline_file") else report["issues"][0]
        row[key] = value
        path.write_text(json.dumps(report), "utf-8")
        result = run(xml)
        assert result.returncode == 1 and diagnostic in result.stderr, result
