import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.ipc.project_commands import Session
from backend.project import Draft, create_project
from tests.integration.test_project_ipc import Client

pytest_plugins = ("tests.integration.test_project_ipc",)


def _project(root: Path, fps: str = "25", speed: float = 10) -> Draft:
    root.mkdir(exist_ok=True)
    film = root / "без звука.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=s=32x32:r={fps}:d=1",
            "-c:v",
            "ffv1",
            str(film),
        ],
        check=True,
    )
    csv = root / "реплики.csv"
    csv.write_text(
        "id;time;text\n01;00:00:00.999;Анна ждёт. Да!\n1;00:00:00.000;Нет.",
        encoding="utf-8-sig",
    )
    draft = Draft(
        "Серия",
        2,
        film,
        csv,
        root / "нет записей",
        mode="subtitles",
        reading_speed=speed,
        line_limit=5,
    )
    return create_project(root, draft).draft


def _snapshot(root: Path) -> dict[Path, bytes | None]:
    return {
        path: path.read_bytes() if path.is_file() else None for path in root.rglob("*")
    }


# @verifies REQ-PRJ-006
# @verifies REQ-TEXT-003
def test_preview(client: Client, tmp_path: Path) -> None:
    _project(tmp_path)
    revision = client.call("open", path=str(tmp_path))["inputRevision"]
    before = _snapshot(tmp_path)
    result = client.call("subtitlePreview", inputRevision=revision)
    assert _snapshot(tmp_path) == before
    assert result["inputRevision"] == revision and result["fps"] == "25"
    first, last = result["phrases"]
    # @verifies REQ-TEXT-002
    # @verifies REQ-TEXT-005
    assert [(p["phraseId"], p["anchorMs"], p["text"]) for p in (first, last)] == [
        ("01", 999, "Анна ждёт. Да!"),
        ("1", 0, "Нет."),
    ]
    # @verifies REQ-SUB-001
    assert [(p["startFrame"], p["endFrame"]) for p in (first, last)] == [
        (0, 35),
        (35, 60),
    ]
    # @verifies REQ-SUB-004
    # @verifies REQ-SUB-007
    assert first["cues"] == [
        {"text": "Анна\nждёт.", "startFrame": 0, "endFrame": 27, "warnings": []},
        {
            "text": "Да!",
            "startFrame": 27,
            "endFrame": 35,
            "warnings": ["Показ менее одной секунды"],
        },
    ]
    assert last["cues"] == [
        {"text": "Нет.", "startFrame": 35, "endFrame": 60, "warnings": []}
    ]


# @verifies REQ-SUB-008
@pytest.mark.parametrize("rate", ["24000/1001", "2997/125"])
def test_fractional(client: Client, tmp_path: Path, rate: str) -> None:
    draft = _project(tmp_path, rate, speed=1)
    assert draft.csv
    draft.csv.write_text(
        "id;time;text\n1;00:00:00.000;" + "а" * 124 + "\n2;00:00:00.000;я",
        encoding="utf8",
    )
    revision = client.call("open", path=str(tmp_path))["inputRevision"]
    result = client.call("subtitlePreview", inputRevision=revision)
    assert result["fps"] == "24000/1001"
    phrases = result["phrases"]
    assert isinstance(phrases, list)
    # На сетке источника 2997/125 последняя граница дала бы ровно 2997.
    assert [(p["startFrame"], p["endFrame"]) for p in phrases] == [
        (0, 2973),
        (2973, 2998),
    ]


# @verifies REQ-UI-006
# @verifies REQ-TEXT-004
def test_reread(client: Client, tmp_path: Path) -> None:
    csv = _project(tmp_path).csv
    assert csv
    rev = client.call("open", path=str(tmp_path))["inputRevision"]
    assert (
        client.call("subtitlePreview", inputRevision=rev)["phrases"][0]["endFrame"]
        == 35
    )
    csv.write_text(
        "id;time;text\n1;00:00:01.000;Да\n1;00:00:00.000;Нет", encoding="utf8"
    )
    error = client.call("subtitlePreview", inputRevision=rev, error="projectError")
    assert "Строка 2: ID 1: Метка за пределами фильма" in error["message"]
    assert "Строка 3: ID 1: Повторный ID" in error["message"]
    csv.write_text("id;time;text\n1;00:00:00.000;Да", encoding="utf8")
    fresh = client.call("refresh", inputRevision=rev)["inputRevision"]
    client.call("subtitlePreview", inputRevision=rev, error="projectError")
    client.call(
        "subtitlePreview", inputRevision=fresh, csv=str(csv), error="projectError"
    )
    (phrase,) = client.call("subtitlePreview", inputRevision=fresh)["phrases"]
    assert (phrase["phraseId"], phrase["text"], phrase["endFrame"]) == ("1", "Да", 25)


@pytest.mark.parametrize(
    "mode,reason", [("narration", "С субтитрами"), ("subtitles", "MKV и CSV")]
)
def test_incomplete(client: Client, tmp_path: Path, mode: str, reason: str) -> None:
    create_project(tmp_path, Draft("Серия", 2, mode=mode))
    rev = client.call("open", path=str(tmp_path))["inputRevision"]
    error = client.call("subtitlePreview", inputRevision=rev, error="projectError")
    assert reason in error["message"]


def test_replaced_project(client: Client, tmp_path: Path) -> None:
    _project(tmp_path)
    rev = client.call("open", path=str(tmp_path))["inputRevision"]
    other = create_project(tmp_path / "другой", Draft("Другой", 2))
    other.path.replace(tmp_path / "project.json")
    error = client.call("subtitlePreview", inputRevision=rev, error="projectError")
    assert "Проект изменился" in error["message"]


def test_only_video_metadata(tmp_path: Path) -> None:
    film = _project(tmp_path).film
    assert film
    session = Session()
    session.execute("open", {"path": str(tmp_path)})
    request: dict[str, object] = {"inputRevision": session.revision}
    with patch("subprocess.run", wraps=subprocess.run) as probe:
        assert session.execute("subtitlePreview", request)["fps"] == "25"
        assert probe.call_count == 1
        args = probe.call_args.args[0]
        assert "V:0" in args
        assert "-show_frames" not in args and "-show_packets" not in args

    replacement = _project(tmp_path / "новый", "24000/1001").film
    assert replacement
    replacement.replace(film)
    assert session.execute("subtitlePreview", request)["fps"] == "24000/1001"


@pytest.mark.parametrize(
    "rate,speed,reason",
    [("25", 1e-20, "скорость чтения"), ("30", 10, "Неподдерживаемая частота 30")],
)
def test_invalid_timing(
    client: Client, tmp_path: Path, rate: str, speed: float, reason: str
) -> None:
    _project(tmp_path, rate, speed)
    rev = client.call("open", path=str(tmp_path))["inputRevision"]
    error = client.call("subtitlePreview", inputRevision=rev, error="projectError")
    assert reason in error["message"]
