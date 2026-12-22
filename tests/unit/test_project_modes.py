import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.project import AudioProbe, AudioTrack, Draft, create_project, open_project


# @verifies REQ-PRJ-004
def test_legacy_defaults(tmp_path: Path) -> None:
    created = create_project(tmp_path, Draft("Серия", 2))
    data = json.loads(created.path.read_bytes())
    for key in ("mode", "reading_speed", "line_limit", "audio_stream", "allow_silent"):
        del data["project"][key]
    created.path.write_text(json.dumps(data), encoding="utf-8")
    draft = open_project(tmp_path).draft
    assert draft == created.draft
    assert draft.mode == "narration"
    assert (draft.reading_speed, draft.line_limit) == (15, 42)
    assert draft.audio_stream is None and not draft.allow_silent


# @verifies REQ-SUB-001
# @verifies REQ-SUB-007
@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "other"),
        ("mode", None),
        ("reading_speed", True),
        ("reading_speed", 0),
        ("reading_speed", -1),
        ("reading_speed", float("inf")),
        ("reading_speed", float("nan")),
        ("reading_speed", "15"),
        ("line_limit", 42.0),
        ("line_limit", False),
        ("line_limit", 0),
        ("line_limit", -1),
        ("audio_stream", True),
        ("audio_stream", -1),
        ("audio_stream", 1.0),
        ("allow_silent", 1),
    ],
)
def test_invalid_saved_settings(tmp_path: Path, field: str, value: object) -> None:
    state = create_project(tmp_path, Draft("A", 2, tmp_path / "film.mkv"))
    data = json.loads(state.path.read_bytes())
    data["project"][field] = value
    state.path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        open_project(tmp_path)


# @verifies REQ-PRJ-006
# @verifies REQ-RUN-004
def test_hidden_directory_not_touched(tmp_path: Path) -> None:
    voice = tmp_path / "voice"
    film, csv = tmp_path / "film.mkv", tmp_path / "text.csv"
    film.touch()
    csv.touch()
    draft = Draft("A", 2, film, csv, voice, mode="subtitles")
    original = Path.resolve

    def resolve(path: Path, strict: bool = False) -> Path:
        assert path != voice
        return original(path, strict)

    with (
        patch.object(Path, "resolve", resolve),
        patch("backend.project.video._probe", side_effect=AssertionError),
        patch("os.scandir", wraps=os.scandir) as scan,
    ):
        state = create_project(tmp_path, draft)
        state.save(draft)
        restored = open_project(tmp_path)
        assert not restored.unavailable
        assert restored.draft == draft
        with pytest.raises(ValueError, match="диктором"):
            draft.require_project()
        with patch(
            "backend.project.audio_tracks", return_value=(AudioTrack(3, "", "", False),)
        ):
            assert draft.require_subtitles() == AudioTrack(3, "", "", False)
        assert all(call.args[0] != voice for call in scan.call_args_list)


# @verifies REQ-PRJ-005
@pytest.mark.parametrize("index,silent", [(0, False), (None, True)])
def test_replace_film(tmp_path: Path, index: int | None, silent: bool) -> None:
    draft = Draft("A", 1, tmp_path / "a.mkv", audio_stream=index, allow_silent=silent)
    (tmp_path / "a.mkv").touch()
    tracks = () if silent else (AudioTrack(0, "", "", True),)
    with patch("backend.project.audio_tracks", return_value=tracks):
        state = create_project(tmp_path, draft)
    state.save(replace(draft, film=tmp_path / "b.mkv"))
    reopened = open_project(tmp_path).draft
    assert reopened.audio_stream is None and not reopened.allow_silent


# @verifies REQ-AUD-005
def test_unsigned_consent(tmp_path: Path) -> None:
    film = tmp_path / "missing.mkv"
    state = create_project(
        tmp_path, Draft("A", 1, film, mode="subtitles", allow_silent=True)
    )
    assert not state.draft.allow_silent
    film.touch()
    assert not state.refresh().draft.allow_silent
    data = json.loads(state.path.read_bytes())
    data["project"]["allow_silent"] = True
    state.path.write_text(json.dumps(data), encoding="utf-8")
    assert not open_project(tmp_path).draft.allow_silent


# @verifies REQ-AUD-004
def test_changed_during_probe(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.touch()

    def substitute(path: Path) -> tuple[AudioTrack, ...]:
        path.write_bytes(b"other")
        return ()

    with (
        patch("backend.project.audio_tracks", side_effect=substitute),
        pytest.raises(ValueError, match="Фильм изменился"),
    ):
        AudioProbe.read(film)


# @verifies REQ-PRJ-005
# @verifies REQ-AUD-005
@pytest.mark.parametrize("index,silent", [(1, False), (None, True)])
def test_replace_in_place(tmp_path: Path, index: int | None, silent: bool) -> None:
    film, csv = tmp_path / "a.mkv", tmp_path / "text.csv"
    film.touch()
    csv.touch()
    draft = Draft(
        "A", 1, film, csv, mode="subtitles", audio_stream=index, allow_silent=silent
    )
    tracks = () if silent else (AudioTrack(1, "", "", True),)
    with patch("backend.project.audio_tracks", return_value=tracks):
        saved = create_project(tmp_path, draft)
    film.unlink()
    assert saved.refresh().draft == draft
    film.write_bytes(b"replacement")
    with (
        patch("backend.project.audio_tracks", return_value=()),
        pytest.raises(ValueError, match="Фильм изменился"),
    ):
        saved.draft.require_subtitles()
    refreshed = saved.refresh().draft
    assert refreshed.audio_stream is None and not refreshed.allow_silent
    with patch("backend.project.audio_tracks", side_effect=AssertionError):
        assert saved.save(replace(draft, line_limit=30)).draft == replace(
            refreshed, line_limit=30
        )


# @verifies REQ-AUD-004
def test_first_when_no_default(tmp_path: Path) -> None:
    film, csv = tmp_path / "a.mkv", tmp_path / "text.csv"
    film.touch()
    csv.touch()
    draft = Draft("A", 1, film, csv, mode="subtitles")
    tracks = (AudioTrack(0, "", "", False), AudioTrack(3, "", "", False))
    with patch("backend.project.audio_tracks", return_value=tracks):
        assert draft.require_subtitles() == tracks[0]
        assert replace(draft, audio_stream=3).require_subtitles() == tracks[1]


# @verifies REQ-AUD-005
@pytest.mark.parametrize("streams", [None, {}, [None], [{}], [{"index": True}]])
def test_bad_probe_is_not_silence(tmp_path: Path, streams: object) -> None:
    film, csv = tmp_path / "a.mkv", tmp_path / "text.csv"
    film.touch()
    csv.touch()
    draft = Draft("A", 1, film, csv, mode="subtitles", allow_silent=True)
    with (
        patch("backend.project.video._probe", return_value={"streams": streams}),
        pytest.raises((ValueError, TypeError), match="FFprobe"),
    ):
        draft.require_subtitles()
