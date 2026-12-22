import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from backend.project import AudioTrack, Draft, create_project, open_project
from tests.integration.test_project import SETTINGS
from tests.integration.test_project_ipc import Client

pytest_plugins = ("tests.integration.test_project_ipc",)


def mkv(path: Path, count: int) -> None:
    args = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=32x32:d=0.2"]
    if count:
        args += ["-f", "lavfi", "-i", "sine=d=0.2"]
    args += ["-map", "0:v", "-c:v", "ffv1"]
    for _ in range(count):
        args += ["-map", "1:a"]
    if count:
        args += ["-c:a", "pcm_s16le", "-disposition:a:0", "0"]
    if count == 2:
        args += [
            "-metadata:s:a:1",
            "language=rus",
            "-metadata:s:a:1",
            "title=Дубляж",
            "-disposition:a:1",
            "default",
        ]
    subprocess.run([*args, str(path)], check=True)


# @verifies REQ-PRJ-004
# @verifies REQ-PRJ-005
def test_switch(client: Client, tmp_path: Path) -> None:
    path = str(tmp_path / "Проект")
    state = client.call("create", path=path, name="Ф", radiusSeconds=2)
    assert state["mode"] == "narration"
    assert state["audioStream"] is None and state["allowSilent"] is False
    fields: dict[str, Any] = {
        "film": str(tmp_path / "фильм.mkv"),
        "csv": "",
        "voiceDir": str(tmp_path / "диктор"),
        "radiusSeconds": 3,
    }
    opts: dict[str, Any] = {
        "mode": "subtitles",
        "readingSpeed": 13.5,
        "lineLimit": 20,
        "audioStream": 2,
        "allowSilent": False,
    }
    mkv(Path(fields["film"]), 2)
    client.call(
        "audioTracks", inputRevision=state["inputRevision"], film=fields["film"]
    )
    state = client.call(
        "materials", inputRevision=state["inputRevision"], **fields, **opts
    )
    assert state["unavailable"] == []
    restored = client.call("open", path=path)
    assert (fields | opts).items() <= restored.items()
    opts["mode"] = "narration"
    state = client.call(
        "materials", inputRevision=restored["inputRevision"], **fields, **opts
    )
    refreshed = client.call("refresh", inputRevision=state["inputRevision"])
    assert (fields | opts).items() <= refreshed.items()
    assert refreshed["unavailable"] == [fields["voiceDir"]]
    fields["film"] = str(tmp_path / "новый.mkv")
    mkv(Path(fields["film"]), 2)
    client.call(
        "audioTracks", inputRevision=refreshed["inputRevision"], film=fields["film"]
    )
    state = client.call(
        "materials", inputRevision=refreshed["inputRevision"], **fields, **opts
    )
    assert state["audioStream"] == 2
    fields["film"] = ""
    legacy = client.call("materials", inputRevision=state["inputRevision"], **fields)
    assert legacy["audioStream"] is None and legacy["readingSpeed"] == 13.5
    fields["voiceDir"] = "bad"
    opts.update(mode="subtitles", audioStream=None)
    switched = client.call(
        "materials", inputRevision=legacy["inputRevision"], **fields, **opts
    )
    assert switched["voiceDir"] == str(tmp_path / "диктор")
    assert switched["unavailable"] == []
    assert open_project(Path(path)).draft.voice_dir == tmp_path / "диктор"


# @verifies REQ-AUD-004
# @verifies REQ-AUD-005
@pytest.mark.parametrize("count", [0, 1])
def test_stale_selection(client: Client, tmp_path: Path, count: int) -> None:
    film = tmp_path / "film.mkv"
    state = client.call("create", path=str(tmp_path), name="A", radiusSeconds=2)
    request = {"inputRevision": state["inputRevision"], "film": str(film)}
    fields: dict[str, Any] = {
        **request,
        "csv": "",
        "voiceDir": "",
        "radiusSeconds": 2,
        "mode": "subtitles",
        "readingSpeed": 15,
        "lineLimit": 42,
        "audioStream": 1 if count else None,
        "allowSilent": not count,
    }
    client.call("materials", error="projectError", **fields)
    partial = client.call(
        "materials", **(fields | {"allowSilent": False, "audioStream": None})
    )
    assert partial["unavailable"] == [str(film)]
    mkv(film, count)
    restored = client.call("open", path=str(tmp_path))
    assert not restored["allowSilent"] and restored["audioStream"] is None
    fields["inputRevision"] = request["inputRevision"] = restored["inputRevision"]
    client.call("materials", error="projectError", **fields)
    client.call("audioTracks", **request)
    other = tmp_path / "replacement.mkv"
    mkv(other, count)
    original = film.stat().st_mtime_ns
    other.replace(film)
    os.utime(film, ns=(original, original + 2_000_000_000))
    client.call("materials", error="projectError", **fields)
    unchanged = open_project(tmp_path).draft
    assert not unchanged.allow_silent and unchanged.audio_stream is None
    client.call("audioTracks", **request)
    saved = client.call("materials", **fields)
    assert saved["allowSilent"] == fields["allowSilent"]
    assert saved["audioStream"] == fields["audioStream"]
    request["inputRevision"] = saved["inputRevision"]
    assert "audioChanged" not in client.call("audioTracks", **request)
    film.unlink()
    fields["inputRevision"] = saved["inputRevision"]
    fields["lineLimit"] = 35
    again = client.call("materials", **fields)
    assert again["lineLimit"] == 35
    assert again["unavailable"] == [str(film)]
    assert again["allowSilent"] == fields["allowSilent"]
    assert again["audioStream"] == fields["audioStream"]
    mkv(film, count)
    os.utime(film, ns=(original, original + 4_000_000_000))
    changed = client.call("refresh", inputRevision=again["inputRevision"])
    assert not changed["allowSilent"] and changed["audioStream"] is None


# @verifies REQ-AUD-004
# @verifies REQ-AUD-005
def test_direct_audio_selection(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    mkv(film, 1)
    draft = Draft("A", 2, film, mode="subtitles")
    invalid = (replace(draft, audio_stream=2), replace(draft, allow_silent=True))
    for choice in invalid:
        with pytest.raises(ValueError, match="дорожк"):
            create_project(tmp_path, choice)
        assert not (tmp_path / "project.json").exists()
    state = create_project(tmp_path, draft)
    for choice in invalid:
        with pytest.raises(ValueError, match="дорожк"):
            state.save(choice)
        assert state.refresh().draft == draft
    selected = state.save(replace(draft, audio_stream=1))
    with patch("backend.project.audio_tracks", side_effect=AssertionError):
        assert selected.refresh().draft.audio_stream == 1
        updated = selected.save(replace(draft, audio_stream=1, line_limit=25))
        assert updated.draft.audio_stream == 1
        missing = updated.save(
            replace(draft, film=tmp_path / "absent.mkv", allow_silent=True)
        )
        assert not missing.draft.allow_silent


# @verifies REQ-PRJ-005
# @verifies REQ-AUD-005
@pytest.mark.parametrize("count", [0, 1])
def test_audio_changed(client: Client, tmp_path: Path, count: int) -> None:
    film, other = tmp_path / "film.mkv", tmp_path / "other.mkv"
    mkv(film, count)
    mkv(other, count)
    state = client.call("create", path=str(tmp_path), name="A", radiusSeconds=2)
    request = {"inputRevision": state["inputRevision"], "film": str(film)}
    settings: dict[str, Any] = {
        "mode": "narration",
        "csv": "",
        "voiceDir": "",
        "radiusSeconds": 2,
        "readingSpeed": 15,
        "lineLimit": 42,
        "audioStream": 1 if count else None,
        "allowSilent": not count,
    }
    assert "audioChanged" not in client.call("audioTracks", **request)
    saved = client.call("materials", **request, **settings)
    request["inputRevision"] = saved["inputRevision"]
    assert "audioChanged" not in client.call("audioTracks", **request)
    original = film.stat().st_mtime_ns
    os.utime(film, ns=(original, original + 2_000_000_000))
    assert "audioChanged" not in client.call(
        "audioTracks", **(request | {"film": str(other)})
    )
    assert client.call("audioTracks", **request)["audioChanged"] is True
    settings["mode"] = "subtitles"
    confirmed = client.call("materials", **request, **settings)
    assert confirmed["allowSilent"] == settings["allowSilent"]
    assert confirmed["audioStream"] == settings["audioStream"]
    request["inputRevision"] = confirmed["inputRevision"]
    assert "audioChanged" not in client.call("audioTracks", **request)

    path = tmp_path / "project.json"
    data = json.loads(path.read_bytes())
    del data["project"]["_audio_source"]
    path.write_text(json.dumps(data), encoding="utf-8")
    unsigned = client.call("open", path=str(tmp_path))
    assert not unsigned["allowSilent"] and unsigned["audioStream"] is None
    request["inputRevision"] = unsigned["inputRevision"]
    client.call("materials", error="projectError", **request, **settings)
    assert client.call("audioTracks", **request)["audioChanged"] is True
    verified = client.call("materials", **request, **settings)
    assert verified["allowSilent"] == settings["allowSilent"]
    assert verified["audioStream"] == settings["audioStream"]
    # Автор вернулся к диктору, начал переключение на субтитры, но
    # отменил его до обработки ответа о замене фильма и изменил только CSV.
    settings["mode"] = "narration"
    request["inputRevision"] = verified["inputRevision"]
    narration = client.call("materials", **request, **settings)
    request["inputRevision"] = narration["inputRevision"]
    os.utime(film, ns=(original, original + 4_000_000_000))
    assert client.call("audioTracks", **request)["audioChanged"] is True
    settings["csv"] = str(tmp_path / "other.csv")
    cancelled = client.call("materials", **request, **settings)
    assert cancelled["csv"] == settings["csv"]
    assert not cancelled["allowSilent"] and cancelled["audioStream"] is None
    assert open_project(tmp_path).draft.audio_stream is None
    assert not open_project(tmp_path).draft.allow_silent


# @verifies REQ-PRJ-006
@pytest.mark.parametrize("count", [0, 1])
def test_hidden_probe_before_replacement(
    client: Client, tmp_path: Path, count: int
) -> None:
    film, other = tmp_path / "film.mkv", tmp_path / "other.mkv"
    mkv(film, count)
    mkv(other, 1 - count)
    draft = Draft(
        "A",
        2,
        film,
        mode="subtitles",
        audio_stream=1 if count else None,
        allow_silent=not count,
    )
    create_project(tmp_path, draft)
    state = client.call("open", path=str(tmp_path))
    request = {"inputRevision": state["inputRevision"], "film": str(film)}
    assert "audioChanged" not in client.call("audioTracks", **request)
    # Возврат к диктору локальный, до сохранения CSV ревизия не меняется.
    other.replace(film)
    csv = tmp_path / "new.csv"
    saved = client.call(
        "materials",
        **request,
        mode="narration",
        csv=str(csv),
        voiceDir="",
        radiusSeconds=2,
        readingSpeed=15,
        lineLimit=42,
        audioStream=state["audioStream"],
        allowSilent=state["allowSilent"],
    )
    assert saved["csv"] == str(csv) and saved["mode"] == "narration"
    assert saved["audioStream"] is None and not saved["allowSilent"]
    assert open_project(tmp_path).draft == Draft("A", 2, film, csv)


# @verifies REQ-PRJ-005
@pytest.mark.parametrize("count", [0, 1])
def test_reconfirmed_before_return_to_narration(
    client: Client, tmp_path: Path, count: int
) -> None:
    film = tmp_path / "film.mkv"
    mkv(film, count)
    draft = Draft(
        "A", 2, film, audio_stream=1 if count else None, allow_silent=not count
    )
    create_project(tmp_path, draft)
    state = client.call("open", path=str(tmp_path))
    request = {"inputRevision": state["inputRevision"], "film": str(film)}
    fields: dict[str, Any] = {
        **request,
        "mode": "narration",
        "csv": "",
        "voiceDir": "",
        "radiusSeconds": 2,
        "readingSpeed": 15,
        "lineLimit": 42,
        "audioStream": draft.audio_stream,
        "allowSilent": draft.allow_silent,
        "audioReconfirmed": True,
    }
    original = film.stat().st_mtime_ns
    os.utime(film, ns=(original, original + 2_000_000_000))
    client.call("materials", error="projectError", **fields)
    assert client.call("audioTracks", **request)["audioChanged"] is True
    for invalid in (
        {"audioReconfirmed": 1},
        {"audioReconfirmed": "true"},
        {"audioReconfirmed": None},
        {"audioStream": None, "allowSilent": False},
    ):
        client.call("materials", error="projectError", **(fields | invalid))
    os.utime(film, ns=(original, original + 4_000_000_000))
    client.call("materials", error="projectError", **fields)
    assert client.call("audioTracks", **request)["audioChanged"] is True
    saved = client.call("materials", **fields)
    assert saved["mode"] == "narration"
    assert saved["audioStream"] == draft.audio_stream
    assert saved["allowSilent"] == draft.allow_silent
    assert open_project(tmp_path).draft == draft
    request["inputRevision"] = saved["inputRevision"]
    assert "audioChanged" not in client.call("audioTracks", **request)
    os.utime(film, ns=(original, original + 6_000_000_000))
    assert client.call("audioTracks", **request)["audioChanged"] is True
    fields.update(request, audioReconfirmed=False)
    cancelled = client.call("materials", **fields)
    assert cancelled["audioStream"] is None and not cancelled["allowSilent"]


# @verifies REQ-SUB-001
# @verifies REQ-SUB-007
def test_strict_settings(client: Client, tmp_path: Path) -> None:
    state = client.call("create", path=str(tmp_path), name="A", radiusSeconds=2)
    assert (state["readingSpeed"], state["lineLimit"]) == (15, 42)
    fields: dict[str, Any] = {
        "inputRevision": state["inputRevision"],
        "film": str(tmp_path / "a.mkv"),
        "csv": "",
        "voiceDir": "",
        "radiusSeconds": 2,
    }
    opts = {
        "mode": "subtitles",
        "readingSpeed": 15,
        "lineLimit": 42,
        "audioStream": None,
        "allowSilent": False,
    }
    for key in opts:
        client.call(
            "materials",
            error="projectError",
            **fields,
            **{k: v for k, v in opts.items() if k != key},
        )
    for invalid in (
        {"readingSpeed": 0},
        {"readingSpeed": True},
        {"lineLimit": 1.5},
        {"lineLimit": -1},
        {"audioStream": False},
        {"allowSilent": 0},
        {"audioStream": 1, "allowSilent": True},
        {"mode": "unknown"},
    ):
        client.call("materials", error="projectError", **fields, **(opts | invalid))
    assert client.call("refresh", inputRevision=state["inputRevision"])["film"] == ""


# @verifies REQ-AUD-004
# @verifies REQ-RUN-004
def test_audio_tracks(client: Client, tmp_path: Path) -> None:
    film, csv = tmp_path / "фильм.mkv", tmp_path / "текст.csv"
    mkv(film, 2)
    csv.touch()
    state = client.call("create", path=str(tmp_path), name="A", radiusSeconds=2)
    path = tmp_path / "project.json"
    before = path.read_bytes()
    request = {"inputRevision": state["inputRevision"], "film": str(film)}
    assert client.call("audioTracks", **request) == {
        **request,
        "tracks": [
            {"index": 1, "language": "", "title": "", "isDefault": False},
            {"index": 2, "language": "rus", "title": "Дубляж", "isDefault": True},
        ],
    }
    assert path.read_bytes() == before
    client.call(
        "materials",
        **request,
        csv=str(csv),
        voiceDir="",
        radiusSeconds=2,
        mode="subtitles",
        readingSpeed=15,
        lineLimit=42,
        audioStream=None,
        allowSilent=False,
    )
    client.call("audioTracks", error="projectError", **request)
    draft = open_project(tmp_path).draft
    with patch("subprocess.run", wraps=subprocess.run) as probe:
        assert draft.require_subtitles() == AudioTrack(2, "rus", "Дубляж", True)
        assert probe.call_count == 1
        args = probe.call_args.args[0]
        assert "-show_frames" not in args and "-show_packets" not in args
    assert replace(draft, audio_stream=1).require_subtitles() == AudioTrack(
        1, "", "", False
    )
    with pytest.raises(ValueError, match="дорожки 0"):
        replace(draft, audio_stream=0).require_subtitles()
    with pytest.raises(ValueError, match="есть звук"):
        replace(draft, allow_silent=True).require_subtitles()
    single = tmp_path / "одна.mkv"
    mkv(single, 1)
    assert replace(draft, film=single).require_subtitles() == AudioTrack(
        1, "", "", False
    )


# @verifies REQ-AUD-005
# @verifies REQ-PRJ-006
def test_silent_film(client: Client, tmp_path: Path) -> None:
    film, csv = tmp_path / "без звука.mkv", tmp_path / "текст.csv"
    mkv(film, 0)
    csv.touch()
    state = client.call("create", path=str(tmp_path), name="A", radiusSeconds=2)
    request = {"inputRevision": state["inputRevision"], "film": str(film)}
    assert client.call("audioTracks", **request)["tracks"] == []
    draft = Draft("A", 2, film, csv, tmp_path, SETTINGS)
    assert replace(draft, line_limit=0, reading_speed=0).require_project().film == film
    with pytest.raises(ValueError, match="С субтитрами"):
        draft.require_subtitles()
    with pytest.raises(ValueError, match="Подтвердите"):
        replace(draft, mode="subtitles").require_subtitles()
    saved = client.call(
        "materials",
        **request,
        csv=str(csv),
        voiceDir="",
        radiusSeconds=2,
        mode="subtitles",
        readingSpeed=15,
        lineLimit=42,
        audioStream=None,
        allowSilent=True,
    )
    confirmed = open_project(tmp_path).draft
    assert confirmed.require_subtitles() is None
    film.write_bytes(b"not matroska")
    client.call(
        "audioTracks",
        inputRevision=saved["inputRevision"],
        film=str(film),
        error="projectError",
    )
    with pytest.raises(ValueError, match="FFprobe"):
        confirmed.require_subtitles()


# @verifies REQ-PRJ-001
# @verifies REQ-PRJ-002
def test_partial_subtitles(client: Client, tmp_path: Path) -> None:
    state = client.call("create", path=str(tmp_path), name="A", radiusSeconds=2)
    film = tmp_path / "а.mkv"
    client.call(
        "materials",
        inputRevision=state["inputRevision"],
        film=str(film),
        csv="",
        voiceDir=str(tmp_path / "hidden"),
        radiusSeconds=2,
        mode="subtitles",
        readingSpeed=15,
        lineLimit=42,
        audioStream=None,
        allowSilent=False,
    )
    assert client.call("open", path=str(tmp_path))["unavailable"] == [str(film)]
    draft = open_project(tmp_path).draft
    with pytest.raises(ValueError, match="MKV и CSV"):
        draft.require_subtitles()
    with pytest.raises(ValueError, match="Недоступны"):
        replace(draft, csv=tmp_path / "a.csv").require_subtitles()
