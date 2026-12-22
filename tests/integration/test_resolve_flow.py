import json
import shutil
import subprocess
import wave
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, call
from uuid import uuid4

import pytest

from backend.export.subtitles import _srt
from backend.resolve import bridge
from backend.subtitles import Cue, PhraseLayout


@pytest.fixture(scope="module")
def film(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_film(tmp_path_factory.mktemp("resolve"), Fraction(25))


def make_film(folder: Path, fps: Fraction) -> Path:
    if not shutil.which("ffmpeg"):
        pytest.skip("Нужен FFmpeg")
    path = folder / "Фильм 1.mkv"
    duration = "3" if fps == 25 else "3.003"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=64x64:r={fps}:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=48000:cl=stereo:d={duration}",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    return path


def version(tmp_path: Path, film: Path, sound: bool, fps: Fraction) -> Path:
    folder = tmp_path / uuid4().hex
    folder.mkdir()
    cue = Cue("Ёж\nи ёлка", 0, 50, ())
    phrase = PhraseLayout("1", 0, 50, 50, (cue,), Fraction(2), Fraction(2))
    data = _srt((phrase,), fps)
    (folder / "captions.srt").write_bytes(data)
    if sound:
        with wave.open(str(folder / "film.wav"), "wb") as wav:
            wav.setparams((2, 2, 48000, 0, "NONE", ""))
            samples = 75 * 1920 if fps == 25 else 72 * 2002
            wav.writeframes(bytes(samples * 4))
    report = {
        "mode": "subtitles",
        "build_id": folder.name,
        "film": str(film),
        "film_size": film.stat().st_size,
        "film_mtime_ns": film.stat().st_mtime_ns,
        "fps": {"numerator": fps.numerator, "denominator": fps.denominator},
        "duration_frames": 50,
        "srt_sha256": sha256(data).hexdigest(),
        "audio_track": {"index": 1} if sound else None,
        "clips": [
            {"source": {"start": 30, "end": 50}, "timeline": {"start": 0, "end": 20}},
            {"source": {"start": 0, "end": 10}, "timeline": {"start": 25, "end": 35}},
        ],
        "phrases": [
            {"phrase_id": "1", "start_frame": 0, "end_frame": 50, "cues": [vars(cue)]}
        ],
    }
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return folder / "result.drt"


def media(path: Path) -> Mock:
    item = Mock()
    item.GetName.return_value = path.stem if path.suffix == ".srt" else path.name
    item.GetClipProperty.return_value = str(path)
    return item


def clip(item: Mock, start: int, end: int, first: int) -> Mock:
    result = Mock()
    result.GetMediaPoolItem.return_value = item
    result.GetStart.return_value = start
    result.GetEnd.return_value = end
    result.GetLeftOffset.return_value = first
    return result


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Mock:
    resolve = Mock()
    monkeypatch.setattr(bridge, "connect", lambda: resolve)
    project = resolve.GetProjectManager().GetCurrentProject()
    project.GetSetting.return_value = "25"
    project.GetTimelineCount.return_value = 1
    pool = project.GetMediaPool()
    timeline = pool.CreateEmptyTimeline.return_value
    timeline.GetSetting.side_effect = project.GetSetting
    project.GetCurrentTimeline.return_value = timeline
    timeline.GetName.return_value = "result"
    timeline.GetStartTimecode.return_value = "01:00:00:00"
    timeline.GetStartFrame.return_value = 90000
    timeline.GetTrackCount.return_value = 1
    resolve.reset_mock()
    return resolve


# @verifies REQ-OUT-001
# @verifies REQ-OUT-002
@pytest.mark.parametrize(
    ("sound", "fps", "origin"),
    [
        (True, Fraction(25), 90000),
        (False, Fraction(25), 90000),
        (True, Fraction(24000, 1001), 86400),
    ],
)
def test_timeline(
    tmp_path: Path, api: Mock, sound: bool, fps: Fraction, origin: int
) -> None:
    film = make_film(tmp_path, fps)
    target = version(tmp_path, film, sound, fps)
    project = api.GetProjectManager().GetCurrentProject()
    project.GetSetting.return_value = "25" if fps == 25 else "23.976"
    pool = project.GetMediaPool()
    timeline = pool.CreateEmptyTimeline.return_value
    timeline.GetStartFrame.return_value = origin
    caps, video, audio = (
        media(target.parent / "captions.srt"),
        media(film),
        media(target.parent / "film.wav"),
    )
    pool.ImportMedia.side_effect = [[caps], [video], [audio]]
    pictures = [
        clip(video, origin, origin + 20, 30),
        clip(video, origin + 25, origin + 35, 0),
    ]
    sounds = (
        [clip(audio, origin, origin + 20, 30), clip(audio, origin + 25, origin + 35, 0)]
        if sound
        else []
    )
    subtitle = clip(caps, origin, origin + 50, 0)
    subtitle.GetName.return_value = "Ёж\u2028и ёлка"
    timeline.GetItemListInTrack.side_effect = [pictures, sounds, [subtitle]]
    timeline.GetEndFrame.return_value = origin + 50
    timeline.Export.side_effect = lambda path, fmt: Path(path).write_bytes(b"DRT")
    bridge.run(target)
    pool.CreateEmptyTimeline.assert_called_once_with("result")
    project.SetCurrentTimeline.assert_called_once_with(timeline)
    project.GetTimelineByIndex.return_value.Export.assert_not_called()
    expected = [call([caps])]
    for kind, item in [(1, video), (2, audio)][: 2 if sound else 1]:
        expected.append(
            call(
                [
                    {
                        "mediaPoolItem": item,
                        "mediaType": kind,
                        "trackIndex": 1,
                        "recordFrame": origin,
                        "startFrame": 30,
                        "endFrame": 50,
                    },
                    {
                        "mediaPoolItem": item,
                        "mediaType": kind,
                        "trackIndex": 1,
                        "recordFrame": origin + 25,
                        "startFrame": 0,
                        "endFrame": 10,
                    },
                ]
            )
        )
    assert pool.AppendToTimeline.call_args_list == expected
    check_links(timeline, pictures, sounds)
    check_export(api, timeline, target)


# @verifies REQ-AUD-006
def check_links(timeline: Mock, pictures: list[Mock], sounds: list[Mock]) -> None:
    assert timeline.SetClipsLinked.call_args_list == [
        call([pictures[i], sound], True) for i, sound in enumerate(sounds)
    ]


# @verifies REQ-OUT-012
# @verifies REQ-OUT-008
def check_export(api: Mock, timeline: Mock, target: Path) -> None:
    timeline.Export.assert_called_once_with(str(target), api.EXPORT_DRT)
    assert target.read_bytes() == b"DRT"
    with pytest.raises(RuntimeError, match="занято"):
        bridge.run(target)
    timeline.Export.assert_called_once()


# @verifies REQ-OUT-011
def test_wrong_rate_or_changed_film(tmp_path: Path, film: Path, api: Mock) -> None:
    target = version(tmp_path, film, False, Fraction(24000, 1001))
    project = api.GetProjectManager().GetCurrentProject()
    with pytest.raises(RuntimeError, match="23.976"):
        bridge.run(target)
    report = target.parent / "report.json"
    raw = json.loads(report.read_bytes())
    raw["film_mtime_ns"] -= 1
    report.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="MKV изменился"):
        bridge.run(target)
    project.GetMediaPool.assert_not_called()


@pytest.mark.parametrize("file", ["captions.srt", "film.wav", "report.json"])
def test_damaged_version(tmp_path: Path, film: Path, api: Mock, file: str) -> None:
    target = version(tmp_path, film, True, Fraction(25))
    path = target.parent / file
    data = path.read_bytes()
    if file == "report.json":
        report = json.loads(data)
        report["phrases"][0]["cues"][0]["text"] = "Другой текст"
        path.write_text(json.dumps(report), encoding="utf-8")
    else:
        path.write_bytes(data[:-1])
    with pytest.raises(ValueError):
        bridge.run(target)
    api.GetProjectManager.assert_not_called()


# @verifies REQ-OUT-009
@pytest.mark.parametrize("fault", ["text", "switch", "import"])
def test_partial(tmp_path: Path, film: Path, api: Mock, fault: str) -> None:
    target = version(tmp_path, film, False, Fraction(24000, 1001))
    project = api.GetProjectManager().GetCurrentProject()
    project.GetSetting.return_value = "23.976"
    pool = project.GetMediaPool()
    timeline = pool.CreateEmptyTimeline.return_value
    timeline.GetStartFrame.return_value = 86400
    caps, video = media(target.parent / "captions.srt"), media(film)
    pool.ImportMedia.side_effect = [[caps], [caps if fault == "import" else video]]
    if fault == "switch":
        project.GetCurrentTimeline.return_value = Mock()
    subtitle = clip(caps, 86400, 86450, 0)
    subtitle.GetName.return_value = "не тот текст"
    timeline.GetItemListInTrack.side_effect = [
        [clip(video, 86400, 86420, 30), clip(video, 86425, 86435, 0)],
        [],
        [subtitle],
    ]
    timeline.GetEndFrame.return_value = 86450
    with pytest.raises(RuntimeError, match="частичная передача") as error:
        bridge.run(target)
    if fault == "text":
        assert "субтитры" in str(error.value)
        assert pool.AppendToTimeline.call_args_list[0] == call([caps])
    else:
        pool.AppendToTimeline.assert_not_called()
    timeline.Export.assert_not_called()


@pytest.mark.parametrize("switch", ["project", "timeline"])
def test_switch_after_captions(
    tmp_path: Path, film: Path, api: Mock, switch: str
) -> None:
    target = version(tmp_path, film, True, Fraction(25))
    manager = api.GetProjectManager()
    project = manager.GetCurrentProject()
    pool = project.GetMediaPool()
    caps = media(target.parent / "captions.srt")
    pool.ImportMedia.side_effect = [
        [caps],
        [media(film)],
        [media(target.parent / "film.wav")],
    ]

    def after_append(items: list[Mock]) -> None:
        if switch == "project":
            manager.GetCurrentProject.return_value = Mock()
        else:
            project.GetCurrentTimeline.return_value = Mock()

    pool.AppendToTimeline.side_effect = after_append
    with pytest.raises(RuntimeError, match="Текущий .* изменился"):
        bridge.run(target)
    pool.AppendToTimeline.assert_called_once_with([caps])
    pool.CreateEmptyTimeline.return_value.Export.assert_not_called()
