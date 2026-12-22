import json
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.contracts import AnalysisSettings, ModelVersion
from backend.project import (
    Draft,
    admit_video,
    create_project,
    inspect_film,
    open_project,
    validate_settings,
)

SETTINGS = AnalysisSettings(ModelVersion("a", "1"), 1, "fixed", 1, 1, 2, 1, 0, 1, 0)


# @verifies REQ-MDL-004
def test_settings_before_materials(tmp_path: Path) -> None:
    settings = AnalysisSettings(
        ModelVersion("test", "b"), 480, "uniform", 3, 5, 6000, 300, 0.75, 0.9, 17
    )
    state = create_project(tmp_path, Draft("A", 1, analysis=settings))
    state.save(replace(state.draft, radius_seconds=2))
    assert open_project(tmp_path).draft == Draft("A", 2, analysis=settings)


# @verifies REQ-PRJ-002
# @verifies REQ-RUN-004
def test_material_types_and_no_automatic_probe(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"not video")
    csv = tmp_path / "text.csv"
    csv.mkdir()
    voice = tmp_path / "voice"
    voice.touch()
    draft = Draft("A", 1, film, csv, voice)
    with patch("backend.project.video._probe", side_effect=AssertionError):
        create_project(tmp_path, draft)
        state = open_project(tmp_path)
        assert state.draft == draft
        assert state.unavailable == (csv, voice)


# @verifies REQ-MDL-005
@pytest.mark.parametrize(
    "settings,field",
    [
        (replace(SETTINGS, model=ModelVersion(" ", "1")), "bundle_id"),
        (replace(SETTINGS, model=ModelVersion("a", "")), "revision"),
        (replace(SETTINGS, sampling=""), "sampling"),
        (replace(SETTINGS, temperature=float("nan")), "temperature"),
        (replace(SETTINGS, temperature=-1), "temperature"),
        (replace(SETTINGS, top_p=1.1), "top_p"),
        (replace(SETTINGS, seed=True), "seed"),
        (replace(SETTINGS, images_per_shot=0), "images_per_shot"),
        (replace(SETTINGS, max_images_per_request=-1), "max_images_per_request"),
        (replace(SETTINGS, reply_tokens=0), "reply_tokens"),
        (replace(SETTINGS, context_tokens=True), "context_tokens"),
    ],
)
def test_invalid_settings(settings: AnalysisSettings, field: str) -> None:
    with pytest.raises(ValueError, match=f"{field}="):
        validate_settings(settings)


# @verifies REQ-SEL-004
@pytest.mark.parametrize("radius", [True, 0, -0.5, float("inf"), float("nan")])
def test_invalid_radius(tmp_path: Path, radius: float) -> None:
    with pytest.raises(ValueError, match="radius_seconds"):
        create_project(tmp_path, Draft("A", radius))
    assert not (tmp_path / "project.json").exists()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    film = tmp_path / "source.mkv"
    film.touch()
    return film


def _metadata(**changes: object) -> dict[str, object]:
    stream = {
        "index": 2,
        "codec_name": "h264",
        "width": 1920,
        "height": 1080,
        "pix_fmt": "yuv420p",
        "start_pts": 100,
        "duration_ts": 120,
        "avg_frame_rate": "25",
        "r_frame_rate": "25",
        "time_base": "1/1000",
    }
    return {"streams": [stream | changes]}


def _packets(*values: object) -> dict[str, object]:
    return {
        "streams": [{"nb_read_packets": str(len(values))}],
        "packets": [{} if value is None else {"pts": value} for value in values],
    }


# @verifies REQ-CACHE-003
@pytest.mark.parametrize(
    "field,value",
    [
        ("index", 3),
        ("width", 1280),
        ("height", 720),
        ("codec_name", "hevc"),
        ("time_base", "1/100000"),
        ("duration_ts", 121),
        ("start_pts", 0),
        ("avg_frame_rate", "2997/125"),
        ("r_frame_rate", "24"),
        ("pix_fmt", "yuv420p10le"),
        ("bits_per_raw_sample", "10"),
        ("profile", "High"),
        ("color_space", "bt709"),
        ("field_order", "progressive"),
    ],
)
def test_identity_with_unchanged_file_stats(
    path: Path, field: str, value: object
) -> None:
    with patch(
        "backend.project.video._probe",
        side_effect=[_metadata(), _metadata(**{field: value})],
    ):
        assert inspect_film(path) != inspect_film(path)


# @verifies REQ-PRJ-003
@pytest.mark.parametrize(
    "metadata",
    [
        _metadata(codec_name="hevc"),
        _metadata(pix_fmt="yuv420p10le"),
        _metadata(bits_per_raw_sample="10"),
        _metadata(pix_fmt="yuv422p"),
        _metadata(avg_frame_rate="24"),
        _metadata(avg_frame_rate="2397601/100000"),
    ],
)
def test_unsupported_parameters(path: Path, metadata: dict[str, object]) -> None:
    with patch("backend.project.video._probe", return_value=metadata) as probe:
        with pytest.raises(ValueError, match="Подготовьте.*H.264"):
            admit_video(path)
        assert probe.call_count == 1


# @verifies REQ-PRJ-003
def test_unknown_frame_rate_message(path: Path) -> None:
    with (
        patch(
            "backend.project.video._probe", return_value=_metadata(avg_frame_rate="0/0")
        ),
        pytest.raises(ValueError, match="частот.*0/0.*Подготовьте") as error,
    ):
        admit_video(path)
    assert "Fraction" not in str(error.value)


# @verifies REQ-PRJ-003
@pytest.mark.parametrize(
    "tick,duration,last",
    [
        ("1/25", 3, 1),
        ("1/20", 2, 1),
        ("1/50", 5, 2),
        ("4/125", 3, 1),
    ],
)
def test_incomplete_or_ambiguous_grid(
    path: Path, tick: str, duration: int, last: int
) -> None:
    meta = _metadata(time_base=tick, start_pts=0, duration_ts=duration)
    packets = _packets(0, last)
    with (
        patch("backend.project.video._probe", side_effect=[meta, packets, meta]),
        pytest.raises(ValueError, match="Подготовьте"),
    ):
        admit_video(path)


# @verifies REQ-PRJ-003
@pytest.mark.parametrize(
    "rate,tick,duration,pts",
    [
        ("25", "1/25", 3, (0, 1, 2)),
        ("24000/1001", "1/1000", 84, (0, 42)),
        ("2997/125", "1/1000", 84, (0, 42)),
    ],
)
def test_complete_grid_with_rounding(
    path: Path, rate: str, tick: str, duration: int, pts: tuple[int, ...]
) -> None:
    meta = _metadata(
        time_base=tick,
        start_pts=0,
        duration_ts=duration,
        avg_frame_rate=rate,
        r_frame_rate=rate,
    )
    with patch(
        "backend.project.video._probe", side_effect=[meta, _packets(*pts), meta]
    ):
        assert admit_video(path).pts == pts


# @verifies REQ-PRJ-003
@pytest.mark.parametrize(
    "packets",
    [
        _packets(),
        _packets(100),
        _packets(100, 140),
        _packets(100, None, 180),
        _packets(100, 140, "N/A"),
        _packets(100, 140, 140),
        _packets(100, 141, 180),
        _packets(0, 40, 80),
        _packets(100, 140, 180) | {"streams": [{"nb_read_packets": "4"}]},
    ],
)
def test_unconfirmed_pts(path: Path, packets: dict[str, object]) -> None:
    with (
        patch(
            "backend.project.video._probe",
            side_effect=[_metadata(), packets, _metadata()],
        ),
        pytest.raises(ValueError, match="Подготовьте"),
    ):
        admit_video(path)


# @verifies REQ-PRJ-003
@pytest.mark.parametrize("code,error", [(1, b""), (0, b"File ended prematurely")])
def test_probe_failure_even_with_valid_json(
    path: Path, code: int, error: bytes
) -> None:
    meta = subprocess.CompletedProcess(
        "ffprobe", 0, json.dumps(_metadata()).encode(), b""
    )
    packets = subprocess.CompletedProcess(
        "ffprobe", code, json.dumps(_packets(100, 180, 140)).encode(), error
    )
    with (
        patch("subprocess.run", side_effect=[meta, packets, meta]),
        pytest.raises(ValueError, match="Ошибка чтения FFprobe"),
    ):
        admit_video(path)


# @verifies REQ-PRJ-003
def test_no_substitution_of_ntsc_grid(path: Path) -> None:
    fps = Fraction(2997, 125)
    count = 300
    metadata = _metadata(
        avg_frame_rate=str(fps),
        r_frame_rate=str(fps),
        time_base="1/100000",
        duration_ts=round(count * 100000 / fps),
    )
    actual = _packets(*(100 + round(i * 100000 / fps) for i in range(count)))
    wrong = _packets(
        *(100 + round(i * 100000 / Fraction(24000, 1001)) for i in range(count))
    )
    with patch(
        "backend.project.video._probe",
        side_effect=[metadata, actual, metadata, metadata, wrong],
    ):
        assert admit_video(path).film.source.fps == fps
        with pytest.raises(ValueError, match="вне сетки 2997/125"):
            admit_video(path)


# @verifies REQ-PRJ-003
def test_changed_during_check(path: Path) -> None:
    with (
        patch(
            "backend.project.video._probe",
            side_effect=[_metadata(), _packets(100, 180, 140), _metadata(index=1)],
        ),
        pytest.raises(ValueError, match="изменился"),
    ):
        admit_video(path)
