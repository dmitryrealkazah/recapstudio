import os
import subprocess
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.cache import Cache, Transform, cache_size, clear_cache
from backend.contracts import (
    CheckedRegion,
    Frames,
    Image,
    Match,
    PromptLine,
    QwenInput,
    Runtime,
    Selection,
    Sequence,
    Weights,
)
from backend.project import (
    AdmittedVideo,
    Draft,
    ProjectFile,
    admit_video,
    create_project,
    inspect_film,
    open_project,
)
from backend.shots import find_shots
from backend.shots.decode import decode
from tests.fixtures.vertical import ffmpeg, generate


@dataclass(frozen=True)
class Sample:
    project: ProjectFile
    video: AdmittedVideo
    region: CheckedRegion
    query: QwenInput
    png: dict[str, bytes]


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> Sample:
    example = generate(tmp_path_factory.mktemp("cache"))
    p = example.project
    project = create_project(
        p.film.parent, Draft("Тест", 2, p.film, p.csv, p.voice_dir, p.analysis)
    )
    video = admit_video(p.film)
    shots = find_shots(p, video, example.phrases[:1])
    query = QwenInput(
        video.film.source,
        PromptLine("Текст", 2400),
        None,
        None,
        shots.candidates["001"],
        Runtime(p.analysis.model, Weights("a", 1, "a"), Weights("b", 2, "b"), "build"),
        p.analysis,
        "v1",
        (("count", "4"),),
        "Выбери",
        "{}",
    )
    return Sample(project, video, shots.regions[0], query, shots.png)


@pytest.fixture
def opened(tmp_path: Path, sample: Sample) -> ProjectFile:
    return create_project(tmp_path, sample.project.draft)


# @verifies REQ-CACHE-002
# @verifies REQ-CACHE-003
def test_reopen_levels(sample: Sample, opened: ProjectFile) -> None:
    video, region, query = sample.video, sample.region, sample.query
    cache = Cache(opened, video)
    empty = replace(region, frames=Frames(60, 75), cuts=())
    cache.put_region(region)
    cache.put_region(empty)
    transform = Transform(320)
    first, second = query.candidates
    for candidate in query.candidates:
        for image in candidate.images:
            cache.put_png(video.film, image, transform, sample.png[image.image_id])
    result = Selection(
        tuple(
            Match(c.candidate_id, c.available, "direct", "supported", "текст")
            for c in (first, second)
        ),
        (Sequence((first.candidate_id, second.candidate_id), "смена"),),
    )
    cache.put_selection(query, result)
    other = replace(query, instruction="Другая")
    cache.put_selection(other, Selection((), ()))
    reopened = open_project(opened.path.parent)
    with (
        patch("backend.cache.inspect_film", wraps=inspect_film) as probe,
        patch("backend.project.video._read_pts", side_effect=AssertionError),
    ):
        again = Cache(reopened, video)
        v, s = region.detector_version, region.detector_settings
        assert again.regions(v, s) == (region, empty)
        assert not again.regions(v + "2", s)
        assert not again.regions(v, ())
        for image in first.images:
            assert again.png(image.frame, transform) == sample.png[image.image_id]
            assert again.png(image.frame, Transform(160)) is None
            assert again.png(image.frame, Transform(320, "new")) is None
        assert again.selection(query) == result
        assert again.selection(other) == Selection((), ())
        probe.assert_called_once_with(opened.draft.film)
    for new in (
        replace(query, previous=query.target),
        replace(query, candidates=(second, first)),
        replace(query, settings=replace(query.settings, seed=7)),
        replace(query, runtime=replace(query.runtime, llama_build="v2")),
        replace(query, batching_parameters=()),
        replace(query, response_schema_json="new"),
    ):
        assert again.selection(new) is None
    invalid = replace(result.matches[0], core=Frames(41, 43))
    with pytest.raises(ValueError):
        again.put_selection(query, Selection((invalid,), ()))
    with pytest.raises(ValueError):
        again.put_selection(
            query, replace(result, sequences=(Sequence(("?", "x"), ""),))
        )
    with pytest.raises(ValueError):
        again.put_png(video.film, image, transform, sample.png[image.image_id][:-2])
    assert again.selection(query) == result
    # Целая запись старого производителя с ядром без опорного изображения.
    for path in (opened.path.parent / "cache").glob("*-selection-*.bin"):
        line, rest = path.read_bytes().split(b"\n", 1)
        payload = rest[32:]
        if b'"direct"' in payload:
            broken = payload.replace(b'"start": 40', b'"start": 41')
            header = line + b"\n"
            path.write_bytes(header + sha256(header + broken).digest() + broken)
    assert again.selection(query) is None


# @verifies REQ-CACHE-002
# @verifies REQ-CACHE-009
def test_project_move_and_reused_directory(sample: Sample, tmp_path: Path) -> None:
    directory = tmp_path / "original"
    opened = create_project(directory, sample.project.draft)
    r = sample.region
    Cache(opened, sample.video).put_region(r)
    before = cache_size(opened)
    assert before.size_bytes > 0
    renamed = directory.rename(tmp_path / "renamed")
    moved = open_project(renamed)
    assert moved.project_id == opened.project_id
    assert cache_size(moved) == before
    assert Cache(moved, sample.video).regions(
        r.detector_version, r.detector_settings
    ) == (r,)

    saved = moved.path.rename(tmp_path / "project.json")
    new = create_project(renamed, moved.draft)
    assert new.project_id != moved.project_id
    assert cache_size(new).size_bytes == 0
    other = Cache(new, sample.video)
    assert not other.regions(r.detector_version, r.detector_settings)
    other.put_region(replace(r, cuts=()))
    assert clear_cache(new).size_bytes == 0
    new.path.unlink()
    saved.rename(moved.path)
    restored = open_project(renamed)
    assert cache_size(restored) == before
    assert Cache(restored, sample.video).regions(
        r.detector_version, r.detector_settings
    ) == (r,)
    assert clear_cache(restored).size_bytes == 0


# @verifies REQ-CACHE-003
def test_foreign_png(sample: Sample, opened: ProjectFile, tmp_path: Path) -> None:
    path = tmp_path / "other.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=green:s=320x180:r=25:d=5",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    )
    other = admit_video(path)
    image = sample.query.candidates[0].images[0]
    transform = Transform(320)
    ((frame, data),) = decode(other, [image.frame], transform.long_side_px)
    foreign = Image(image.image_id, frame, sha256(data).hexdigest())
    assert foreign.sha256 != image.sha256
    cache = Cache(opened, sample.video)
    with pytest.raises(ValueError, match="источник"):
        cache.put_png(other.film, foreign, transform, data)
    assert cache.png(frame, transform) is None
    png = sample.png[image.image_id]
    cache.put_png(sample.video.film, image, transform, png)
    changed = replace(sample.video.film, picture=(("profile", "new"),))
    with pytest.raises(ValueError, match="источник"):
        cache.put_png(changed, foreign, transform, data)
    assert cache.png(frame, transform) == png


# @verifies REQ-CACHE-003
def test_full_film(sample: Sample, opened: ProjectFile, tmp_path: Path) -> None:
    video, r = sample.video, sample.region
    cache = Cache(opened, video)
    cache.put_region(r)
    changed = replace(video.film, picture=(("profile", "new"),))
    with patch("backend.cache.inspect_film", return_value=changed):
        with pytest.raises(ValueError, match="допуск"):
            Cache(opened, video)
        again = Cache(opened, replace(video, film=changed))
        assert not again.regions(r.detector_version, r.detector_settings)
    path = tmp_path / "copy.mkv"
    path.write_bytes(Path(r.source.normalized_path).read_bytes())
    project = opened.save(replace(opened.draft, film=path))
    copy = admit_video(path)
    local = Cache(project, copy)
    with pytest.raises(ValueError):
        local.put_region(r)
    with pytest.raises(ValueError):
        local.put_selection(sample.query, Selection((), ()))
    local.put_region(replace(r, source=copy.film.source))
    stamp = path.stat().st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(stamp, stamp))
    with pytest.raises(ValueError, match="допуск"):
        Cache(project, copy)
    current = Cache(project, admit_video(path))
    assert not current.regions(r.detector_version, r.detector_settings)
    path.unlink()
    with pytest.raises(ValueError, match="MKV"):
        Cache(project, copy)
    assert cache_size(project).size_bytes > 0
    assert clear_cache(project).size_bytes == 0


# @verifies REQ-CACHE-007
def test_interrupted_and_corrupt(sample: Sample, opened: ProjectFile) -> None:
    cache = Cache(opened, sample.video)
    r = sample.region
    cache.put_region(r)
    image = sample.query.candidates[0].images[0]
    transform = Transform(320)
    data = sample.png[image.image_id]
    cache.put_png(sample.video.film, image, transform, data)
    root = opened.path.parent / "cache"
    with patch("backend.cache.files.os.replace", side_effect=InterruptedError):
        with pytest.raises(InterruptedError):
            cache.put_region(replace(r, cuts=()))
        with pytest.raises(InterruptedError):
            cache.put_selection(sample.query, Selection((), ()))
    cache = Cache(opened, sample.video)
    assert cache.regions(r.detector_version, r.detector_settings) == (r,)
    assert cache.selection(sample.query) is None
    cache.put_selection(sample.query, Selection((), ()))
    png = next(root.glob("*-png-*.bin"))
    raw = png.read_bytes()
    png.write_bytes(raw[:-12] + bytes(12))
    selection = next(root.glob("*-selection-*.bin"))
    tmp = selection.with_suffix(".bin." + "a" * 32 + ".tmp")
    tmp.write_bytes(selection.read_bytes())
    selection.write_bytes(selection.read_bytes()[:-1])
    cut = next(root.glob("*-cuts-*.bin"))
    cut.write_bytes(cut.read_bytes()[:-1])
    again = Cache(opened, sample.video)
    assert again.png(image.frame, transform) is None
    assert again.selection(sample.query) is None
    assert not again.regions(r.detector_version, r.detector_settings)
    again.put_png(sample.video.film, image, transform, data)
    assert again.png(image.frame, transform) == data
    assert clear_cache(opened).size_bytes == 0
    assert not list(root.iterdir())


# @verifies REQ-CACHE-008
# @verifies REQ-CACHE-009
def test_size_and_partial_clear(
    sample: Sample, opened: ProjectFile, tmp_path: Path
) -> None:
    root = tmp_path / "cache"
    root.mkdir()
    foreign = root / "notes.txt"
    foreign.write_bytes(b"keep")
    export = tmp_path / "exports" / "v1" / "narration.wav"
    export.parent.mkdir(parents=True)
    export.write_bytes(b"audio")
    nested = create_project(root / "nested", opened.draft)
    r = sample.region
    other = Cache(nested, sample.video)
    other.put_region(r)
    assert cache_size(opened).size_bytes == 0
    cache = Cache(opened, sample.video)
    assert not cache.regions(r.detector_version, r.detector_settings)
    cache.put_region(r)
    cache.put_selection(sample.query, Selection((), ()))
    files = list(root.glob("*.bin"))
    assert len(files) == 2
    assert cache_size(opened).size_bytes == sum(p.stat().st_size for p in files)
    protected = [
        foreign,
        export,
        opened.path,
        nested.path,
        Path(r.source.normalized_path),
    ]
    saved = [p.read_bytes() for p in protected]
    original = Path.unlink

    def unlink(path: Path, missing_ok: bool = False) -> None:
        if path == files[0]:
            raise PermissionError("занят")
        original(path, missing_ok=missing_ok)

    with patch.object(Path, "unlink", unlink):
        report = clear_cache(opened)
    assert len(report.errors) == 1 and "занят" in report.errors[0]
    assert report.size_bytes == files[0].stat().st_size
    assert not files[1].exists()
    assert clear_cache(opened).size_bytes == 0
    assert other.regions(r.detector_version, r.detector_settings) == (r,)
    assert [p.read_bytes() for p in protected] == saved


# @verifies REQ-CACHE-009
def test_collision_and_nested_root(sample: Sample, opened: ProjectFile) -> None:
    cache = Cache(opened, sample.video)
    cache.put_region(sample.region)
    root = opened.path.parent / "cache"
    collision = next(root.glob("*.bin"))
    collision.write_bytes(b"private")
    cache.put_region(sample.region)
    report = clear_cache(opened)
    assert report.errors and report.size_bytes == 0
    assert collision.read_bytes() == b"private"
    nested = create_project(root, opened.draft)
    with pytest.raises(ValueError, match="проект"):
        clear_cache(opened)
    with pytest.raises(ValueError, match="проект"):
        cache.put_region(sample.region)
    assert nested == open_project(root)


# @verifies REQ-CACHE-009
def test_hardlink_and_changed_project(sample: Sample, opened: ProjectFile) -> None:
    cache = Cache(opened, sample.video)
    r = sample.region
    cache.put_region(r)
    file = next((opened.path.parent / "cache").glob("*.bin"))
    other = opened.path.parent / "copy"
    os.link(file, other)
    assert clear_cache(opened).errors
    cache.put_region(replace(r, cuts=()))
    assert file.samefile(other)
    file.unlink()
    current = opened.save(replace(opened.draft, name="Другое название"))
    with pytest.raises(ValueError, match="изменился"):
        clear_cache(opened)
    again = Cache(current, sample.video)
    assert again.regions(r.detector_version, r.detector_settings) == (
        replace(r, cuts=()),
    )


# @verifies REQ-CACHE-009
def test_external_link(sample: Sample, opened: ProjectFile, tmp_path: Path) -> None:
    root = tmp_path / "cache"
    target = tmp_path / "outside"
    cache = Cache(opened, sample.video)
    cache.put_region(sample.region)
    root.rename(target)
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", root, target], check=True)
    else:
        root.symlink_to(target, target_is_directory=True)
    item = next(target.glob("*.bin"))
    raw = item.read_bytes()
    for operation in (cache_size, clear_cache):
        with pytest.raises(ValueError, match="каталог"):
            operation(opened)
    with pytest.raises(ValueError, match="каталог"):
        cache.put_region(replace(sample.region, cuts=()))
    assert item.read_bytes() == raw
    if os.name != "nt":
        root.unlink()
        root.mkdir()
        link = root / item.name
        link.symlink_to(item)
        assert clear_cache(opened).errors
        assert link.is_symlink() and item.read_bytes() == raw
