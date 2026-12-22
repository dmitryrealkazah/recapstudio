import struct
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from backend.contracts import (
    Candidate,
    Frames,
    Image,
    Match,
    ModelVersion,
    PromptLine,
    QwenInput,
    Runtime,
    Selection,
    Sequence,
    Weights,
)
from backend.inference.batches import VERSION, collect, finish, prepare
from backend.project import admit_video
from backend.shots import find_shots
from backend.shots.decode import decode
from tests.fixtures.vertical import describe, ffmpeg, generate


def runtime(model: ModelVersion) -> Runtime:
    weights = Weights("test", 1, "x")
    return Runtime(model, weights, weights, "b13604")


# @verifies REQ-MDL-005
# @verifies REQ-MDL-009
def test_s06_sizes_change_png_and_batch_count(tmp_path: Path) -> None:
    film = tmp_path / "source.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=red:s=1280x720:r=25",
        "-frames:v",
        "12",
        "-c:v",
        "libx264",
        str(film),
    )
    video = admit_video(film)
    original = describe(tmp_path).project.analysis
    for width, height, groups in ((512, 288, 1), (1024, 576, 2)):
        settings = replace(
            original,
            image_long_side_px=width,
            images_per_shot=3,
            max_images_per_request=12,
        )
        png = {
            str(frame): data for frame, data in decode(video, list(range(12)), width)
        }
        assert {struct.unpack_from(">II", data, 16) for data in png.values()} == {
            (width, height)
        }
        candidates = tuple(
            Candidate(
                f"c{k}",
                f"s{k}",
                Frames(k * 3, k * 3 + 3),
                tuple(
                    Image(str(n), n, sha256(png[str(n)]).hexdigest())
                    for n in range(k * 3, k * 3 + 3)
                ),
            )
            for k in range(4)
        )
        query = QwenInput(
            video.film.source,
            PromptLine("Фон", 0),
            None,
            None,
            candidates,
            runtime(settings.model),
            settings,
            VERSION,
            (),
            "И" * 800,
            "{}",
        )
        plan = prepare(query, png)
        assert len(plan.groups) == groups
        assert plan.candidates == candidates


# @verifies REQ-SEL-001
# @verifies REQ-SEL-002
def test_compare_across_groups_keeps_every_single_and_window(tmp_path: Path) -> None:
    example = generate(tmp_path)
    project = example.project
    video = admit_video(project.film)
    search = find_shots(project, video, example.phrases[:1])
    query = QwenInput(
        video.film.source,
        PromptLine("Смена цвета", 2400),
        None,
        None,
        search.candidates["001"],
        runtime(project.analysis.model),
        replace(project.analysis, max_images_per_request=2),
        VERSION,
        (),
        "Сопоставь",
        "{}",
    )
    plan = prepare(query, search.png)
    assert len(plan.groups) == 2
    assert [c.available for c in plan.candidates] == [Frames(40, 110), Frames(10, 40)]
    matches = tuple(
        Match(c.candidate_id, c.available, "direct", "supported", text)
        for c, text in zip(plan.candidates, ("синий", "красный"), strict=True)
    )
    collected = collect(plan, tuple(Selection((m,), ()) for m in matches))
    assert collected.comparison
    assert all(m.evidence in collected.comparison for m in matches)
    sequence = Sequence(tuple(m.candidate_id for m in reversed(matches)), "смена")
    assert finish(collected, (sequence,)) == Selection(matches, (sequence,))
