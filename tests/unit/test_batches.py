import struct
from dataclasses import replace
from fractions import Fraction

import pytest

from backend.contracts import (
    AnalysisSettings,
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
    Source,
    Weights,
)
from backend.inference.batches import (
    FEEDBACK_BYTES,
    VERSION,
    collect,
    finish,
    label,
    prepare,
    visual_prompt,
)


def example(*sizes: int, limit: int = 12) -> tuple[QwenInput, dict[str, bytes]]:
    source = Source(
        "film", 1, 0, 0, "test", 1024, 576, Fraction(1, 25), 0, 100, Fraction(25)
    )
    model = ModelVersion("qwen", "1")
    weights = Weights("test", 1, "x")
    runtime = Runtime(model, weights, weights, "b13604")
    settings = AnalysisSettings(model, 1024, "dense", 3, limit, 8192, 1536, 0, 1, 42)
    candidates = []
    png = {}
    for i, size in enumerate(sizes):
        first = i * 30
        images = tuple(Image(str(n), n, "") for n in range(first, first + size))
        for image in images:
            png[image.image_id] = (
                b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
                + struct.pack(">II", 512, 288)
                + bytes(9)
            )
        candidates.append(
            Candidate(f"c{i}", f"s{i}", Frames(first, first + 30), images)
        )
    query = QwenInput(
        source,
        PromptLine("Поворот", 120),
        PromptLine("До", 10),
        PromptLine("После", 300),
        tuple(candidates),
        runtime,
        settings,
        VERSION,
        (),
        "И" * 800,
        "{}",
    )
    return query, png


def hit(candidate: Candidate, index: int = 0) -> Match:
    frame = candidate.images[index].frame
    return Match(
        candidate.candidate_id, Frames(frame, frame + 1), "direct", "supported", "видно"
    )


# @verifies REQ-MDL-005
# @verifies REQ-MDL-009
def test_exact_budget_and_feedback() -> None:
    query, png = example(1)
    assert FEEDBACK_BYTES == 384
    assert label("c0", 1) == "\nПлан c0, кадр c0_1:\n"
    text = visual_prompt(query)
    assert all(word in text for word in ("До", "Поворот", "После", "120"))
    total = len((text + label("c0", 1)).encode()) + 144 + 4 + 128 + 384 + 1536
    settings = replace(query.settings, context_tokens=total)
    assert (
        prepare(replace(query, settings=settings), png).candidates == query.candidates
    )
    with pytest.raises(ValueError, match="120 мс.*context_tokens"):
        prepare(
            replace(query, settings=replace(settings, context_tokens=total - 1)), png
        )
    with pytest.raises(ValueError, match="текст"):
        prepare(replace(query, previous=PromptLine("я" * 4096, 1)), png)
    with pytest.raises(ValueError, match="max_images_per_request"):
        prepare(
            replace(query, settings=replace(settings, max_images_per_request=0)), png
        )


# @verifies REQ-MDL-009
def test_required_overlap_and_png() -> None:
    query, png = example(3, limit=1)
    with pytest.raises(ValueError, match="max_images_per_request=1"):
        prepare(query, png)
    for invalid in ({}, {"0": b"not png"}):
        with pytest.raises(ValueError, match="PNG"):
            prepare(query, invalid)
    with pytest.raises(ValueError, match="512×288"):
        prepare(
            replace(query, settings=replace(query.settings, image_long_side_px=256)),
            png,
        )


# @verifies REQ-SEL-001
# @verifies REQ-MDL-009
@pytest.mark.parametrize("limit", [2, 3, 4, 5, 6, 12])
def test_overlap_keeps_every_adjacent_pair_and_window(limit: int) -> None:
    query, png = example(14, limit=limit)
    (original,) = query.candidates
    plan = prepare(query, png)
    previous = None
    for i, candidate in enumerate(plan.candidates):
        assert candidate.candidate_id == f"c0_p{i}"
        assert candidate.available == original.available and candidate.shot_id == "s0"
        assert 2 <= len(candidate.images) <= limit
        if previous:
            assert previous.images[-1] == candidate.images[0]
        previous = candidate
    assert (
        plan.candidates[0].images
        + tuple(img for c in plan.candidates[1:] for img in c.images[1:])
        == original.images
    )
    if limit >= 3:
        for start in range(0, 12, 3):
            assert any(
                set(original.images[start : start + 3]) <= set(c.images)
                for c in plan.candidates
            )
    with pytest.raises(ValueError, match="границы"):
        prepare(
            replace(query, candidates=(replace(original, available=Frames(1, 30)),)),
            png,
        )


# @verifies REQ-SEL-002
def test_deduplicate_only_shared_moment_and_require_every_group() -> None:
    query, png = example(5, limit=4)
    plan = prepare(query, png)
    a, b = plan.candidates
    first = Selection((hit(a, -1),), ())
    second = Selection((hit(b),), ())
    with pytest.raises(ValueError, match="каждой"):
        collect(plan, (first,))
    with pytest.raises(ValueError, match="ID группы"):
        collect(plan, (second, first))
    collected = collect(plan, (first, second))
    assert collected.comparison is None and finish(collected, ()) == first
    other = collect(plan, (first, Selection((hit(b, -1),), ())))
    assert other.matches == (hit(a, -1), hit(b, -1))
    with pytest.raises(ValueError, match="повтор плана"):
        finish(other, (Sequence((a.candidate_id, b.candidate_id), "дважды"),))
    empty = Selection((), ())
    assert finish(collect(plan, (empty, empty)), ()) == empty


# @verifies REQ-SEL-007
@pytest.mark.parametrize("strong_first", [False, True])
@pytest.mark.parametrize("same_identity", [False, True])
def test_overlap_keeps_best_observation_and_sequence(
    strong_first: bool, same_identity: bool
) -> None:
    query, png = example(5, 1, limit=4)
    plan = prepare(query, png)
    a, b, c = plan.candidates
    left, right = hit(a, -1), hit(b)
    assert left.core == right.core
    strong, weak = (left, right) if strong_first else (right, left)
    strong = replace(
        strong, role="direct" if same_identity else "reaction", evidence="точнее"
    )
    weak = replace(
        weak,
        identity="supported" if same_identity else "uncertain",
        role="context" if same_identity else "direct",
        evidence="слабее",
    )
    first, second = (strong, weak) if strong_first else (weak, strong)
    sequence = Sequence((b.candidate_id, c.candidate_id), "связь")
    results = (Selection((first,), ()), Selection((second, hit(c)), (sequence,)))
    collected = collect(plan, results)
    assert collected.comparison and "точнее" in collected.comparison
    assert "слабее" not in collected.comparison
    assert collected.shots == {
        strong.candidate_id: a.shot_id,
        c.candidate_id: c.shot_id,
    }
    expected = Sequence((strong.candidate_id, c.candidate_id), "связь")
    assert finish(collected, ()) == Selection((strong, hit(c)), (expected,))


# @verifies REQ-SEL-002
# @verifies REQ-MDL-009
def test_compare_even_one_group_without_changing_alternatives() -> None:
    query, png = example(3, 3)
    plan = prepare(query, png)
    a, b = map(hit, query.candidates)
    collected = collect(plan, (Selection((a, b), ()),))
    assert collected.comparison
    for word in ("Поворот", "видно", "c0", "c1", "direct", "sequences"):
        assert word in collected.comparison
    with pytest.raises(ValueError, match="ID"):
        finish(collected, (Sequence(("c0", "c9"), "нет"),))
    assert finish(collected, ()) == Selection((a, b), ())
    with pytest.raises(ValueError, match="сравнение"):
        collect(plan, (Selection((a, replace(b, evidence="д" * 4000)), ()),))
