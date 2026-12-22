from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.contracts import Frames, Match, QwenInput, Selection
from tests.integration.test_adaptive_pipeline import complete, detect, project


# @verifies REQ-SUB-010
# @verifies REQ-SEL-009
@pytest.mark.parametrize("adaptive", [False, True])
def test_extended_events_survive_other_rows_retries(
    tmp_path: Path, adaptive: bool
) -> None:
    opened = project(tmp_path, "subtitles")
    if not adaptive:
        opened = opened.save(replace(opened.draft, adaptive_search=False))
    cores: dict[str, Frames] = {}
    requests = []

    def evaluate(
        server: object,
        query: QwenInput,
        png: Mapping[str, bytes],
        *,
        on_request: Callable[[], None],
    ) -> Selection:
        on_request()
        text = query.target.text
        requests.append(text)
        if text == "Финал":
            return Selection((), ())
        if text == "Цель":
            shot = next(
                c for c in query.candidates if c.available == Frames(1000, 1010)
            )
        else:
            shot = query.candidates[0]
            assert text not in cores
        core = Frames(shot.images[0].frame, shot.images[-1].frame + 1)
        cores[text] = core
        match = Match(shot.candidate_id, core, "direct", "uncertain", "В тени")
        return Selection((match,), ())

    with (
        patch("backend.shots._detect", side_effect=detect),
        patch("backend.pipeline.Server"),
        patch("backend.vision.evaluate", side_effect=evaluate),
    ):
        report = complete(opened, [])

    assert report["search_passes"] == (
        [[15, 4], [30, 2], [60, 2], [120, 2]] if adaptive else []
    )
    texts = ["До", "Цель", "После", "Финал"]
    assert requests == texts + ["Цель", "Финал"] * (3 if adaptive else 0)
    assert [c["source"] for c in report["clips"]] == [
        asdict(cores[text]) for text in texts[:3]
    ]

    # @verifies REQ-SUB-002
    # @verifies REQ-SUB-008
    first = cores["До"].end - cores["До"].start
    third = cores["После"].end - cores["После"].start
    assert first > 25 and third > 25
    end = first + 10 + third
    bounds = [0, first, first + 10, end, end + 25]
    spans = [{"start": a, "end": b} for a, b in pairwise(bounds)]
    assert [c["timeline"] for c in report["clips"]] == spans[:3]
    assert report["duration_frames"] == end + 25

    # @verifies REQ-SUB-003
    # @verifies REQ-SUB-005
    assert report["gap_frames"] == 25
    for phrase, text, span in zip(report["phrases"], texts, spans, strict=True):
        (cue,) = phrase["cues"]
        assert cue["text"] == text
        assert phrase["start_frame"] == cue["start_frame"] == span["start"]
        assert phrase["end_frame"] == cue["end_frame"] == span["end"]
    assert sorted(
        (i["kind"], i["phrase_id"], i["timeline"]) for i in report["issues"]
    ) == [
        ("gap", "004", spans[3]),
        ("identity", "001", spans[0]),
        ("identity", "002", spans[1]),
        ("identity", "003", spans[2]),
        ("shortened", "002", spans[1]),
        ("subtitle", "002", spans[1]),
    ]
