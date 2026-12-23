import pytest

from backend.generation.transcript_csv import _time


# @verifies REQ-ASR-010
# @verifies REQ-TEXT-005
@pytest.mark.parametrize(
    ("start_ms", "expected"),
    [
        (-500, "00:00:00.000"),
        (0, "00:00:00.000"),
        (1, "00:00:00.001"),
        (59_999, "00:00:59.999"),
        (60_000, "00:01:00.000"),
        (3_600_000, "01:00:00.000"),
        (359_999_999, "99:59:59.999"),
    ],
)
def test_segment_start(start_ms: int, expected: str) -> None:
    assert _time(start_ms) == expected


# @verifies REQ-TEXT-005
def test_three_digit_hours_cannot_be_imported() -> None:
    with pytest.raises(ValueError, match="ЧЧ:ММ:СС.ммм"):
        _time(360_000_000)
