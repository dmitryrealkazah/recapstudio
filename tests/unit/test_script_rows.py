from fractions import Fraction
from pathlib import Path

import pytest

from backend import script
from backend.contracts import Phrase


def _parse(
    monkeypatch: pytest.MonkeyPatch, rows: str, duration: Fraction
) -> tuple[Phrase, ...]:
    recordings = {key: [Path(f"{key}.wav")] for key in ("1", "001", "2")}
    monkeypatch.setattr(script, "_recordings", lambda _: recordings)
    monkeypatch.setattr(script, "_read_csv", lambda _: "id;time;text\n" + rows)
    return script.load_script(Path("script.csv"), Path("."), duration)


# @verifies REQ-TEXT-001
# @verifies REQ-TEXT-004
def test_submillisecond_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    row = "1;00:00:00.001;Начало"
    (phrase,) = _parse(monkeypatch, row, Fraction(1, 999))
    assert phrase.anchor_ms == 1
    for denominator in (1000, 1001):
        with pytest.raises(script.ScriptError) as error:
            _parse(monkeypatch, row, Fraction(1, denominator))
        (issue,) = error.value.issues
        assert (issue.csv_line, issue.phrase_id) == (2, "1")
        assert "за пределами" in issue.reason


# @verifies REQ-TEXT-002
# @verifies REQ-TEXT-003
def test_fields_follow_input_order(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = "2;00:00:03.123;Вторая\n1;00:00:00.000;Первая"
    assert _parse(monkeypatch, rows, Fraction(4)) == (
        Phrase("2", 2, "Вторая", 3123, Path("2.wav")),
        Phrase("1", 3, "Первая", 0, Path("1.wav")),
    )


# @verifies REQ-TEXT-005
def test_quoted_id_and_text(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = '"001";"00:00:00.000";"""А""; Б"\n1;00:00:00.000;В'
    first, second = _parse(monkeypatch, rows, Fraction(1))
    assert first.text == '"А"; Б'
    assert (first.phrase_id, second.phrase_id) == ("001", "1")
