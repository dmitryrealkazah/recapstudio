import csv
from fractions import Fraction
from pathlib import Path

import pytest

from backend.script import ScriptError, TextPhrase, load_subtitle_script
from backend.subtitles import layout


def _read(path: Path, *texts: str) -> tuple[TextPhrase, ...]:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(("id", "time", "text"))
        for i, text in enumerate(texts, 1):
            writer.writerow((f"{i:02}", f"00:00:0{9 - i}.123", text))
    return load_subtitle_script(path, Fraction(10))


# @verifies REQ-PRJ-006
# @verifies REQ-SUB-006
def test_excel_no_voice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(directory: Path) -> None:
        pytest.fail(f"Поиск диктора: {directory}")

    monkeypatch.setattr("backend.script._recordings", forbidden)
    path = tmp_path / "сценарий.csv"
    text = ' \tОн сказал:   "Да!"\n\t Она ушла. '
    phrases = _read(path, text, "Всё.")
    assert phrases == (
        TextPhrase("01", 2, text, 8123),
        TextPhrase("02", 4, "Всё.", 7123),
    )
    before = path.read_bytes()
    first, second = layout(phrases, Fraction(25), 5, 42)
    assert [c.text for c in first.cues] == ['Он сказал: "Да!"', "Она ушла."]
    assert first.target_frames == len('Он сказал: "Да!" Она ушла.') * 5
    assert second.start_frame == first.end_frame
    assert path.read_bytes() == before


def test_invalid_script(tmp_path: Path) -> None:
    path = tmp_path / "script.csv"
    path.write_text(
        "id;time;text\n01;00:00:10.000; \n01;00:00:00.001;Я", encoding="utf8"
    )
    with pytest.raises(ScriptError) as error:
        load_subtitle_script(path, Fraction(10))
    assert [(e.csv_line, e.phrase_id) for e in error.value.issues] == [
        (2, "01"),
        (2, "01"),
        (3, "01"),
    ]
    assert "Повторный ID" in str(error.value)


# @verifies REQ-SUB-001
# @verifies REQ-SUB-007
def test_semantic_line_break(tmp_path: Path) -> None:
    text = "На площади гаснут огни, и Анна спешит к вокзалу."
    phrases = _read(tmp_path / "script.csv", text, "Да.")
    first, last = layout(phrases, Fraction(25), 15, 42)
    assert first.cues[0].text == "На площади гаснут огни,\nи Анна спешит к вокзалу."
    assert first.target_seconds == Fraction(48, 15)
    assert last.target_seconds == 1
    narrow = layout(phrases, Fraction(25), 15, 12)[0]
    assert narrow.end_frame == first.end_frame == 80
    assert len(narrow.cues) > 1


# @verifies REQ-SUB-008
# @verifies REQ-SUB-002
def test_shift_after_rounding(tmp_path: Path) -> None:
    phrases = _read(tmp_path / "script.csv", *(["а" * 16] * 3))
    preview = layout(phrases, Fraction(25), 15, 42)
    assert [p.end_frame for p in preview] == [27, 53, 80]
    final = layout(phrases, Fraction(25), 15, 42, {"01": 27, "02": 10, "03": 27})
    assert [(p.start_frame, p.end_frame) for p in final] == [
        (0, 27),
        (27, 37),
        (37, 64),
    ]
    assert final[1].cues[0].text == phrases[1].text


# @verifies REQ-SUB-003
# @verifies REQ-OUT-010
def test_shortening_not_gap(tmp_path: Path) -> None:
    phrases = _read(tmp_path / "script.csv", *(["слово " * 9 + "слово!"] * 3))
    final = layout(phrases, Fraction(25), 15, 42, {"01": 75, "02": 0, "03": 100})
    assert [(p.start_frame, p.end_frame) for p in final] == [
        (0, 75),
        (75, 175),
        (175, 275),
    ]
    (short,) = [p for p in final if p.shortened]
    assert (short.phrase_id, short.target_seconds, short.actual_seconds) == (
        "01",
        Fraction(4),
        Fraction(3),
    )
    (gap_cue,) = final[1].cues
    assert (gap_cue.start_frame, gap_cue.end_frame) == (75, 175)


# @verifies REQ-SUB-004
# @verifies REQ-SUB-005
def test_proportional_absolute_intervals(tmp_path: Path) -> None:
    phrases = _read(
        tmp_path / "script.csv", "Да.", "Анна ждёт. Свет гаснет. Поезд уходит."
    )
    _, second = layout(phrases, Fraction(25), 15, 42, {"01": 0, "02": 15})
    assert [(c.text, c.start_frame, c.end_frame) for c in second.cues] == [
        ("Анна ждёт.", 25, 29),
        ("Свет гаснет.", 29, 34),
        ("Поезд уходит.", 34, 40),
    ]
    assert all(len(c.warnings) == 1 for c in second.cues)


# @verifies REQ-SUB-009
# @verifies REQ-OUT-013
def test_all_reasons(tmp_path: Path) -> None:
    phrases = _read(tmp_path / "script.csv", "Анна ждёт. Свет гаснет. Поезд уходит.")
    (result,) = layout(phrases, Fraction(24000, 1001), 15, 10, {"01": 2})
    first, last = result.cues
    assert first.text.replace("\n", " ") == "Анна ждёт. Свет гаснет."
    assert last.text == "Поезд\nуходит."
    assert (result.phrase_id, first.start_frame, first.end_frame, last.end_frame) == (
        "01",
        0,
        1,
        2,
    )
    assert first.warnings == (
        "Показ менее одной секунды",
        "Вынужденное объединение субтитров",
        "Превышен лимит знаков в строке",
    )
    assert last.warnings == first.warnings[:1]
