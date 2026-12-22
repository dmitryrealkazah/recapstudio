from fractions import Fraction
from pathlib import Path

import pytest

from backend.contracts import Phrase
from backend.script import ScriptError, load_script


def _csv(directory: Path, rows: str, encoding: str = "utf-8") -> Path:
    path = directory / "Пересказ.csv"
    path.write_bytes(("id;time;text\r\n" + rows).encode(encoding))
    return path


# @verifies REQ-TEXT-002
# @verifies REQ-TEXT-005
@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-8"])
def test_excel_fields_and_physical_lines(tmp_path: Path, encoding: str) -> None:
    path = _csv(
        tmp_path,
        '001;00:00:01.025;" Он говорит: ""Стой!"";\r\nона оборачивается. "\r\n'
        "1;01:02:03.004;  Конец  \r\n",
        encoding,
    )
    wav, mp3 = tmp_path / "001.WaV", tmp_path / "1.MP3"
    wav.touch()
    mp3.touch()
    assert load_script(path, tmp_path, Fraction(4000)) == (
        Phrase("001", 2, ' Он говорит: "Стой!";\r\nона оборачивается. ', 1025, wav),
        Phrase("1", 4, "  Конец  ", 3723004, mp3),
    )


# @verifies REQ-TEXT-001
# @verifies REQ-TEXT-003
def test_order_not_sorted_by_id_or_time(tmp_path: Path) -> None:
    path = _csv(
        tmp_path,
        "3;00:00:01.025;Позже\n1;00:00:00.000;Раньше\n2;00:00:00.000;Там же",
    )
    for name in ("1.wav", "2.wav", "3.wav"):
        (tmp_path / name).touch()
    phrases = load_script(path, tmp_path, Fraction(10251, 10000))
    assert [(p.phrase_id, p.anchor_ms) for p in phrases] == [
        ("3", 1025),
        ("1", 0),
        ("2", 0),
    ]


# @verifies REQ-AUD-001
# @verifies REQ-AUD-002
def test_exactly_one_recording_per_id(tmp_path: Path) -> None:
    path = _csv(tmp_path, "001;00:00:00.000;А\n002;00:00:00.001;Б")
    for name in ("1.wav", "001.extra.wav", "001.ogg", "002.wav", "002.Mp3"):
        (tmp_path / name).touch()
    (tmp_path / "001.mp3").mkdir()
    (tmp_path / "001.mp3" / "001.wav").touch()
    with pytest.raises(ScriptError) as error:
        load_script(path, tmp_path, Fraction(1))
    missing, ambiguous = error.value.issues
    assert (missing.csv_line, missing.phrase_id) == (2, "001")
    assert "Не найдена" in missing.reason
    assert (ambiguous.csv_line, ambiguous.phrase_id) == (3, "002")
    assert "002.wav" in ambiguous.reason and "002.Mp3" in ambiguous.reason

    (tmp_path / "002.wav").unlink()
    (tmp_path / "001.WAV").touch()
    assert [p.recording.name for p in load_script(path, tmp_path, Fraction(1))] == [
        "001.WAV",
        "002.Mp3",
    ]


# @verifies REQ-TEXT-004
def test_no_partial_result_after_valid_multiline_record(tmp_path: Path) -> None:
    path = _csv(
        tmp_path,
        '1;00:00:00.001;"Две\nстроки"\n'
        "1;00:00:00.002;Повтор\n2;00:00:01.025;Конец\n3;00:00:00.000; \t",
    )
    for name in ("1.wav", "2.wav", "3.wav"):
        (tmp_path / name).touch()
    with pytest.raises(ScriptError) as error:
        load_script(path, tmp_path, Fraction(41, 40))
    duplicate, end, empty = error.value.issues
    assert (duplicate.csv_line, duplicate.phrase_id) == (4, "1")
    assert "Повторный" in duplicate.reason and "2" in duplicate.reason
    assert (end.csv_line, end.phrase_id) == (5, "2")
    assert "за пределами" in end.reason
    assert (empty.csv_line, empty.phrase_id) == (6, "3")
    assert "Пустой текст" in empty.reason


# @verifies REQ-TEXT-004
# @verifies REQ-TEXT-005
@pytest.mark.parametrize(
    ("data", "line", "reason"),
    [
        (b"", 1, "заголовок"),
        (b"id,time,text\n1,00:00:00.000,a", 1, "заголовок"),
        (b"time;id;text", 1, "заголовок"),
        (b"id;time;text\n", 2, "нет реплик"),
        (b"id;time;text\r\n1;00:00:00.000;\xff", 2, "UTF-8"),
        (b"id;time;text\n\n", 2, "три поля"),
        (b"id;time;text\n1;00:00:00.000", 2, "три поля"),
        (b"id;time;text\n1;00:00:00.000;x;y", 2, "три поля"),
        (b'id;time;text\n1;00:00:00.000;x"y', 2, "кавычки"),
        (b'id;time;text\n1;00:00:00.000;"x"y', 2, "кавычки"),
        (b'id;time;text\n1;00:00:00.000;"x\ny', 2, "кавычки"),
        (b"id;time;text\n 1;00:00:00.000;x", 2, "цифр"),
        (b"id;time;text\n;00:00:00.000;x", 2, "цифр"),
        (b"id;time;text\n1;00:00:00.00;x", 2, "ЧЧ"),
        (b"id;time;text\n1;00:60:00.000;x", 2, "ЧЧ"),
        (b"id;time;text\n1;00:00:60.000;x", 2, "ЧЧ"),
        (b"id;time;text\n1;-0:00:00.000;x", 2, "ЧЧ"),
        (b"id;time;text\n1;00:00:00,000;x", 2, "ЧЧ"),
    ],
)
def test_invalid_csv(tmp_path: Path, data: bytes, line: int, reason: str) -> None:
    path = tmp_path / "script.csv"
    path.write_bytes(data)
    (tmp_path / "1.wav").touch()
    with pytest.raises(ScriptError) as error:
        load_script(path, tmp_path, Fraction(7200))
    (issue,) = error.value.issues
    assert issue.csv_line == line
    assert reason in issue.reason
    if reason == "кавычки":
        assert issue.phrase_id == "1"


def test_unavailable_inputs(tmp_path: Path) -> None:
    with pytest.raises(ScriptError, match="прочитать CSV"):
        load_script(tmp_path / "missing.csv", tmp_path, Fraction(1))
    path = _csv(tmp_path, "1;00:00:00.000;А")
    with pytest.raises(ScriptError, match="каталог озвучки"):
        load_script(path, tmp_path / "missing", Fraction(1))
