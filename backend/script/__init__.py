"""Чтение пересказа и привязка файлов без декодирования озвучки."""

import csv
import re
from dataclasses import dataclass
from fractions import Fraction
from io import StringIO
from pathlib import Path

from backend.contracts import Phrase


@dataclass(frozen=True)
class TextPhrase:
    phrase_id: str
    csv_line: int
    text: str
    anchor_ms: int


@dataclass(frozen=True)
class ScriptIssue:
    csv_line: int | None
    phrase_id: str | None
    reason: str

    def __str__(self) -> str:
        where = f"Строка {self.csv_line}: " if self.csv_line else ""
        if self.phrase_id:
            where += f"ID {self.phrase_id}: "
        return where + self.reason


class ScriptError(ValueError):
    def __init__(self, *issues: ScriptIssue) -> None:
        self.issues = issues
        super().__init__("\n".join(map(str, issues)))


# @requirement REQ-AUD-001
def _recordings(directory: Path) -> dict[str, list[Path]]:
    files: dict[str, list[Path]] = {}
    try:
        for path in directory.iterdir():
            if path.suffix.lower() in {".wav", ".mp3"} and path.is_file():
                files.setdefault(path.stem, []).append(path)
    except OSError as exc:
        reason = f"Не удалось прочитать каталог озвучки: {directory}"
        raise ScriptError(ScriptIssue(None, None, reason)) from exc
    return files


# @requirement REQ-TEXT-001
def _anchor_ms(value: str) -> int | None:
    match = re.fullmatch(r"([0-9]{2}):([0-5][0-9]):([0-5][0-9])\.([0-9]{3})", value)
    if not match:
        return None
    hours, minutes, seconds, millis = map(int, match.groups())
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


# @requirement REQ-TEXT-005
def _read_csv(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        line = 1 + len(re.findall(rb"\r\n?|\n", exc.object[: exc.start]))
        raise ScriptError(ScriptIssue(line, None, "Ожидается CSV в UTF-8")) from exc
    except OSError as exc:
        reason = f"Не удалось прочитать CSV: {path}"
        raise ScriptError(ScriptIssue(None, None, reason)) from exc


# strict=True не отклоняет кавычку в середине поля без обрамления.
_FIELD = r'(?:"(?:[^"]|"")*"|[^";]*)'
_RECORD = re.compile(rf"{_FIELD};{_FIELD};{_FIELD}[\r\n]*")


def load_script(
    csv_path: Path, voice_dir: Path, duration_seconds: Fraction
) -> tuple[Phrase, ...]:
    """Вернуть все реплики в порядке CSV либо поднять ScriptError с полем issues."""
    phrases, recordings = _parse(csv_path, duration_seconds, voice_dir)
    return tuple(
        Phrase(p.phrase_id, p.csv_line, p.text, p.anchor_ms, recordings[p.phrase_id][0])
        for p in phrases
    )


# @requirement REQ-PRJ-006
def load_subtitle_script(
    csv_path: Path, duration_seconds: Fraction
) -> tuple[TextPhrase, ...]:
    phrases, _ = _parse(csv_path, duration_seconds, None)
    return phrases


# @requirement REQ-TEXT-002
# @requirement REQ-TEXT-003
def _parse(
    csv_path: Path, duration_seconds: Fraction, voice_dir: Path | None
) -> tuple[tuple[TextPhrase, ...], dict[str, list[Path]]]:
    data = _read_csv(csv_path)
    stream = StringIO(data, newline="")
    rows = csv.reader(stream, delimiter=";", strict=True)
    issues: list[ScriptIssue] = []
    phrases: list[TextPhrase] = []
    seen: dict[str, int] = {}
    line = 1
    start = 0
    try:
        if next(rows, None) != ["id", "time", "text"]:
            raise ScriptError(ScriptIssue(1, None, "Ожидается заголовок id;time;text"))
        recordings = _recordings(voice_dir) if voice_dir is not None else {}
        while True:
            line = rows.line_num + 1
            start = stream.tell()
            row = next(rows, None)
            if row is None:
                break
            phrase_id = row[0] if row else None
            if len(row) != 3:
                issues.append(ScriptIssue(line, phrase_id, "Ожидаются три поля"))
                continue
            if not _RECORD.fullmatch(data, start, stream.tell()):
                issues.append(ScriptIssue(line, phrase_id, "Неверные кавычки CSV"))
                continue

            # @requirement REQ-TEXT-004
            phrase_id, time, text = row
            if not re.fullmatch("[0-9]+", phrase_id):
                issues.append(
                    ScriptIssue(line, phrase_id, "ID должен состоять из цифр")
                )
                continue
            if phrase_id in seen:
                reason = f"Повторный ID, первая строка: {seen[phrase_id]}"
                issues.append(ScriptIssue(line, phrase_id, reason))
                continue
            seen[phrase_id] = line
            if not text.strip():
                issues.append(ScriptIssue(line, phrase_id, "Пустой текст реплики"))
            anchor = _anchor_ms(time)
            if anchor is None:
                reason = "Ожидается время ЧЧ:ММ:СС.ммм"
                issues.append(ScriptIssue(line, phrase_id, reason))
            elif anchor >= duration_seconds * 1000:
                issues.append(ScriptIssue(line, phrase_id, "Метка за пределами фильма"))

            if anchor is not None and not issues:
                phrases.append(TextPhrase(phrase_id, line, text, anchor))

            # @requirement REQ-AUD-002
            if voice_dir is None:
                continue
            matches = recordings.get(phrase_id, [])
            if not matches:
                issues.append(
                    ScriptIssue(line, phrase_id, "Не найдена запись WAV или MP3")
                )
            elif len(matches) > 1:
                names = ", ".join(sorted(path.name for path in matches))
                issues.append(
                    ScriptIssue(line, phrase_id, f"Несколько записей: {names}")
                )
    except csv.Error as exc:
        # При ошибке кавычек reader не возвращает даже уже прочитанное поле ID.
        prefix = re.match(r'([0-9]+|"[0-9]+");', data[start : stream.tell()])
        phrase_id = prefix[1].strip('"') if prefix else None
        issues.append(
            ScriptIssue(line, phrase_id, "Неверная запись CSV: проверьте кавычки")
        )
        raise ScriptError(*issues) from exc

    if issues:
        raise ScriptError(*issues)
    if not phrases:
        raise ScriptError(ScriptIssue(2, None, "В CSV нет реплик"))
    return tuple(phrases), recordings
