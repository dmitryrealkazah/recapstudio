"""Слепая выборка реплик и сравнение сохранённых предположений о говорящих."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

type Row = dict[str, Any]
type Index = dict[str, Row]


def unique_fields(pairs: list[tuple[str, Any]]) -> Row:
    result: Row = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Повтор поля {key}")
        result[key] = value
    return result


def string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Нужна непустая строка: {field}")
    return value


def load(path: Path) -> Row:
    data = json.loads(
        path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields
    )
    if not isinstance(data, dict):
        raise TypeError(f"Ожидался объект: {path}")
    string(data.get("transcriptId"), "transcriptId")
    return data


def index(
    data: Row, key: str, transcript_id: str, source: Index | None = None
) -> Index:
    if data["transcriptId"] != transcript_id:
        raise ValueError("Чужая расшифровка")
    rows = data.get(key)
    if not isinstance(rows, list):
        raise TypeError(f"Нет списка {key}")
    result: Index = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError(f"Неверная запись в {key}")
        sid = string(row.get("segmentId"), "segmentId")
        start, end = row.get("startMs"), row.get("endMs")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError(f"Неверное время: {sid}")
        if sid in result:
            raise ValueError(f"Повтор фразы: {sid}")
        if source is not None and (
            sid not in source
            or start != source[sid]["startMs"]
            or end != source[sid]["endMs"]
        ):
            raise ValueError(f"Чужая фраза или время: {sid}")
        result[sid] = row
    return result


def sample(transcript_id: str, source: Index, controls: list[str]) -> Row:
    if not isinstance(controls, list) or not all(isinstance(s, str) for s in controls):
        raise ValueError("Нужен список ID контрольных фраз")
    if len(set(controls)) != len(controls) or not set(controls) <= source.keys():
        raise ValueError("Повтор или чужая контрольная фраза")
    ranked = sorted(
        source.keys() - set(controls),
        key=lambda sid: (hashlib.sha256(sid.encode()).digest(), sid),
    )
    short = [s for s in ranked if source[s]["endMs"] - source[s]["startMs"] <= 1000]
    chosen = set(short[:30])
    chosen.update([s for s in ranked if s not in chosen][: 120 - len(chosen)])
    rows = [
        {k: source[s][k] for k in ("segmentId", "startMs", "endMs", "text")}
        | {"label": None}
        for s in sorted(chosen.union(controls), key=lambda s: (source[s]["startMs"], s))
    ]
    return {"transcriptId": transcript_id, "controls": controls, "segments": rows}


def reference(data: Row, transcript_id: str, source: Index) -> Index:
    rows = index(data, "segments", transcript_id, source)
    if set(data) != {"transcriptId", "controls", "segments"}:
        raise ValueError("Изменены поля шаблона")
    expected = sample(transcript_id, source, data["controls"])
    if len(rows) != len(expected["segments"]):
        raise ValueError("Изменён состав выборки")
    for blank in expected["segments"]:
        sid = blank["segmentId"]
        if (
            sid not in rows
            or rows[sid] | {"label": None} != blank
            or "label" not in rows[sid]
        ):
            raise ValueError(f"Изменён шаблон: {sid}")
        label = rows[sid]["label"]
        if label is None or label in ("unknown", "narrator"):
            continue
        if not isinstance(label, dict) or set(label) not in ({"faceId"}, {"name"}):
            raise ValueError(f"Неверная метка: {sid}")
        string(next(iter(label.values())), sid)
    if not any(row["label"] is not None for row in rows.values()):
        raise ValueError("Нет размеченных фраз")
    return rows


def predictions(path: Path, transcript_id: str, source: Index) -> Index:
    rows = index(load(path), "speakers", transcript_id, source)
    for sid, row in rows.items():
        status = row.get("status")
        if status not in ("candidate", "unknown", "narrator"):
            raise ValueError(f"Неверный статус: {sid}")
        if not isinstance(row.get("name"), str) or not isinstance(
            row.get("voice"), str
        ):
            raise TypeError(f"Нужны строки name и voice: {sid}")
        if "text" in row and row["text"] != source[sid]["text"]:
            raise ValueError(f"Изменён текст фразы: {sid}")
        if row.get("faceId", "") != "":
            string(row["faceId"], sid)
        elif status == "candidate":
            string(row["name"], sid)
        if "basis" in row and row["basis"] not in (
            "direct",
            "profile",
            "unknown",
            "narrator",
        ):
            raise ValueError(f"Неверное основание: {sid}")
    return rows


def outcome(label: Any, prediction: Row | None) -> str:
    if label is None:
        return "unlabeled"
    if prediction is None:
        return "missing"
    status = prediction["status"]
    if status == "unknown":
        return "expectedUnknown" if label == "unknown" else "abstained"
    if status == "narrator":
        return "correct" if label == "narrator" else "wrong"
    if isinstance(label, dict):
        field, value = next(iter(label.items()))
        if prediction.get(field) == value:
            return "correct"
    return "wrong"


def score(rows: Index, speakers: Index) -> Row:
    results = {
        sid: outcome(row["label"], speakers.get(sid)) for sid, row in rows.items()
    }
    counts = Counter(results.values())
    labeled = len(rows) - counts["unlabeled"]
    answered = counts["correct"] + counts["wrong"]
    return {
        "total": len(rows),
        "labeled": labeled,
        "unlabeled": counts["unlabeled"],
        "missing": counts["missing"],
        "abstained": counts["abstained"],
        "expectedUnknown": counts["expectedUnknown"],
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "coverage": answered / labeled if labeled else None,
        "precision": counts["correct"] / answered if answered else None,
        "outcomes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("sample")
    create.add_argument("transcript", type=Path)
    create.add_argument("--control", action="append", default=[], metavar="SEGMENT_ID")
    compare = commands.add_parser("compare")
    compare.add_argument("transcript", type=Path)
    compare.add_argument("reference", type=Path)
    compare.add_argument("exports", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        transcript = load(args.transcript)
        tid = transcript["transcriptId"]
        source = index(transcript, "segments", tid)
        if not source:
            raise ValueError("Расшифровка пуста")
        for row in source.values():
            string(row.get("text"), "text")
        if args.command == "sample":
            report = sample(tid, source, args.control)
        else:
            data = load(args.reference)
            rows = reference(data, tid, source)
            controls = set(data["controls"])
            blind = {s: r for s, r in rows.items() if s not in controls}
            control = {s: rows[s] for s in rows if s in controls}
            runs = []
            for path in args.exports:
                speakers = predictions(path, tid, source)
                runs.append(
                    {
                        "file": str(path),
                        "sample": score(blind, speakers),
                        "controls": score(control, speakers),
                    }
                )
            report = {"transcriptId": tid, "runs": runs}
        sys.stdout.buffer.write(
            (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode()
        )
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
