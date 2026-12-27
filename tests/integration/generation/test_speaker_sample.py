import json
import subprocess
import sys
from pathlib import Path
from typing import Any

type Row = dict[str, Any]


def cli(*args: str | Path, fails: bool = False) -> Row:
    result = subprocess.run(
        [sys.executable, "docs/tools/speaker_sample.py", *args],
        capture_output=True,
        check=False,
    )
    if fails:
        assert result.returncode == 2 and not result.stdout
        return {}
    assert result.returncode == 0, result.stderr
    data: Row = json.loads(result.stdout)
    return data


def save(path: Path, data: Row) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def segment(i: int) -> Row:
    return {
        "segmentId": str(i),
        "startMs": 2000 * i,
        "endMs": 2000 * i + (1000 if i < 30 else 1500),
        "text": "Да?",
    }


def transcript(tmp_path: Path, size: int) -> Path:
    return save(
        tmp_path / "source.json",
        {
            "transcriptId": "t",
            "segments": [
                segment(i)
                | {"voice": "secret", "faceId": "secret", "status": "candidate"}
                for i in reversed(range(size))
            ],
        },
    )


def test_blind_sample(tmp_path: Path) -> None:
    src = transcript(tmp_path, 500)
    data = cli("sample", src, "--control", "499")
    rows = data["segments"]
    assert len(rows) == 121
    assert data == {
        "transcriptId": "t",
        "controls": ["499"],
        "segments": [segment(int(r["segmentId"])) | {"label": None} for r in rows],
    }
    assert [r["segmentId"] for r in rows[:30]] == [str(i) for i in range(30)]
    assert rows[-1]["segmentId"] == "499"
    save(src, {"transcriptId": "t", "segments": [segment(i) for i in range(500)]})
    assert data == cli("sample", src, "--control", "499")
    cli("sample", src, "--control", "500", fails=True)


def speaker(i: int, status: str, **fields: str) -> Row:
    return segment(i) | {"voice": "v", "status": status, "name": ""} | fields


# @verifies REQ-FACT-006
# @verifies REQ-FACT-012
def test_compare(tmp_path: Path) -> None:
    src = transcript(tmp_path, 9)
    data = cli("sample", src, "--control", "8")
    labels = [
        {"faceId": "P001"},
        {"name": "Ира"},
        "narrator",
        "unknown",
        {"faceId": "P002"},
        {"name": "Ира"},
        None,
        "unknown",
        "narrator",
    ]
    for row, label in zip(data["segments"], labels, strict=True):
        row["label"] = label
    ref = save(tmp_path / "ref.json", data)
    speakers = [
        speaker(8, "unknown"),
        speaker(7, "candidate", faceId="P002"),
        speaker(6, "candidate", name="Ира"),
        speaker(4, "unknown"),
        speaker(3, "unknown"),
        speaker(2, "narrator"),
        speaker(1, "candidate", name="Ира", basis="profile"),
        speaker(0, "candidate", faceId="P001", basis="direct"),
    ]
    export = save(tmp_path / "run.json", {"transcriptId": "t", "speakers": speakers})
    empty = save(tmp_path / "empty.json", {"transcriptId": "t", "speakers": []})
    first, second = cli("compare", src, ref, export, empty)["runs"]
    assert first["sample"] == {
        "total": 8,
        "labeled": 7,
        "unlabeled": 1,
        "correct": 3,
        "wrong": 1,
        "abstained": 1,
        "expectedUnknown": 1,
        "missing": 1,
        "coverage": 4 / 7,
        "precision": 3 / 4,
        "outcomes": {
            "0": "correct",
            "1": "correct",
            "2": "correct",
            "3": "expectedUnknown",
            "4": "abstained",
            "5": "missing",
            "6": "unlabeled",
            "7": "wrong",
        },
    }
    assert first["controls"]["abstained"] == 1
    assert second["sample"]["missing"] == 7
    assert second["sample"]["precision"] is None


def test_t104_empty_face_id(tmp_path: Path) -> None:
    src = transcript(tmp_path, 3)
    template = cli("sample", src)
    labels = ["unknown", "narrator", {"name": "Ира"}]
    for row, label in zip(template["segments"], labels, strict=True):
        row["label"] = label
    ref = save(tmp_path / "ref.json", template)
    speakers = [
        speaker(0, "unknown", faceId=""),
        speaker(1, "narrator", faceId=""),
        speaker(2, "candidate", faceId="", name="Ира"),
    ]
    export = save(tmp_path / "run.json", {"transcriptId": "t", "speakers": speakers})
    sample = cli("compare", src, ref, export)["runs"][0]["sample"]
    assert sample["outcomes"] == {
        "0": "expectedUnknown",
        "1": "correct",
        "2": "correct",
    }


def test_reject_invalid_reference(tmp_path: Path) -> None:
    src = transcript(tmp_path, 1)
    template = cli("sample", src)
    row = template["segments"][0]
    export = save(tmp_path / "run.json", {"transcriptId": "t", "speakers": []})
    for invalid in (
        template,
        template | {"segments": []},
        template | {"transcriptId": "other", "segments": [row | {"label": "unknown"}]},
        *(
            template | {"segments": [row | {"label": "unknown"} | change]}
            for change in (
                {"label": "candidate"},
                {"label": {"name": " "}},
                {"label": {"faceId": "P001", "name": "Ира"}},
                {"startMs": False},
                {"endMs": 999},
                {"segmentId": "other"},
                {"text": "Нет"},
            )
        ),
    ):
        cli("compare", src, save(tmp_path / "ref.json", invalid), export, fails=True)


def test_reject_foreign_predictions(tmp_path: Path) -> None:
    src = transcript(tmp_path, 1)
    template = cli("sample", src)
    template["segments"][0]["label"] = "unknown"
    ref = save(tmp_path / "ref.json", template)
    row = speaker(0, "unknown")
    for tid, speakers in (
        ("other", [row]),
        ("t", [row, row]),
        ("t", [row, speaker(1, "unknown")]),
        ("t", [row | {"startMs": 1}]),
        ("t", [row | {"endMs": 1001}]),
        ("t", [row | {"status": "candidate"}]),
        ("t", [row | {"status": "candidate", "faceId": "", "name": " "}]),
        ("t", [row | {"text": "Нет"}]),
    ):
        export = save(
            tmp_path / "run.json", {"transcriptId": tid, "speakers": speakers}
        )
        cli("compare", src, ref, export, fails=True)
