import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from docs.tools.story_reference import Row
from docs.tools.story_transitions import measure

IDS = ["a1", "e2"]


def save(path: Path, row: Row) -> str:
    raw = json.dumps(row).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def archive(root: Path, name: str = "Control1", *, draft: bool = True) -> Path:
    (root / "T132").mkdir()
    source = {"sourceId": "sha256:" + "0" * 64, "streamIndex": 1}
    story = {
        "formatVersion": "1.0",
        "source": source,
        "facts": [{"factId": "a1"}],
        "frames": [{"frameId": "f7", "timeMs": 110}],
        "events": [{"eventId": "e2", "segmentIds": [], "frameIds": ["f7"]}],
    }
    block = {"eventIds": ["v"], "text": "лист падает"}
    passage = {"text": "лист", "sceneIds": [1]}
    run = {
        **source,
        "sourceTranscriptId": "t",
        "transcript": {
            "streamIndex": 1,
            "transcriptId": "t",
            "segments": [{"segmentId": "s8"}],
        },
        "dialogue": {
            "streamIndex": 1,
            "transcriptId": "t",
            "dialogueId": "d",
            "events": [
                block | {"eventId": "v", "segmentIds": [], "frames": [{"timeMs": 120}]}
            ],
        },
        "analysis": {
            "dialogueId": "d",
            "analysisId": "a",
            "scenes": [{"blocks": [block], "summary": "лист"}],
        },
        "narrative": {
            "analysisId": "a",
            "narrativeId": "n",
            "threads": [passage],
            "plan": [passage],
            "recap": [passage],
        },
    }
    facts = [{"id": "m1", "segmentIds": ["s8"], "eventIds": [], "text": "он обещал"}]
    memory = {"summary": {"insightId": "m"}, "answer": {"facts": facts}}
    speech = {"memoryId": "m", "factIds": ["m1"]}
    visual = {"memoryId": "m", "factIds": []}
    answer = {
        "memoryId": "m",
        "facts": facts,
        "scenes": [
            speech
            | {
                "summary": "обещание",
                "blocks": [
                    block | visual,
                    speech | {"eventIds": [], "text": "он обещал"},
                ],
            }
        ],
        "threads": [passage | speech],
        "plan": [passage | speech | {"blockIds": [1, 2]}],
        "recap": [passage | speech | {"blockIds": [1, 2], "text": "Он дал обещание."}],
    }
    files: dict[str, Row] = {
        "story.json": story,
        f"T132/{name}-input.json": run,
        f"{name}-facts.json": memory,
    }
    cases: Row = {
        "a1": {
            "source": "F",
            "segments": ["s8"],
            "frames": [],
            "events": "-",
            "memory": "F1",
            "note": "фраза без события",
        },
        "e2": {
            "source": "X",
            "segments": [],
            "frames": ["f7"],
            "frameWindow": [100, 120],
            "events": "X1",
            "note": "кадр на границе",
        },
    }
    path = {"blocks": "X1", "scenes": "P1", "threads": "F1", "plan": "-", "recap": "F1"}
    for row in cases.values():
        row["ordinary"] = path
    if draft:
        files[f"{name}-draft.json"] = {"summary": {"memoryId": "m"}, "answer": answer}
        cases["a1"]["draft"] = path | {"blocks": "F1 2"}
        cases["e2"]["draft"] = path | {"recap": "-"}
    labels = root / "labels.json"
    save(
        labels,
        {"sha256": {k: save(root / k, v) for k, v in files.items()}, "cases": cases},
    )
    return labels


def test_parallel_sources_and_margins(tmp_path: Path) -> None:
    out = measure(tmp_path, "Control1", archive(tmp_path), IDS)
    a, e = (out["cases"][k]["candidates"] for k in IDS)
    assert a["events"] == a["ordinary.blocks"] == a["ordinary.recap"] == []
    assert a["memory"] == a["draft.scenes"] == a["draft.threads"] == [1]
    assert a["draft.blocks"] == [2]
    assert a["draft.plan"] == a["draft.recap"] == [1]
    assert "memory" not in e
    assert e["events"] == e["draft.blocks"] == e["draft.plan"] == [1]
    assert e["ordinary.recap"] == e["draft.recap"] == [1]
    assert out["lengths"]["draft.recap"] == {"items": 1, "words": 3}
    assert out["cause"] == out["lengthSelection"] == "unknown"
    edges = out["transitions"]
    assert "events>memory" not in edges
    assert edges["source>memory"]["total"] == edges["memory>draft.blocks"]["total"] == 1
    assert edges["source>events"]["lost"] == ["a1"]
    assert out["sourceX"] == ["e2"]
    assert edges["events>ordinary.blocks"]["firstX"] == ["a1"]
    assert edges["events>ordinary.blocks"]["priorX"] == ["e2"]
    assert edges["draft.plan>draft.recap"]["returned"] == ["a1"]
    for key, edge in edges.items():
        left, right = key.split(">")
        rows = [
            r["scores"]
            for r in out["cases"].values()
            if left in r["scores"] and right in r["scores"]
        ]
        assert sum(edge["pairs"].values()) == edge["total"] == len(rows)
        for code in "FPX-":
            for side, stage, offset in [("before", left, 0), ("after", right, 2)]:
                count = sum(r[stage] == code for r in rows)
                assert edge[side][code] == count
                assert count == sum(
                    n for k, n in edge["pairs"].items() if k[offset] == code
                )


def test_trial2_and_tamper_cli(tmp_path: Path) -> None:
    labels = archive(tmp_path, "Trial2", draft=False)
    cmd = [
        sys.executable,
        "docs/tools/story_transitions.py",
        "--archive",
        str(tmp_path),
        "--name",
        "Trial2",
        "--labels",
        str(labels),
        "--ids",
        *IDS,
    ]
    result = json.loads(subprocess.check_output(cmd))
    assert not any("draft" in k for k in result["transitions"])
    assert result["transitions"]["source>memory"]["after"] == {"F": 1}
    (tmp_path / "Trial2-facts.json").write_text("{}")
    bad = subprocess.run(cmd, check=False, capture_output=True)
    assert bad.returncode == 2 and b"SHA-256 Trial2-facts.json" in bad.stderr


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("memory", "F2"),
        ("events", "X1 1"),
        ("source", "F1"),
        ("segments", ["s9"]),
    ],
)
def test_bad_marks(tmp_path: Path, field: str, value: object) -> None:
    labels = archive(tmp_path)
    marks = json.loads(labels.read_bytes())
    marks["cases"]["a1"][field] = value
    save(labels, marks)
    with pytest.raises(ValueError, match="a1"):
        measure(tmp_path, "Control1", labels, IDS)
    with pytest.raises(ValueError, match="ID"):
        measure(tmp_path, "Control1", labels)


@pytest.mark.parametrize(("name", "draft"), [("Trial2", True), ("Control1", False)])
def test_draft_presence_and_hash(tmp_path: Path, name: str, draft: bool) -> None:
    labels = archive(tmp_path, name, draft=draft)
    assert ("draft.plan" in measure(tmp_path, name, labels, IDS)["lengths"]) == draft
    marks = json.loads(labels.read_bytes())
    key = f"{name}-draft.json"
    if draft:
        del marks["sha256"][key]
    else:
        marks["sha256"][key] = "0" * 64
    save(labels, marks)
    with pytest.raises(ValueError, match="набор SHA-256"):
        measure(tmp_path, name, labels, IDS)


def test_reference_frame_outside_window(tmp_path: Path) -> None:
    labels = archive(tmp_path)
    marks = json.loads(labels.read_bytes())
    marks["cases"]["e2"]["frameWindow"] = [111, 120]
    save(labels, marks)
    with pytest.raises(ValueError, match="e2: .*frameWindow"):
        measure(tmp_path, "Control1", labels, IDS)


@pytest.mark.parametrize(
    "error",
    [
        "memoryId",
        "blockIds",
        "sceneIds",
        "factIds",
        "число пунктов",
        "sceneIds по blockIds",
    ],
)
def test_invalid_sources_even_with_updated_hash(tmp_path: Path, error: str) -> None:
    labels = archive(tmp_path)
    marks = json.loads(labels.read_bytes())
    path = tmp_path / "Control1-draft.json"
    draft = json.loads(path.read_bytes())
    answer = draft["answer"]
    if error == "memoryId":
        answer["scenes"][0]["blocks"][0]["memoryId"] = "other"
    elif error == "число пунктов":
        answer["recap"].clear()
    elif error == "sceneIds по blockIds":
        first = answer["scenes"][0]
        answer["scenes"].append(first | {"blocks": [first["blocks"].pop()]})
    else:
        answer["recap"][0][error] = [2] if error != "factIds" else []
    marks["sha256"][path.name] = save(path, draft)
    save(labels, marks)
    with pytest.raises(ValueError, match=error):
        measure(tmp_path, "Control1", labels, IDS)
