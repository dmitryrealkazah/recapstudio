import hashlib
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation.fact_draft import generate_draft
from backend.generation.fact_roles import Sources
from backend.generation.story_memory import assemble
from docs.tools.story_reference import Row
from docs.tools.story_transitions import (
    check_passages,
    checked_run,
    measure,
    path_hits,
)
from tests.integration.test_draft_selection_flow import analysis, respond
from tests.integration.test_fact_draft_flow import VERSION
from tests.integration.test_story_selection_flow import _episode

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
    assert "sources" not in out["cases"]["a1"]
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


@pytest.fixture
def selected(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    labels = archive(tmp_path)
    marks = json.loads(labels.read_bytes())
    dialogue, speech, original = _episode()
    # Добавляем обязательные для архива поля до вычисления отпечатка истории.
    dialogue.update({"streamIndex": 1})
    speech["streamIndex"] = 1
    for event in dialogue["events"]:
        event.setdefault("frames", [])
    memory = assemble(
        VERSION,
        dialogue,
        speech,
        original["facts"],
        Sources(dialogue, speech, None, {}, None),
        {},
    )
    goal = getattr(request, "param", {"minutes": 7, "wordsPerMinute": 115})
    scenes = analysis()
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        answer = generate_draft(
            dialogue,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            analysis=scenes,
            goal=goal,
        )
    run_file = "T132/Control1-input.json"
    run = json.loads((tmp_path / run_file).read_bytes())
    run.update(transcript=speech, dialogue=dialogue, analysis=scenes)
    run["narrative"]["analysisId"] = scenes["analysisId"]
    summary = {
        "memoryId": VERSION,
        "selectionVersion": 1,
        "claimsVersion": 1,
        "draftAnalysisId": scenes["analysisId"],
        "draftGoal": goal,
    }
    for name, row in {
        run_file: run,
        "Control1-facts.json": {"summary": {"insightId": VERSION}, "answer": memory},
        "Control1-draft.json": {"summary": summary, "answer": answer},
    }.items():
        marks["sha256"][name] = save(tmp_path / name, row)
    marks["cases"]["a1"]["segments"] = ["s0", "s1"]
    save(labels, marks)
    return labels


# @verifies REQ-FACT-008
def test_selected_sources_without_automatic_credit(selected: Path) -> None:
    cases = measure(selected.parent, "Control1", selected, IDS)["cases"]
    speech = cases["a1"]["sources"]
    assert speech["fact1"]["claims"] == [[1, 1]]
    assert speech["s1"]["claims"] == [[3, 1]]
    silent = cases["e2"]["sources"]
    assert set(silent) == {"action:v1", "action:v2"}
    assert silent["action:v1"]["claims"] == [[2, 1]]
    rain = silent["action:v2"]
    assert rain["available"]["blocks"] == rain["selected"]["recap"] == [2]
    assert rain["claims"] == []
    assert cases["e2"]["scores"]["draft.recap"] == "-"


# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    "selected", [{"minutes": 1, "wordsPerMinute": 14}], indirect=True
)
def test_available_action_not_selected(selected: Path) -> None:
    cases = measure(selected.parent, "Control1", selected, IDS)["cases"]
    rain = cases["e2"]["sources"]["action:v2"]
    assert rain["available"]["blocks"] == [2]
    assert rain["selected"] == {} and rain["claims"] == []


# @verifies REQ-FACT-001
def test_archived_dialogue_models_cli(selected: Path) -> None:
    root = selected.parent
    name = "T132/Control1-input.json"
    run = json.loads((root / name).read_bytes())
    target = {
        "baseUrl": "http://127.0.0.1:18080/v1",
        "model": "qwen4",
        "context": 65536,
        "reasoning": "off",
    }
    run["dialogue"]["models"] = {"draft": target, "events": target}
    digest = save(root / name, run)
    with pytest.raises(ValueError, match="SHA-256 T132/Control1-input.json"):
        measure(root, "Control1", selected, IDS)
    marks = json.loads(selected.read_bytes())
    marks["sha256"][name] = digest
    save(selected, marks)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    output = subprocess.check_output(
        [
            sys.executable,
            "docs/tools/story_transitions.py",
            "--archive",
            str(root),
            "--name",
            "Control1",
            "--labels",
            str(selected),
            "--ids",
            *IDS,
        ],
        env=env,
    )
    assert json.loads(output) == measure(root, "Control1", selected, IDS)
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest

    memory = json.loads((root / "Control1-facts.json").read_bytes())
    checked_run(memory, run)
    assert run == json.loads((root / name).read_bytes())
    for models in ({"recap": target}, {"events": target | {"context": 1}}):
        run["dialogue"]["models"] = models
        with pytest.raises(ValueError):
            checked_run(memory, run)
    run["dialogue"]["models"] = {"draft": target}
    run["dialogue"]["extra"] = "не часть исходной хронологии"
    with pytest.raises(ValueError, match="Изменились источники истории"):
        checked_run(memory, run)


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    "error", ["action", "story", "storyDigest", "models", "binding"]
)
def test_memory_checked_without_draft(selected: Path, error: str) -> None:
    root = selected.parent
    marks = json.loads(selected.read_bytes())
    draft = "Control1-draft.json"
    (root / draft).unlink()
    del marks["sha256"][draft]
    for case in marks["cases"].values():
        del case["draft"]
    save(selected, marks)
    assert "draft.recap" not in measure(root, "Control1", selected, IDS)["lengths"]

    name = "T132/Control1-input.json" if error == "models" else "Control1-facts.json"
    record = json.loads((root / name).read_bytes())
    if error == "models":
        record["dialogue"]["models"] = {"recap": {}}
    elif error == "action":
        record["answer"]["story"]["actions"][0]["eventId"] = "v2"
    elif error == "binding":
        record["storyBinding"] = "binding"
        del record["answer"]["story"], record["answer"]["storyDigest"]
    else:
        del record["answer"][error]
    marks["sha256"][name] = save(root / name, record)
    save(selected, marks)
    with pytest.raises(ValueError):
        measure(root, "Control1", selected, IDS)


# @verifies REQ-FACT-008
def test_standalone_question_candidates(selected: Path) -> None:
    marks = json.loads(selected.read_bytes())
    case = marks["cases"]["a1"]
    case.update(segments=["s1"], memory="-", events="-")
    case["draft"]["recap"] = "-"
    save(selected, marks)
    result = measure(selected.parent, "Control1", selected, IDS)["cases"]["a1"]
    hits = result["candidates"]
    assert hits["events"] == hits["memory"] == hits["ordinary.blocks"] == []
    assert hits["draft.blocks"] == [4]
    assert hits["draft.scenes"] == hits["draft.threads"] == [1]
    assert hits["draft.plan"] == hits["draft.recap"] == [3]
    assert result["sources"]["s1"]["claims"] == [[3, 1]]
    assert result["scores"]["draft.recap"] == "-"


# @verifies REQ-FACT-001
# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    "error",
    [
        "story",
        "selectionVersion",
        "claimsVersion",
        "selection",
        "plan",
        "recap",
        "claims",
        "sourceId",
    ],
)
def test_invalid_selection_with_updated_hash(selected: Path, error: str) -> None:
    marks = json.loads(selected.read_bytes())
    path = selected.parent / (
        "Control1-facts.json" if error == "story" else "Control1-draft.json"
    )
    record = json.loads(path.read_bytes())
    answer = record["answer"]
    if error == "story":
        answer["story"]["actions"][0]["eventId"] = "v2"
    elif error.endswith("Version"):
        record["summary"][error] = True
    elif error == "selection":
        answer["selection"]["selectedIds"].pop()
    elif error in ("plan", "recap"):
        answer[error][1]["selectedActionIds"].pop()
    elif error == "claims":
        del answer["recap"][1]["claims"]
    else:
        answer["recap"][1]["claims"][0]["sourceId"] = "action:v2"
    marks["sha256"][path.name] = save(path, record)
    save(selected, marks)
    with pytest.raises(ValueError):
        measure(selected.parent, "Control1", selected, IDS)


# @verifies REQ-PLT-001
# @verifies REQ-PLT-002
@pytest.mark.parametrize(
    ("physical", "expected"), [([10, 10, 10], [9, 10]), ([8, 8, 8, 9], [8])]
)
def test_projected_fact_hits_only_owners(
    physical: list[int], expected: list[int]
) -> None:
    owner = expected[0]
    scenes: list[Row] = []
    blocks: list[Row] = []
    ids = []
    for i in range(1, 11):
        local: list[Row] = []
        for _ in range(max(1, physical.count(i))):
            block: Row = {
                "eventIds": [str(i)] if not local else [],
                "questionIds": [],
                "factIds": [],
                "selectedFactIds": [],
                "selectedActionIds": [],
                "selectedQuestionIds": [],
            }
            blocks.append(block)
            local.append(block)
            if i in physical:
                ids.append(len(blocks))
                if len(ids) == len(physical):
                    block["factIds"] = block["selectedFactIds"] = ["f"]
                else:
                    block["selectedActionIds"] = ["a"]
        scenes.append({"blocks": local, "factIds": ["f"] if i == owner else []})
    point = {"blockIds": ids, "sceneIds": expected, "factIds": ["f"]}
    answer: Row = {
        "selection": {},
        "facts": [{"id": "f", "eventIds": [str(owner)]}],
        "scenes": scenes,
        "blocks": blocks,
        "threads": [
            {"sceneIds": [n], "factIds": s["factIds"]} for n, s in enumerate(scenes, 1)
        ],
        "plan": [point],
        "recap": [point.copy()],
    }
    check_passages(answer)
    hits = path_hits(answer, set(), {"f"}, True)
    assert hits["blocks"] == [ids[-1]]
    assert hits["scenes"] == hits["threads"] == [owner]
    assert hits["plan"] == hits["recap"] == [1]
    point["sceneIds"] = answer["recap"][0]["sceneIds"] = sorted(set(physical))
    with pytest.raises(ValueError, match="sceneIds по blockIds"):
        check_passages(answer)

    answer["facts"][0]["eventIds"] = ["7", "2"]
    point["sceneIds"] = answer["recap"][0]["sceneIds"] = [2, 7, physical[0]]
    check_passages(answer)
    blocks[ids[-1] - 1]["selectedQuestionIds"] = ["s"]
    point["sceneIds"] = answer["recap"][0]["sceneIds"] = sorted({2, 7, *physical})
    check_passages(answer)
    blocks[ids[-1] - 1]["selectedQuestionIds"] = []
    answer["facts"][0]["eventIds"] = []
    point["sceneIds"] = answer["recap"][0]["sceneIds"] = sorted(set(physical))
    check_passages(answer)
