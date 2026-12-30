import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from docs.tools.story_reference import align, compare

type Row = dict[str, Any]


def segment(sid: str, start: int, end: int, text: str) -> Row:
    return {"segmentId": sid, "startMs": start, "endMs": end, "text": text}


def inputs() -> tuple[Row, Row]:
    source = {"sourceId": "sha256:" + "a" * 64, "streamIndex": 1}
    role = {"role": "speaker", "characterId": "a", "segmentId": "r"}
    story: Row = {
        "formatVersion": "1.0",
        "source": source | {"durationMs": 6000},
        "characters": [{"id": "a"}, {"id": "b"}],
        "segments": [segment("r", 0, 900, "Ёж?")],
        "frames": [{"frameId": "photo", "timeMs": 3000, "characterIds": ["b"]}],
        "events": [
            {"eventId": "talk", "segmentIds": ["r"], "actorIds": [], "frameIds": []},
            {
                "eventId": "move",
                "segmentIds": [],
                "actorIds": ["b"],
                "frameIds": ["photo"],
            },
        ],
        "scenes": [{"sceneId": 1, "blocks": [{"eventIds": ["talk", "move"]}]}],
        "facts": [
            {
                "factId": "f",
                "knownBy": [],
                "segmentIds": ["r"],
                "eventIds": ["move"],
                "roles": [role, role | {"role": "subject", "characterId": "b"}],
            }
        ],
        "threads": [],
        "links": [],
    }
    phrase = segment("x", 100, 950, "еж!")
    voice = phrase | {"faceId": "P1", "basis": "direct", "status": "candidate"}
    run: Row = source | {
        "sourceTranscriptId": "t",
        "characters": {"P1": "a"},
        "voices": [voice],
        "transcript": {"transcriptId": "t", "streamIndex": 1, "segments": [phrase]},
        "dialogue": {
            "dialogueId": "d",
            "transcriptId": "t",
            "streamIndex": 1,
            "events": [
                {"eventId": "e1", "segmentIds": ["x"], "speakers": [voice.copy()]},
                {
                    "eventId": "e2",
                    "segmentIds": [],
                    "frames": [{"frameId": "k", "timeMs": 4000}],
                },
            ],
            "lines": [{"eventIds": ["e1"]}],
        },
        "analysis": {
            "dialogueId": "d",
            "analysisId": "a",
            "scenes": [{"blocks": [{"eventIds": [eid]}]} for eid in ("e1", "e2")],
        },
        "narrative": {
            "analysisId": "a",
            "narrativeId": "n",
            "threads": [],
            "links": [{"fromScene": 1, "toScene": 2}],
            "plan": [{"sceneIds": [1]}],
            "recap": [{"sceneIds": [2]}],
        },
    }
    return story, run


# @verifies REQ-GEN-015
def test_read_only_cli(tmp_path: Path) -> None:
    story, run = inputs()
    ref, saved = tmp_path / "story.json", tmp_path / "run.json"
    ref.write_text(json.dumps(story), encoding="utf-8")
    saved.write_text(json.dumps(run), encoding="utf-8")
    before = ref.read_bytes(), saved.read_bytes()
    args = [
        sys.executable,
        "docs/tools/story_reference.py",
        "--reference",
        str(ref),
        "--run",
        str(saved),
        "--sha256",
    ]
    digest = hashlib.sha256(before[0]).hexdigest()
    result = subprocess.run([*args, digest], capture_output=True, check=True)
    assert json.loads(result.stdout) == compare(story, run) | {
        "referenceSha256": digest,
        "runSha256": hashlib.sha256(before[1]).hexdigest(),
    }
    bad = subprocess.run([*args, "0" * 64], check=False, capture_output=True)
    assert bad.returncode == 2 and not bad.stdout
    assert before == (ref.read_bytes(), saved.read_bytes())


def test_segmentation_and_competing_uses() -> None:
    left = {
        "z": segment("z", 0, 200, "Вот он"),
        "r": segment("r", 200, 300, "Да"),
        "s": segment("s", 300, 400, "же"),
        "x": segment("x", 400, 500, "Нет"),
        "y": segment("y", 500, 600, "Нет"),
        "u": segment("u", 600, 700, "Нет"),
    }
    right = {
        "r": segment("r", 0, 100, "вот"),
        "q": segment("q", 100, 200, "ОН"),
        "z": segment("z", 200, 400, "Да же"),
        "p": segment("p", 400, 600, "нет"),
        "u": segment("u", 600, 700, "да"),
    }
    found = align(left, right)
    assert found["z"] == {"status": "split", "candidates": ["q", "r"]}
    assert found["r"] == found["s"] == {"status": "merged", "candidates": ["z"]}
    assert found["x"] == found["y"] == {"status": "ambiguous", "candidates": ["p"]}
    assert found["u"] == {"status": "missing", "candidates": []}
    assert align(right, left)["p"] == {"status": "ambiguous", "candidates": ["x", "y"]}


# @verifies REQ-FACT-001
# @verifies REQ-SCN-002
def test_sources_not_meaning() -> None:
    story, run = inputs()
    report = compare(story, run)
    assert report["events"]["move"] == {"candidates": ["e2"], "sceneIds": [2]}
    assert (
        report["facts"]["f"]
        == report["scenes"]["1"]
        == {"candidates": ["e1", "e2"], "sceneIds": [1, 2]}
    )
    run["dialogue"]["events"][1]["frames"][0]["timeMs"] = 4001
    report = compare(story, run)
    assert report["events"]["move"]["candidates"] == []
    assert report["summary"]["events"] == {"total": 2, "missing": 1, "multiple": 0}
    run["analysis"]["scenes"][1]["blocks"][0]["eventIds"] = ["e1"]
    with pytest.raises(ValueError):
        compare(story, run)


# @verifies REQ-CAST-010
def test_unique_speaker_per_phrase() -> None:
    story, run = inputs()
    fact = story["facts"][0]
    story["facts"].append(fact | {"factId": "other"})
    for mapping, status in [
        ({"P1": "a"}, "correct"),
        ({"P1": "b"}, "wrong"),
        ({}, "unmapped"),
    ]:
        run["characters"] = mapping
        counts = compare(story, run)["speakerSummary"]
        assert counts["eligible"] == counts[status] == counts["total"] == 1
    for row in (run["voices"][0], run["dialogue"]["events"][0]["speakers"][0]):
        row.update(faceId="", basis="unknown", status="unknown")
    counts = compare(story, run)["speakerSummary"]
    assert counts["unknown"] == counts["eligible"] == 1
    story["segments"][0]["text"] = "Дом"
    counts = compare(story, run)["speakerSummary"]
    assert counts["excluded"] == 1 and counts["eligible"] == 0
    story["segments"][0]["text"] = "Ёж?"
    fact["roles"][1]["role"] = "speaker"
    counts = compare(story, run)["speakerSummary"]
    assert counts["eligible"] == 0 and counts["conflict"] == 1


# @verifies REQ-PLT-002
@pytest.mark.parametrize("field", ["plan", "recap"])
def test_unknown_scene(field: str) -> None:
    story, run = inputs()
    run["narrative"][field][0]["sceneIds"] = [3]
    with pytest.raises(ValueError, match=field):
        compare(story, run)


@pytest.mark.parametrize(
    "basis,face,status",
    [
        ("unknown", "P1", "unknown"),
        ("narrator", "P1", "narrator"),
        ("direct", "", "candidate"),
        ("profile", " ", "candidate"),
        ("profile", "P1", "unknown"),
        ("other", "", "other"),
    ],
)
def test_invalid_voice_even_outside_events(basis: str, face: str, status: str) -> None:
    story, run = inputs()
    extra = segment("unused", 1000, 1300, "Да")
    run["transcript"]["segments"].append(extra)
    run["voices"].append(extra | {"basis": basis, "faceId": face, "status": status})
    with pytest.raises(ValueError, match="unused"):
        compare(story, run)


def test_source_version() -> None:
    story, run = inputs()
    assert compare(story, run)["versions"]["sourceTranscriptId"] == "t"
    del run["sourceTranscriptId"]
    with pytest.raises(ValueError, match="sourceTranscriptId"):
        compare(story, run)
    run["sourceTranscriptId"] = "original"
    with pytest.raises(ValueError, match="sourceTranscriptId"):
        compare(story, run)
    run["transcript"]["alignment"] = {"sourceTranscriptId": "original"}
    assert compare(story, run)["versions"]["sourceTranscriptId"] == "original"
    for expected, actual in [("original", "other"), ("t", "t"), (" ", " ")]:
        run["sourceTranscriptId"] = expected
        run["transcript"]["alignment"]["sourceTranscriptId"] = actual
        with pytest.raises(ValueError, match="sourceTranscriptId"):
            compare(story, run)


@pytest.mark.parametrize("ids", [[1, 1], [2, 1]])
def test_scene_order(ids: list[int]) -> None:
    story, run = inputs()
    narrative = run["narrative"]
    narrative["links"] = [{"fromScene": ids[0], "toScene": ids[1]}]
    with pytest.raises(ValueError, match="links"):
        compare(story, run)
    narrative["links"] = []
    for section in ("threads", "plan", "recap"):
        narrative[section] = [{"sceneIds": ids}]
        with pytest.raises(ValueError, match=section):
            compare(story, run)
        narrative[section] = [{"sceneIds": [1, 2]}]


def test_foreign_inputs() -> None:
    story, run = inputs()
    for row, key in [
        (run, "sourceId"),
        (run["transcript"], "streamIndex"),
        (run["dialogue"], "transcriptId"),
        (run["analysis"], "dialogueId"),
        (run["narrative"], "analysisId"),
        (run["voices"][0], "text"),
        (story["facts"][0], "eventIds"),
        (story["events"][1], "frameIds"),
    ]:
        original = row[key]
        row[key] = ["other"] if isinstance(original, list) else "other"
        with pytest.raises(ValueError):
            compare(story, run)
        row[key] = original
