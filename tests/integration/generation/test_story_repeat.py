import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from docs.tools.story_comparison import PROBES
from docs.tools.story_reference import Row
from docs.tools.story_repeat import VARIANTS, repeat


def save(path: Path, data: Row) -> str:
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def archive(tmp_path: Path) -> tuple[Path, Path, Path]:
    ref, before, after = (tmp_path / k for k in ("story.json", "old", "new"))
    source = {"sourceId": "sha256:" + "1" * 64, "streamIndex": 0}
    facts: list[Row] = [
        {
            "factId": f"a{i}",
            "knownBy": [],
            "segmentIds": [],
            "eventIds": ["e2"],
            "certainty": "uncertain" if i == 1 else "reported",
            "roles": [],
        }
        for i in range(1, max(a for a, _ in PROBES) + 1)
    ]
    segments, roles = [], []
    for a, s in PROBES:
        sid = f"s{s}"
        segments.append(
            {"segmentId": sid, "startMs": s, "endMs": s + 1, "text": "Приём."}
        )
        pair = {"speaker": "p", "addressee": "d"}
        facts[a - 1].update(
            segmentIds=[sid],
            roles=[
                {"segmentId": sid, "role": k, "characterId": v} for k, v in pair.items()
            ],
        )
        roles.append(
            dict(pair, fact=f"a{a}", segment=sid, event="", text="", result="--")
        )
    scenes = [{"sceneId": i, "blocks": [{"eventIds": [f"e{i}"]}]} for i in (1, 2)]
    links = [{"fromScene": 1, "toScene": 2}]
    digest = save(
        ref,
        {
            "formatVersion": "1.0",
            "source": source | {"durationMs": 5000},
            "characters": [{"id": "p"}, {"id": "d"}],
            "segments": segments,
            "facts": facts,
            "frames": [{"frameId": "k", "timeMs": 1000, "characterIds": []}],
            "events": [
                {"eventId": "e1", "segmentIds": ["s8"], "frameIds": [], "actorIds": []},
                {"eventId": "e2", "segmentIds": [], "frameIds": ["k"], "actorIds": []},
            ],
            "scenes": scenes,
            "links": links,
            "threads": [{"threadId": 1, "title": "Рейс", "sceneIds": [1]}],
        },
    )
    voice = dict(segments[0], faceId="P", basis="direct", status="candidate")
    for directory in (before, after):
        directory.mkdir()
        new = directory == after
        for name in VARIANTS:
            uid = directory.name + name
            transcript: Row = {
                "transcriptId": "t",
                "streamIndex": 0,
                "segments": segments[:1],
            }
            if name.startswith("Trial"):
                transcript.update(
                    transcriptId=name, alignment={"sourceTranscriptId": "t"}
                )
            events = [
                {
                    "eventId": "e1",
                    "segmentIds": ["s8"],
                    "speakers": [voice],
                    "text": "Приём.",
                },
                {
                    "eventId": "e2",
                    "segmentIds": [],
                    "frames": [{"frameId": "b", "timeMs": 4000}],
                },
            ]
            run = dict(
                source,
                sourceTranscriptId="t",
                transcript=transcript,
                voices=[voice],
                characters={"P": "p"},
                dialogue={
                    "dialogueId": uid,
                    "transcriptId": transcript["transcriptId"],
                    "streamIndex": 0,
                    "events": events,
                    "lines": [],
                },
                analysis={"dialogueId": uid, "analysisId": uid, "scenes": scenes},
                narrative={
                    "analysisId": uid,
                    "narrativeId": uid,
                    "plan": [],
                    "links": links,
                    "threads": [{"sceneIds": [1]}],
                    "recap": [
                        {"sceneIds": [1], "text": "Рейс. Посадка." if new else "Рейс."}
                    ],
                },
            )
            run_hash = save(directory / f"{name}-input.json", run)
            save(
                directory / f"{name}-labels.json",
                {
                    "referenceSha256": digest,
                    "runSha256": run_hash,
                    "events": ["F2", "X2"] if new else ["F1", "U"],
                    "facts": (["F1", "-"] if new else ["-", "F1"])
                    + ["-"] * (len(facts) - 2),
                    "roles": roles,
                    "links": ["P1" if new else "-"],
                    "threads": [
                        {
                            "title": "Рейс",
                            "points": {"a": int(new), "b": 0, "c": 1, "d": 0},
                        }
                    ],
                    "sentences": ["F", "U нет данных"] if new else ["F"],
                },
            )
    return ref, before, after


def test_paired_cli(archive: tuple[Path, Path, Path]) -> None:
    ref, before, after = archive
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                "docs/tools/story_repeat.py",
                "--reference",
                ref,
                "--before",
                before,
                "--after",
                after,
            ]
        )
    )
    pair = result["variants"]["Trial2"]
    assert pair["before"]["runEvents"]["U"] == 1
    assert pair["after"]["support.events"]["missing"] == 1
    assert pair["after"]["mixedFX"] == {"count": 1, "total": 2}
    assert pair["transitions"]["referenceEvents"] == {"F>-": 1, "->X": 1, "total": 2}
    totals = result["totals"]
    assert totals["before"]["sentences"]["total"] == 4
    assert totals["after"]["sentences"] == {"F": 4, "P": 0, "X": 0, "U": 4, "total": 8}
    assert totals["after"]["thread.1"] == {"found": 8, "total": 16}
    assert totals["before"]["roles"]["--"] == 4 * len(PROBES)
    changes = totals["transitions"]
    assert changes["silentEvents"] == {"->X": 4, "total": 4}
    assert changes["links"]["->P"] == 4
    assert changes["facts"]["F>-"] == changes["facts"]["->F"] == 4
    assert changes["uncertainFacts"] == {"->F": 4, "total": 4}


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("transcript", "revision", 2),
        ("voices", "voice", "другой"),
        ("characters", "P", "d"),
        ("", "sourceId", "sha256:" + "2" * 64),
        ("", "streamIndex", 1),
        ("narrative", "narrativeId", "oldControl2"),
        ("labels", "referenceSha256", ""),
        ("labels", "runSha256", ""),
        (
            "labels",
            "threads",
            [{"title": "Рейс", "points": {"z": 1, "b": 0, "c": 1, "d": 0}}],
        ),
    ],
)
def test_reject_changed_input(
    archive: tuple[Path, Path, Path], section: str, key: str, value: object
) -> None:
    _, _, after = archive
    path = after / "Control2-input.json"
    ratings = after / "Control2-labels.json"
    run = json.loads(path.read_bytes())
    labels = json.loads(ratings.read_bytes())
    expected = key
    if section == "labels":
        labels[key] = value
        if key == "threads":
            expected = "points"
    else:
        target = run[section] if section else run
        if section == "voices":
            target = target[0]
        if section in ("voices", "characters", "transcript"):
            expected = section
        target[key] = value
        labels["runSha256"] = save(path, run)
    save(ratings, labels)
    with pytest.raises(ValueError, match=expected):
        repeat(*archive)


def test_reject_same_generation(archive: tuple[Path, Path, Path]) -> None:
    ref, before, _ = archive
    with pytest.raises(ValueError, match="повтор dialogueId"):
        repeat(ref, before, before)
