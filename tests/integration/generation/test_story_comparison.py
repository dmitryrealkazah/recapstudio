import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from docs.tools.story_comparison import PROBES, aggregate, event_scores

type Row = dict[str, Any]


def inputs() -> tuple[Row, Row, Row]:
    facts: list[Row] = [
        {"factId": f"a{i}", "certainty": "reported"} for i in range(1, 249)
    ]
    facts[0]["certainty"] = "uncertain"
    text = "Пилот передал диспетчеру координаты."
    story: Row = {
        "facts": facts,
        "characters": [{"id": "p"}, {"id": "d"}],
        "segments": [{"segmentId": f"s{s}"} for _, s in PROBES],
        "events": [{"eventId": "e1", "segmentIds": ["s8"]}],
        "threads": [{"threadId": 1, "title": "Посадка"}],
        "links": [{"fromScene": 1, "toScene": 2}],
    }
    run: Row = {
        "dialogue": {"events": [{"eventId": "e1", "text": text}]},
        "narrative": {
            "recap": [{"text": "Рейс № 2… «Ждите!» Затем посадка."}],
            "threads": [{"text": "Рейс задержан."}],
            "links": [{"text": "Рейс задержан из-за тумана."}],
        },
    }
    labels: Row = {
        "events": ["F1"],
        "facts": ["P1"] + ["-"] * 247,
        "links": ["X1"],
        "threads": [
            {
                "title": "Посадка",
                "points": {"рейс": 1, "срок": 0, "туман": 0, "задержка": 1},
            }
        ],
        "sentences": ["F", "U нет реплики"],
        "roles": [],
    }
    for a, s in PROBES:
        pair = {"speaker": "p", "addressee": "d"}
        facts[a - 1]["segmentIds"] = [f"s{s}"]
        facts[a - 1]["roles"] = [
            {"role": k, "characterId": v, "segmentId": f"s{s}"} for k, v in pair.items()
        ]
        labels["roles"].append(
            dict(pair, fact=f"a{a}", segment=f"s{s}", event="", text="", result="--")
        )
    labels["roles"][0].update(event="e1", text=text, result="++")
    return story, run, labels


def test_both_directions_keep_conflicts_and_missing_separate() -> None:
    spoken = {"segmentIds": ["s1"]}
    silent: Row = {"segmentIds": []}
    assert event_scores(
        [spoken, spoken, silent, silent], ["F1 P2", "X1 F2 P3", "P3", "U"]
    ) == {
        "referenceEvents": {"F": 1, "P": 1, "X": 1, "-": 1},
        "silentEvents": {"F": 0, "P": 1, "X": 0, "-": 1},
        "mixedFX": 1,
        "runEvents": {"F": 0, "P": 2, "X": 1, "U": 1},
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("events", ["F1 F1"]),
        ("events", ["P1 X1"]),
        ("events", ["U F1"]),
        ("events", ["F0"]),
        ("events", ["F2"]),
        ("events", [""]),
        ("facts", []),
        ("facts", ["P2"] * 248),
        ("links", ["U"]),
        ("sentences", ["F"]),
        ("sentences", ["F", "X "]),
        ("roles", []),
        ("threads", []),
    ],
)
def test_reject_invalid_ratings(field: str, value: list[str]) -> None:
    story, run, labels = inputs()
    with pytest.raises(ValueError):
        aggregate(story, run, labels | {field: value})


@pytest.mark.parametrize(
    "change",
    [
        {"fact": "a7"},
        {"segment": "s13"},
        {"speaker": "d"},
        {"addressee": "p"},
        {"event": "e2"},
        {"event": ""},
        {"text": "Иная фраза."},
        {"result": "+"},
    ],
)
def test_reject_broken_probe(change: dict[str, str]) -> None:
    story, run, labels = inputs()
    labels["roles"][0].update(change)
    with pytest.raises((ValueError, KeyError)):
        aggregate(story, run, labels)


def test_reject_wrong_order_and_thread_points() -> None:
    story, run, labels = inputs()
    with pytest.raises(ValueError):
        aggregate(story | {"facts": story["facts"][::-1]}, run, labels)
    thread = labels["threads"][0]
    changes: tuple[Row, ...] = (
        {"title": "Взлёт"},
        {"points": {}},
        {"points": thread["points"] | {"рейс": 2}},
    )
    for change in changes:
        with pytest.raises(ValueError):
            aggregate(story, run, labels | {"threads": [thread | change]})


def test_cli_binds_both_inputs_by_bytes(tmp_path: Path) -> None:
    story, run, labels = inputs()
    command = [sys.executable, "-B", "docs/tools/story_comparison.py"]
    for key, data in (("reference", story), ("run", run), ("labels", labels)):
        path = tmp_path / key
        raw = json.dumps(data).encode()
        path.write_bytes(raw)
        labels[key + "Sha256"] = hashlib.sha256(raw).hexdigest()
        command.extend(["--" + key, str(path)])
    result = json.loads(subprocess.check_output(command))
    assert result["labelsSha256"] == labels["labelsSha256"]
    assert result["threads"] == [2]
    assert result["roles"] == {"++": 1, "+-": 0, "-+": 0, "--": 13}
    assert result["facts"] == {"F": 0, "P": 1, "X": 0, "-": 247}
    assert result["uncertainFacts"]["P"] == 1
    assert result["sentences"] == {"F": 1, "P": 0, "X": 0, "U": 1}
    assert result["links"]["X"] == 1
    for key in ("reference", "run"):
        path = tmp_path / key
        raw = path.read_bytes()
        path.write_bytes(raw + b"\n")
        failure = subprocess.run(command, check=False, capture_output=True)
        assert failure.returncode == 2 and not failure.stdout
        assert (key + "Sha256").encode() in failure.stderr
        path.write_bytes(raw)
