"""T132: парное сравнение готовых оценок T127 и опор T126."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from docs.tools.story_comparison import aggregate, counts
    from docs.tools.story_reference import Row, check, compare, unique
else:
    from story_comparison import aggregate, counts
    from story_reference import Row, check, compare, unique


VARIANTS = ("Control1", "Trial1", "Trial2", "Control2")
type Metrics = dict[str, dict[str, int]]
type Scores = dict[str, list[str]]


def load(path: Path) -> tuple[Row, str]:
    raw = path.read_bytes()
    return json.loads(raw, object_pairs_hook=unique), hashlib.sha256(raw).hexdigest()


def reference_scores(story: Row, labels: Row) -> Scores:
    # aggregate уже проверил порядок ID и номера. Восстанавливаем приоритет
    # T127 для каждого ID: из одного распределения переходы не получить.
    matches: list[set[str]] = [set() for _ in story["events"]]
    for value in labels["events"]:
        if value != "U":
            for token in value.split():
                matches[int(token[1:]) - 1].add(token[0])
    events = [next((c for c in "XFP" if c in group), "-") for group in matches]
    facts = [v[0] for v in labels["facts"]]
    return {
        "referenceEvents": events,
        "silentEvents": [
            c for c, e in zip(events, story["events"]) if not e["segmentIds"]
        ],
        "facts": facts,
        "uncertainFacts": [
            c for c, f in zip(facts, story["facts"]) if f["certainty"] == "uncertain"
        ],
        "links": [v[0] for v in labels["links"]],
        "roles": [r["result"] for r in labels["roles"]],
        "threadPoints": [
            "+" if number else "-"
            for thread in labels["threads"]
            for _, number in sorted(thread["points"].items())
        ],
    }


def measure(story: Row, run: Row, labels: Row) -> tuple[Metrics, Scores, Row]:
    support = compare(story, run)
    ratings = aggregate(story, run, labels)
    scores = reference_scores(story, labels)
    for key in ("referenceEvents", "silentEvents", "facts", "uncertainFacts"):
        check(counts(scores[key]) == ratings[key], key)
    metrics: Metrics = {"support." + k: v for k, v in support["summary"].items()}
    metrics["support.speakers"] = support["speakerSummary"]
    for i, found in enumerate(ratings.pop("threads"), 1):
        metrics[f"thread.{i}"] = {"found": found, "total": 4}
    metrics["threadPoints"] = {
        "found": scores["threadPoints"].count("+"),
        "total": len(scores["threadPoints"]),
    }
    metrics["mixedFX"] = {
        "count": ratings.pop("mixedFX"),
        "total": len(story["events"]),
    }
    for key, distribution in ratings.items():
        metrics[key] = distribution | {"total": sum(distribution.values())}
    return metrics, scores, support["versions"]


def transitions(before: Scores, after: Scores) -> Metrics:
    result = {}
    for key, old in before.items():
        changes = Counter(f"{a}>{b}" for a, b in zip(old, after[key], strict=True))
        result[key] = dict(changes, total=len(old))
    return result


def repeat(reference: Path, before: Path, after: Path) -> Row:
    story, digest = load(reference)
    variants: Row = {}
    common: Row = {}
    totals: dict[str, Metrics] = {"before": {}, "after": {}, "transitions": {}}
    generations: set[tuple[str, str]] = set()
    for name in VARIANTS:
        pair: Row = {}
        scores: list[Scores] = []
        inputs: Row = {}
        for side, directory in (("before", before), ("after", after)):
            run, run_hash = load(directory / f"{name}-input.json")
            labels, labels_hash = load(directory / f"{name}-labels.json")
            check(labels["referenceSha256"] == digest, "referenceSha256")
            check(labels["runSha256"] == run_hash, "runSha256")
            metrics, values, versions = measure(story, run, labels)
            check(("alignment" in run["transcript"]) == name.startswith("Trial"), name)
            for key in ("sourceTranscriptId", "characters"):
                check(run[key] == common.setdefault(key, run[key]), key)
            for key in ("transcript", "voices"):
                check(run[key] == inputs.setdefault(key, run[key]), f"{name}: {key}")
            for key in ("dialogueId", "analysisId", "narrativeId"):
                identity = (key, versions[key])
                check(identity not in generations, f"{name}: повтор {key}")
                generations.add(identity)
            probes = [(r["speaker"], r["addressee"]) for r in labels["roles"]]
            check(probes == common.setdefault("roles", probes), "roles")
            points = [t["points"].keys() for t in labels["threads"]]
            check(points == common.setdefault("points", points), "points")
            scores.append(values)
            pair[side] = metrics
            pair[side + "Hashes"] = {"runSha256": run_hash, "labelsSha256": labels_hash}
        pair["transitions"] = transitions(*scores)
        variants[name] = pair
        for section, total in totals.items():
            for metric, distribution in pair[section].items():
                bucket = total.setdefault(metric, {})
                for code, count in distribution.items():
                    bucket[code] = bucket.get(code, 0) + count
    return {
        "referenceSha256": digest,
        "variants": variants,
        "totals": totals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "before", "after"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(repeat(args.reference, args.before, args.after)))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
