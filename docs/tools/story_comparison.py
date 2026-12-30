"""T127: подсчёт готовых смысловых оценок для проверенных входов T126."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from docs.tools.story_reference import Row, check, index, unique
else:
    from story_reference import Row, check, index, unique


PROBES = (
    (5, 8),
    (7, 13),
    (17, 24),
    (48, 71),
    (119, 189),
    (122, 193),
    (126, 203),
    (137, 225),
    (179, 293),
    (219, 350),
    (231, 370),
    (233, 371),
    (240, 380),
    (242, 382),
)


def ratings(labels: Row, key: str, size: int) -> list[Any]:
    values: list[Any] = labels[key]
    check(isinstance(values, list) and len(values) == size, key)
    return values


def counts(values: list[str], codes: str = "FPX-") -> dict[str, int]:
    return {c: values.count(c) for c in codes}


def position(token: str, limit: int) -> int:
    check(re.fullmatch(r"[FPX][1-9][0-9]*", token), "код оценки")
    number = int(token[1:])
    check(number <= limit, "номер вне диапазона")
    return number


def event_scores(reference: list[Row], values: list[str]) -> Row:
    matches: list[set[str]] = [set() for _ in reference]
    reverse = []
    for value in values:
        if value == "U":
            reverse.append("U")
            continue
        seen: dict[int, str] = {}
        for token in value.split(" "):
            number = position(token, len(matches))
            check(number not in seen, "повтор события")
            seen[number] = token[0]
            matches[number - 1].add(token[0])
        reverse.append(next(c for c in "XPF" if c in seen.values()))

    forward = [next((c for c in "XFP" if c in m), "-") for m in matches]
    silent = [c for c, e in zip(forward, reference) if not e["segmentIds"]]
    return {
        "referenceEvents": counts(forward),
        "silentEvents": counts(silent),
        "mixedFX": sum({"F", "X"} <= m for m in matches),
        "runEvents": counts(reverse, "FPXU"),
    }


def role_scores(story: Row, events: Row, labels: Row) -> Row:
    facts = index(story["facts"], "factId")
    segments = index(story["segments"], "segmentId")
    people = index(story["characters"], "id")
    results = dict.fromkeys(("++", "+-", "-+", "--"), 0)
    for probe, (a, s) in zip(ratings(labels, "roles", len(PROBES)), PROBES):
        fid, sid = probe["fact"], probe["segment"]
        check((fid, sid) == (f"a{a}", f"s{s}"), "порядок проб")
        fact = facts[fid]
        check(sid in segments and sid in fact["segmentIds"], fid)
        for role in ("speaker", "addressee"):
            check(
                probe[role] in people
                and any(
                    r["segmentId"] == sid
                    and r["role"] == role
                    and r["characterId"] == probe[role]
                    for r in fact["roles"]
                ),
                role,
            )
        eid, result = probe["event"], probe["result"]
        check(result in results, "result")
        if eid == "":
            check(result == "--" and probe["text"] == "", "нет события")
        else:
            check(events[eid]["text"] == probe["text"], "текст события")
        results[result] += 1
    return results


def aggregate(story: Row, run: Row, labels: Row) -> Row:
    narrative = run["narrative"]
    events = index(run["dialogue"]["events"], "eventId")
    for rows, key, prefix in (
        (story["events"], "eventId", "e"),
        (run["dialogue"]["events"], "eventId", "e"),
        (story["facts"], "factId", "a"),
    ):
        check(isinstance(rows, list), key)
        for i, row in enumerate(rows, 1):
            check(row[key] == f"{prefix}{i}", key)
    report = event_scores(story["events"], ratings(labels, "events", len(events)))
    for field, target in (("facts", "recap"), ("links", "links")):
        values = ratings(labels, field, len(story[field]))
        for value in values:
            if value != "-":
                position(value, len(narrative[target]))
        report[field] = counts([v[0] for v in values])
    report["uncertainFacts"] = counts(
        [
            v[0]
            for f, v in zip(story["facts"], labels["facts"])
            if f["certainty"] == "uncertain"
        ]
    )

    size = sum(
        len(re.split(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z«])", paragraph["text"]))
        for paragraph in narrative["recap"]
    )
    sentences = ratings(labels, "sentences", size)
    for value in sentences:
        check(value == "F" or re.fullmatch(r"[PXU] \S[^\r\n]*", value), "sentences")
    report["sentences"] = counts([v[0] for v in sentences], "FPXU")

    scores = []
    threads = ratings(labels, "threads", len(story["threads"]))
    for i, (thread, label) in enumerate(zip(story["threads"], threads), 1):
        check(thread["threadId"] == i and thread["title"] == label["title"], "threads")
        points = label["points"]
        check(isinstance(points, dict) and len(points) == 4, "points")
        for name, number in points.items():
            check(
                name.strip()
                and type(number) is int
                and 0 <= number <= len(narrative["threads"]),
                "points",
            )
        scores.append(sum(number > 0 for number in points.values()))
    report["threads"] = scores
    report["roles"] = role_scores(story, events, labels)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "run", "labels"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        reference, run, raw = (
            p.read_bytes() for p in (args.reference, args.run, args.labels)
        )
        labels = json.loads(raw, object_pairs_hook=unique)
        hashes = {
            "referenceSha256": hashlib.sha256(reference).hexdigest(),
            "runSha256": hashlib.sha256(run).hexdigest(),
        }
        for key, digest in hashes.items():
            check(labels[key] == digest, key)
        report = aggregate(
            json.loads(reference, object_pairs_hook=unique),
            json.loads(run, object_pairs_hook=unique),
            labels,
        )
        print(
            json.dumps(
                hashes | {"labelsSha256": hashlib.sha256(raw).hexdigest()} | report
            )
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
