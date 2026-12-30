"""T126: кандидаты по общим источникам, без оценки содержания."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

type Row = dict[str, Any]
type Index = dict[str, Row]
type Group = tuple[tuple[str, ...], tuple[str, ...]]


def check(ok: object, field: str) -> None:
    if not ok:
        raise ValueError(f"Неверные данные: {field}")


def unique(pairs: list[tuple[str, Any]]) -> Row:
    result = dict(pairs)
    check(len(result) == len(pairs), "повтор поля")
    return result


def index(rows: list[Row], key: str) -> Index:
    check(isinstance(rows, list), key)
    result = {r[key]: r for r in rows}
    check(
        len(result) == len(rows)
        and all(isinstance(k, str) and k.strip() for k in result),
        key,
    )
    return result


def refs(row: Row, key: str, target: Index) -> list[str]:
    ids: list[str] = row[key]
    check(
        isinstance(ids, list)
        and len(ids) == len(set(ids))
        and set(ids) <= target.keys(),
        key,
    )
    return ids


# @requirement REQ-SCN-002
def scenes(
    rows: list[Row], events: Index, narrative: Row, reference: bool
) -> dict[str, int]:
    owner: dict[str, int] = {}
    for number, scene in enumerate(rows, 1):
        if reference or "sceneId" in scene:
            check(
                type(scene["sceneId"]) is int and scene["sceneId"] == number, "sceneId"
            )
        check(scene["blocks"], "blocks")
        for block in scene["blocks"]:
            check(block["eventIds"], "eventIds")
            for eid in refs(block, "eventIds", events):
                check(eid not in owner, eid)
                owner[eid] = number
    check(list(owner) == list(events), "порядок или состав событий")
    check(isinstance(narrative["links"], list), "links")
    for link in narrative["links"]:
        start, end = link["fromScene"], link["toScene"]
        check(
            type(start) is type(end) is int and 1 <= start < end <= len(rows), "links"
        )
    # @requirement REQ-PLT-002
    for key in ["threads"] if reference else ["threads", "plan", "recap"]:
        check(isinstance(narrative[key], list), key)
        for item in narrative[key]:
            ids = item["sceneIds"]
            check(
                isinstance(ids, list)
                and ids
                and all(type(i) is int and 1 <= i <= len(rows) for i in ids)
                and ids == sorted(set(ids)),
                key,
            )
    return owner


def versions(story: Row, run: Row) -> Row:
    source = story["source"]
    check(story["formatVersion"] == "1.0", "formatVersion")
    check(
        re.fullmatch(r"sha256:[a-f0-9]{64}", source["sourceId"])
        and run["sourceId"] == source["sourceId"],
        "sourceId",
    )
    t, d, a, n = (run[k] for k in ("transcript", "dialogue", "analysis", "narrative"))
    for row in (source, run, t, d):
        check(
            type(row["streamIndex"]) is int
            and row["streamIndex"] == source["streamIndex"] >= 0,
            "streamIndex",
        )
    source_id = t["transcriptId"]
    if "alignment" in t:
        source_id = t["alignment"]["sourceTranscriptId"]
        check(source_id != t["transcriptId"], "sourceTranscriptId")
    check(
        isinstance(source_id, str)
        and source_id.strip()
        and source_id == run.get("sourceTranscriptId"),
        "sourceTranscriptId",
    )
    result = {"sourceTranscriptId": source_id}
    for key, row, child in (
        ("transcriptId", t, d),
        ("dialogueId", d, a),
        ("analysisId", a, n),
        ("narrativeId", n, n),
    ):
        value = row[key]
        check(isinstance(value, str) and value.strip() and child[key] == value, key)
        result[key] = value
    return result


def transcript(data: Row, duration: int) -> Index:
    rows = index(data["segments"], "segmentId")
    last = 0
    for sid, row in rows.items():
        start, end = row["startMs"], row["endMs"]
        check(type(start) is type(end) is int and last <= start < end <= duration, sid)
        check(isinstance(row["text"], str) and row["text"].strip(), sid)
        last = start
    return rows


def validate_run(run: Row, segments: Index, events: Index, duration: int) -> Index:
    voices = index(run["voices"], "segmentId")
    check(voices.keys() == segments.keys(), "voices")
    for sid, voice in voices.items():
        check(
            all(voice[k] == segments[sid][k] for k in ("startMs", "endMs", "text")), sid
        )
        basis, face, status = voice["basis"], voice["faceId"], voice["status"]
        if basis in ("direct", "profile"):
            check(isinstance(face, str) and face.strip() and status == "candidate", sid)
        else:
            check(
                basis in ("unknown", "narrator") and face == "" and status == basis, sid
            )
    for line in run["dialogue"]["lines"]:
        check(refs(line, "eventIds", events), "lines")
    times: dict[str, int] = {}
    for event in events.values():
        ids = refs(event, "segmentIds", segments)
        check(ids or event.get("frames"), event["eventId"])
        speakers = index(event.get("speakers", []), "segmentId")
        check(speakers.keys() == set(ids), "speakers")
        for sid, speaker in speakers.items():
            check(
                all(
                    speaker[k] == voices[sid][k]
                    for k in ("faceId", "basis", "startMs", "endMs", "text")
                ),
                sid,
            )
        for fid, frame in index(event.get("frames", []), "frameId").items():
            time = frame["timeMs"]
            check(
                type(time) is int
                and 0 <= time < duration
                and times.setdefault(fid, time) == time,
                fid,
            )
    return voices


def tokens(row: Row) -> list[str]:
    return re.findall(r"[^\W_]+", row["text"].casefold().replace("ё", "е"))


def align(left: Index, right: Index) -> Index:
    groups: set[Group] = set()
    for single, many in ((left, right), (right, left)):
        words = {k: tokens(r) for k, r in many.items()}
        rows = list(many.items())
        for sid, row in single.items():
            target = tokens(row)
            if not target:
                continue
            for i, (_, first) in enumerate(rows):
                if first["endMs"] <= row["startMs"]:
                    continue
                if first["startMs"] >= row["endMs"]:
                    break
                ids: list[str] = []
                offset = 0
                for key, part in rows[i:]:
                    if (
                        part["startMs"] >= row["endMs"]
                        or part["endMs"] <= row["startMs"]
                        or not words[key]
                        or target[offset : offset + len(words[key])] != words[key]
                    ):
                        break
                    ids.append(key)
                    offset += len(words[key])
                    if offset == len(target):
                        groups.add(
                            ((sid,), tuple(ids))
                            if single is left
                            else (tuple(ids), (sid,))
                        )
                        break
    by_source: dict[str, list[Group]] = defaultdict(list)
    used = Counter(k for _, ids in groups for k in ids)
    for group in sorted(groups):
        for sid in group[0]:
            by_source[sid].append(group)
    result = {}
    for sid in left:
        options = by_source[sid]
        candidates = sorted({k for _, ids in options for k in ids})
        status = "missing"
        if options:
            src, dst = options[0]
            if any(len(by_source[k]) > 1 for k in src) or any(used[k] > 1 for k in dst):
                status = "ambiguous"
            else:
                status = (
                    "merged" if len(src) > 1 else "split" if len(dst) > 1 else "exact"
                )
        result[sid] = {"status": status, "candidates": candidates}
    return result


# @requirement REQ-CAST-010
def speakers(
    segments: Index, expected: dict[str, set[str]], voices: Index, mapping: Row
) -> Row:
    counts = dict.fromkeys(
        ("conflict", "excluded", "unknown", "unmapped", "correct", "wrong"), 0
    )
    for sid, people in expected.items():
        match = segments[sid]
        match["expected"] = sorted(people)
        if len(people) != 1:
            status = "conflict"
        elif match["status"] != "exact":
            status = "excluded"
        else:
            face = voices[match["candidates"][0]]["faceId"]
            match["faceId"] = face
            if not face:
                status = "unknown"
            elif face not in mapping:
                status = "unmapped"
            else:
                status = "correct" if mapping[face] in people else "wrong"
        match["speaker"] = status
        counts[status] += 1
    return counts | {
        "total": len(expected),
        "eligible": len(expected) - counts["excluded"] - counts["conflict"],
    }


def compare(story: Row, run: Row) -> Row:
    chain = versions(story, run)
    duration = story["source"]["durationMs"]
    check(type(duration) is int and duration > 0, "durationMs")
    source = transcript(story, duration)
    saved = transcript(run["transcript"], duration)
    chars = index(story["characters"], "id")
    mapping = run["characters"]
    check(
        isinstance(mapping, dict)
        and all(k.strip() and v in chars for k, v in mapping.items()),
        "characters",
    )
    frames = index(story["frames"], "frameId")
    for frame in frames.values():
        refs(frame, "characterIds", chars)
        check(
            type(frame["timeMs"]) is int and 0 <= frame["timeMs"] < duration, "timeMs"
        )
    events = index(story["events"], "eventId")
    facts = index(story["facts"], "factId")
    target = index(run["dialogue"]["events"], "eventId")
    voices = validate_run(run, saved, target, duration)
    segments = align(source, saved)
    owner = scenes(run["analysis"]["scenes"], target, run["narrative"], False)
    original = scenes(story["scenes"], events, story, True)
    by_phrase: dict[str, set[str]] = defaultdict(set)
    times: list[tuple[int, str]] = []
    for eid, event in target.items():
        for sid in event["segmentIds"]:
            by_phrase[sid].add(eid)
        times.extend((f["timeMs"], eid) for f in event.get("frames", []))

    def phrases(row: Row) -> set[str]:
        return {
            eid
            for sid in refs(row, "segmentIds", source)
            for k in segments[sid]["candidates"]
            for eid in by_phrase[k]
        }

    matched = {}
    blocks: dict[str, set[str]] = defaultdict(set)
    for eid, event in events.items():
        refs(event, "actorIds", chars)
        frame_ids = refs(event, "frameIds", frames)
        found = phrases(event)
        if not event["segmentIds"]:
            check(frame_ids, eid)
            found = {
                key
                for fid in frame_ids
                for time, key in times
                if abs(time - frames[fid]["timeMs"]) <= 1000
            }
        matched[eid] = found
        blocks[str(original[eid])].update(found)

    # @requirement REQ-FACT-001
    expected: dict[str, set[str]] = defaultdict(set)
    assertions = {}
    for fid, fact in facts.items():
        refs(fact, "knownBy", chars)
        found = phrases(fact)
        for eid in refs(fact, "eventIds", events):
            found.update(matched[eid])
        check(fact["eventIds"] or fact["segmentIds"], fid)
        assertions[fid] = found
        check(isinstance(fact["roles"], list), "roles")
        for role in fact["roles"]:
            sid, person = role["segmentId"], role["characterId"]
            check(sid in fact["segmentIds"] and person in chars, fid)
            if role["role"] == "speaker":
                expected[sid].add(person)

    report: Row = {
        "versions": chain,
        "segments": segments,
        "speakerSummary": speakers(segments, expected, voices, mapping),
    }
    counts = Counter(r["status"] for r in segments.values())
    statuses = ("exact", "split", "merged", "ambiguous", "missing")
    summary: Row = {
        "segments": {"total": len(segments), **{k: counts[k] for k in statuses}}
    }
    for key, rows in (("events", matched), ("scenes", blocks), ("facts", assertions)):
        report[key] = {
            k: {"candidates": sorted(ids), "sceneIds": sorted({owner[i] for i in ids})}
            for k, ids in rows.items()
        }
        summary[key] = {
            "total": len(rows),
            "missing": sum(not ids for ids in rows.values()),
            "multiple": sum(len(ids) > 1 for ids in rows.values()),
        }
    return report | {"summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    # @requirement REQ-GEN-015
    try:
        data = args.reference.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        check(digest == args.sha256.lower(), "SHA-256")
        raw = args.run.read_bytes()
        report = compare(
            json.loads(data, object_pairs_hook=unique),
            json.loads(raw, object_pairs_hook=unique),
        )
        print(
            json.dumps(
                report
                | {
                    "referenceSha256": digest,
                    "runSha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
