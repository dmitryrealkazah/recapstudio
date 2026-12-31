"""T134/T141: переходы оценок по ID эталона и независимые кандидаты по ссылкам."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from docs.tools.story_reference import Row, check, index, refs, versions
    from docs.tools.story_repeat import VARIANTS, load
else:
    from story_reference import Row, check, index, refs, versions
    from story_repeat import VARIANTS, load

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


CONTROLS = [
    "a23",
    "a25",
    "a137",
    "a179",
    "a192",
    "a193",
    "a211",
    "a213",
    "a217",
    "a219",
    "a231",
    "a233",
    "a237",
    "a239",
    "e123",
    "e124",
    "e216",
    "e259",
    "e260",
]
STAGES = ("blocks", "scenes", "threads", "plan", "recap")
type Hits = dict[str, list[int]]


def positions(row: Row, key: str, limit: int) -> list[int]:
    ids: list[int] = row[key]
    check(
        isinstance(ids, list)
        and ids
        and all(type(i) is int and 1 <= i <= limit for i in ids)
        and len(set(ids)) == len(ids),
        key,
    )
    return ids


# @requirement REQ-FACT-001
def checked_run(memory: Row, run: Row) -> Row:
    from backend.generation.story_memory import checked
    from backend.inference.local_api import targets
    from backend.ipc.dialogue_commands import STAGES as dialogue_stages

    # Как в dialogue_commands.original: назначения принадлежат записи кэша,
    # но не хронологии, по которой вычислен отпечаток истории.
    dialogue = run["dialogue"].copy()
    models = dialogue.pop("models", {})
    check(models == targets(models, dialogue_stages), "dialogue.models")
    mid = memory["summary"]["insightId"]
    check(checked(memory["answer"], mid, dialogue, run["transcript"]), "история")
    return run | {"dialogue": dialogue}


# @requirement REQ-FACT-008
def check_selection(record: Row, memory: Row, run: Row) -> None:
    from backend.generation.fact_draft import validate_draft

    summary, answer = record["summary"], record["answer"]
    for row, field in (
        (summary, "selectionVersion"),
        (summary, "claimsVersion"),
        (answer, "claimsVersion"),
    ):
        check(type(row.get(field)) is int and row[field] == 1, field)
    mid = summary["memoryId"]
    analysis = run["analysis"]
    check(summary.get("draftAnalysisId") == analysis["analysisId"], "draftAnalysisId")
    validate_draft(
        answer,
        mid,
        memory,
        run["dialogue"],
        run["transcript"],
        Event(),
        analysis,
        summary.get("draftGoal", {}),
    )


# @requirement REQ-PLT-002
def check_passages(answer: Row) -> None:
    owners = [i for i, scene in enumerate(answer["scenes"], 1) for _ in scene["blocks"]]
    physical = [b for scene in answer["scenes"] for b in scene["blocks"]]
    anchors = None
    if "selection" in answer:
        from backend.generation.draft_plan import owners as fact_owners

        anchors = fact_owners(answer, answer["facts"])
    check(len(answer["plan"]) == len(answer["recap"]), "число пунктов и абзацев")
    for i, (point, paragraph) in enumerate(zip(answer["plan"], answer["recap"]), 1):
        for key in ("blockIds", "sceneIds", "factIds"):
            check(point[key] == paragraph[key], f"plan/recap {i}: {key}")
        blocks = positions(point, "blockIds", len(owners))
        if anchors is None:
            scenes = list(dict.fromkeys(owners[b - 1] for b in blocks))
        else:
            sources: set[int] = set()
            for b in blocks:
                block, number = physical[b - 1], owners[b - 1]
                if block["selectedActionIds"] or block["selectedQuestionIds"]:
                    sources.add(number)
                for fact in block["selectedFactIds"]:
                    sources.update(anchors[fact] or {number})
            scenes = sorted(sources)
        check(point["sceneIds"] == scenes, f"plan {i}: sceneIds по blockIds")


# @requirement REQ-PLT-001
def path_hits(
    path: Row,
    events: set[str],
    facts: set[str],
    draft: bool,
    segments: set[str] | None = None,
) -> Hits:
    hits: Hits = {"blocks": [], "scenes": []}
    position = 0
    for number, scene in enumerate(path["scenes"], 1):
        check(scene["blocks"], "blocks")
        relevant = False
        for block in scene["blocks"]:
            position += 1
            physical = bool(events.intersection(block["eventIds"])) or (
                "selection" in path
                and segments is not None
                and bool(segments.intersection(block["questionIds"]))
            )
            if physical or (draft and facts.intersection(block["factIds"])):
                hits["blocks"].append(position)
                relevant |= physical or "selection" not in path
        if relevant or ("selection" in path and facts.intersection(scene["factIds"])):
            hits["scenes"].append(number)
    for key in ("threads", "plan", "recap"):
        hits[key] = []
        for i, row in enumerate(path[key], 1):
            ids = positions(row, "sceneIds", len(path["scenes"]))
            target = "scenes"
            if draft and key != "threads":
                ids = positions(row, "blockIds", position)
                target = "blocks"
            if draft:
                linked = {f for j in ids for f in path[target][j - 1]["factIds"]}
                check(linked == set(row["factIds"]), f"{key} {i}: factIds")
            if set(ids).intersection(hits[target]):
                hits[key].append(i)
    return hits


def source_links(
    draft: Row, story: Row, events: set[str], facts: set[str], segments: list[str]
) -> Row:
    ids = {
        "Fact": facts,
        "Action": {a["id"] for a in story["actions"] if a["eventId"] in events},
        "Question": set(segments),
    }
    result: Row = {}
    for kind, candidates in ids.items():
        available = kind.lower() + "Ids"
        selected = "selected" + kind + "Ids"
        for stage in STAGES:
            for i, row in enumerate(draft[stage], 1):
                for key in row[available]:
                    if key not in candidates:
                        continue
                    item = result.setdefault(
                        key,
                        {"kind": kind, "available": {}, "selected": {}, "claims": []},
                    )
                    item["available"].setdefault(stage, []).append(i)
                    if key in row[selected]:
                        item["selected"].setdefault(stage, []).append(i)
                    if stage == "recap":
                        item["claims"].extend(
                            [i, j]
                            for j, c in enumerate(row["claims"], 1)
                            if c["sourceId"] == key
                        )
    return result


def evaluate(
    case: Row,
    reference: Row,
    frames_by_id: Row,
    run: Row,
    memory: Row,
    paths: Row,
    lengths: Row,
) -> Row:
    silent = "eventId" in reference
    fields = {"segments", "frames", "source", "events", "note", *paths}
    check(case.keys() == fields | {"frameWindow" if silent else "memory"}, "поля")
    check(isinstance(case["note"], str) and case["note"].strip(), "note")
    check(case["source"] in ("F", "P", "X", "-"), "source")
    segments = refs(case, "segments", index(run["transcript"]["segments"], "segmentId"))
    events = run["dialogue"]["events"]
    facts = memory["answer"]["facts"]
    if silent:
        check(not segments and not reference["segmentIds"], "немое событие")
        frames = case["frames"]
        check(
            isinstance(frames, list)
            and frames
            and len(frames) == len(set(frames))
            and set(frames) <= set(reference["frameIds"]),
            "frames",
        )
        window = case["frameWindow"]
        check(isinstance(window, list) and len(window) == 2, "frameWindow")
        lo, hi = window
        check(type(lo) is type(hi) is int and 0 <= lo <= hi, "frameWindow")
        check(
            all(lo <= frames_by_id[f]["timeMs"] <= hi for f in frames),
            "frameWindow: кадр эталона вне окна",
        )
        candidates = [any(lo <= f["timeMs"] <= hi for f in e["frames"]) for e in events]
    else:
        check(case["frames"] == [] and (segments or case["source"] == "-"), "речь")
        candidates = [bool(set(segments).intersection(e["segmentIds"])) for e in events]
    event_ids = {e["eventId"] for e, hit in zip(events, candidates) if hit}
    hits: Hits = {"events": [i for i, hit in enumerate(candidates, 1) if hit]}
    fact_ids = set()
    if not silent:
        hits["memory"] = []
        for i, fact in enumerate(facts, 1):
            if set(segments).intersection(fact["segmentIds"]):
                hits["memory"].append(i)
                fact_ids.add(fact["id"])

    scores = {"source": case["source"]}
    for name, path in paths.items():
        check(case[name].keys() == set(STAGES), name)
        candidates_by_stage = path_hits(
            path, event_ids, fact_ids, name == "draft", set(segments)
        )
        for key, found in candidates_by_stage.items():
            hits[f"{name}.{key}"] = found
    for stage in hits:
        name, _, key = stage.partition(".")
        value = case[name][key] if key else case[name]
        if value != "-":
            check(
                isinstance(value, str)
                and re.fullmatch(r"[FPX][1-9][0-9]*( [1-9][0-9]*)*", value),
                stage,
            )
            numbers = list(map(int, value[1:].split()))
            check(
                len(set(numbers)) == len(numbers)
                and max(numbers) <= lengths[stage]["items"],
                stage,
            )
        scores[stage] = value[0]
    result: Row = {"labels": case, "scores": scores, "candidates": hits}
    if "selection" in paths.get("draft", {}):
        result["sources"] = source_links(
            paths["draft"], memory["answer"]["story"], event_ids, fact_ids, segments
        )
    return result


def summarize(results: Row) -> Row:
    edges: Row = {}
    for ident, result in results.items():
        scores = result["scores"]
        history: dict[str, set[str]] = {}
        for stage, score in scores.items():
            if stage == "source":
                history[stage] = {score}
                continue
            if "." not in stage:
                parents = ["source"]
            else:
                name, key = stage.split(".")
                if key == "blocks":
                    parents = ["events"]
                    if name == "draft" and "memory" in scores:
                        parents.append("memory")
                else:
                    parents = [name + "." + STAGES[STAGES.index(key) - 1]]
            seen = set().union(*(history[p] for p in parents))
            history[stage] = seen | {score}
            for parent in parents:
                old = scores[parent]
                edge = edges.setdefault(
                    f"{parent}>{stage}",
                    {
                        "total": 0,
                        "before": Counter(),
                        "after": Counter(),
                        "pairs": Counter(),
                        "lost": [],
                        "returned": [],
                        "firstX": [],
                        "priorX": [],
                    },
                )
                edge["total"] += 1
                edge["before"][old] += 1
                edge["after"][score] += 1
                edge["pairs"][f"{old}>{score}"] += 1
                if score == "X":
                    edge["priorX" if "X" in seen else "firstX"].append(ident)
                if old != "-" and score == "-":
                    edge["lost"].append(ident)
                if (
                    old == "-"
                    and score in ("F", "P")
                    and history[parent].intersection("FP")
                ):
                    edge["returned"].append(ident)
    return edges


def measure(root: Path, name: str, labels: Path, ids: list[str] = CONTROLS) -> Row:
    check(name in VARIANTS, "вариант")
    marks, digest = load(labels)
    check(len(ids) == len(set(ids)) and ids and marks["cases"].keys() == set(ids), "ID")
    files = ["story.json", f"T132/{name}-input.json", f"{name}-facts.json"]
    if (root / f"{name}-draft.json").is_file():
        files.append(f"{name}-draft.json")
    check(marks["sha256"].keys() == set(files), "набор SHA-256")
    data = []
    for filename in files:
        row, actual = load(root / filename)
        check(marks["sha256"][filename] == actual, "SHA-256 " + filename)
        data.append(row)
    story, run, memory, *draft = data
    versions(story, run)
    has_story = "storyBinding" in memory or bool(
        {"story", "storyDigest"} & memory["answer"].keys()
    )
    if has_story:
        run = checked_run(memory, run)
    references = index(story["facts"], "factId") | index(story["events"], "eventId")
    frames = index(story["frames"], "frameId")
    segments = index(run["transcript"]["segments"], "segmentId")
    events = index(run["dialogue"]["events"], "eventId")
    facts = index(memory["answer"]["facts"], "id")
    for row in events.values():
        refs(row, "segmentIds", segments)
    for row in facts.values():
        refs(row, "segmentIds", segments)
        refs(row, "eventIds", events)
    paths = {"ordinary": run["analysis"] | run["narrative"]}
    mid = memory["summary"]["insightId"]
    if draft:
        answer = draft[0]["answer"]
        check(
            mid and mid == answer["memoryId"] == draft[0]["summary"]["memoryId"],
            "memoryId",
        )
        check(answer["facts"] == memory["answer"]["facts"], "копия памяти")
        if (
            {"selectionVersion", "claimsVersion", "draftGoal", "draftAnalysisId"}
            & draft[0]["summary"].keys()
            or {"selection", "claimsVersion"} & answer.keys()
            or any(
                {
                    "claims",
                    "selectedFactIds",
                    "selectedActionIds",
                    "selectedQuestionIds",
                }
                & row.keys()
                for stage in ("scenes", "threads", "plan", "recap")
                for item in answer[stage]
                for row in (item, *item.get("blocks", []))
            )
        ):
            check(has_story, "история")
            check_selection(draft[0], memory["answer"], run)
        check_passages(answer)
        paths["draft"] = answer

    rows = {"events": list(events.values()), "memory": list(facts.values())}
    for path_name, path in paths.items():
        path["blocks"] = [b for scene in path["scenes"] for b in scene["blocks"]]
        for block in path["blocks"]:
            refs(block, "eventIds", events)
        for key in STAGES:
            stage = path_name + "." + key
            check(isinstance(path[key], list) and path[key], stage)
            rows[stage] = path[key]
            if path_name == "draft":
                for item in path[key]:
                    check(item["memoryId"] == mid, "memoryId " + stage)
                    refs(item, "factIds", facts)
    lengths = {
        stage: {
            "items": len(items),
            "words": sum(
                len(item["summary" if stage.endswith(".scenes") else "text"].split())
                for item in items
            ),
        }
        for stage, items in rows.items()
    }
    results = {}
    for ident in ids:
        check(re.fullmatch(r"[ae][1-9][0-9]*", ident) and ident in references, ident)
        ref = references[ident]
        if "eventId" in ref:
            refs(ref, "frameIds", frames)
        try:
            results[ident] = evaluate(
                marks["cases"][ident], ref, frames, run, memory, paths, lengths
            )
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{ident}: {exc}") from exc
    return {
        "variant": name,
        "sha256": marks["sha256"],
        "labelsSha256": digest,
        "lengths": lengths,
        "lengthSelection": "unknown",
        "cause": "unknown",
        "sourceX": [i for i in ids if results[i]["scores"]["source"] == "X"],
        "cases": results,
        "transitions": summarize(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--name", required=True, choices=VARIANTS)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--ids", nargs="+", default=CONTROLS)
    args = parser.parse_args()
    try:
        print(json.dumps(measure(args.archive, args.name, args.labels, args.ids)))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
