"""Конечная разметка линий и границ выбранного варианта."""

import json
from contextlib import nullcontext
from itertools import combinations
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation.dialogue import Json, _Budget
from backend.generation.draft_structure import _bridges, draft_scenes, draft_structure
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.inference.server import Cancelled, ServerError
from tests.integration.test_draft_selection_flow import _series
from tests.integration.test_fact_draft_flow import STAGES, VERSION, _answer, _request
from tests.integration.test_fact_review_flow import _TARGET, _reply

SMALL = _Budget({**_TARGET, "context": 12288})
EMPTY: Json = {"threads": [], "links": []}


def _catalogue(n: int) -> Json:
    return {
        "memoryId": VERSION,
        "selection": {},
        "scenes": [
            {
                "title": "Встреча",
                "summary": "Встретились.",
                "importance": "high",
                "blocks": [{}],
                "throughMs": i * 100,
                "factIds": [],
                "selectedFactIds": [],
                "selectedActionIds": [],
                "selectedQuestionIds": [],
            }
            for i in range(1, n + 1)
        ],
    }


def _fields(body: Json, limits: _Budget = SMALL) -> Json:
    assert (
        sum(len(m["content"].encode()) for m in body["messages"])
        + len(json.dumps(body["response_format"]))
        <= limits.available
    )
    fields: Json = body["response_format"]["json_schema"]["schema"]["properties"]
    return fields


def _mask(ids: list[int], chosen: list[int]) -> Json:
    return {f"s{i}": int(i in chosen) for i in reversed(ids)}


def _assert_mask(schema: Json, ids: list[int], last: bool = False) -> None:
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert schema["required"] == [f"s{i}" for i in ids]
    assert schema["properties"] == {
        f"s{i}": {"type": "integer", "enum": [1] if last and i == ids[-1] else [0, 1]}
        for i in ids
    }


# @verifies REQ-PLT-001
@pytest.mark.parametrize("fault", ["ok", "rewind", "overfull", "cancel"])
def test_full_arrays_continue_without_limiting_the_number_of_lines_or_links(
    fault: str,
) -> None:
    ids = list(range(1, 13))
    lines = [[i] for i in ids]
    pairs = [list(pair) for pair in combinations(ids, 2)]
    stop = Event()
    cursors = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "threadText":
            assert fault == "ok"
            return _reply(_answer(stage, data))
        assert stage == "threads" and [s[0] for s in data["scenes"]] == ids
        fields = _fields(body)
        after = data.get("after", {})
        cursors.append(after)
        result: Json = {}
        for key, all_rows in (("threads", lines), ("links", pairs)):
            cap = fields[key]["maxItems"]
            if after and key not in after:
                assert cap == 0
            start = all_rows.index(after[key]) + 1 if key in after else 0
            if fault == "rewind" and start:
                start -= 1
            values = all_rows[start : start + cap + int(fault == "overfull")]
            result[key] = [
                {"sceneIds": _mask(ids, v)}
                if key == "threads"
                else {"fromScene": v[0], "toScene": v[1]}
                for v in values
            ]
        if fault == "cancel" and after:
            stop.set()
        return _reply(result)

    def run() -> Json:
        return draft_structure(
            Mock(chat=chat), stop, SMALL, _catalogue(len(ids)), [[]] * len(ids)
        )

    if fault == "ok":
        answer = run()
        assert [t["sceneIds"] for t in answer["threads"]] == lines
        assert [[l["fromScene"], l["toScene"]] for l in answer["links"]] == pairs
        assert cursors[0] == {} and set(cursors[1]) == {"threads", "links"}
    else:
        with pytest.raises(Cancelled if fault == "cancel" else ServerError):
            run()


# @verifies REQ-FACT-008
@pytest.mark.parametrize("rows", [[], [[]], [[1, 1]], [[2, 1]], [[True]], [[5]]])
def test_legacy_arrays_still_require_valid_visible_numbers(
    rows: list[list[int]],
) -> None:
    reply = _reply({"threads": [{"sceneIds": v} for v in rows], "links": []})
    server = Mock()
    server.chat.return_value = reply
    with pytest.raises(ServerError, match="threads"):
        draft_structure(server, Event(), SMALL, _catalogue(4), [[]] * 4)
    assert server.chat.call_count == 2


# @verifies REQ-FACT-008
# @verifies REQ-PLT-001
def test_selected_variant_reconstructs_overlapping_threads_and_links() -> None:
    story, speech, memory, analysis = _series(25)
    card = analysis["scenes"][0]
    analysis["scenes"] = [{**card, "blocks": [b]} for b in card["blocks"]]
    ids = list(range(1, 26))
    lines = [ids, ids[::2], ids[1::2]]
    links = [{"fromScene": 1, "toScene": i} for i in ids[1:]]
    requests = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "threads":
            requests.append(stage)
            assert [s[0] for s in data["scenes"]] == ids
            assert list(data["selected"].values()) == [[f"fact{i}"] for i in ids]
            fields = _fields(body, _Budget(_TARGET))
            _assert_mask(fields["threads"]["items"]["properties"]["sceneIds"], ids)
            assert (
                fields["threads"]["minItems"] == 1
                and fields["threads"]["maxItems"] >= 3
            )
            assert 24 <= fields["links"]["maxItems"] <= 300
            return _reply(
                {
                    "threads": [{"sceneIds": _mask(ids, row)} for row in lines],
                    "links": links,
                }
            )
        if stage == "threadText":
            # @verifies REQ-PLT-006
            visible = [s[0] for s in data["scenes"]]
            assert [f["id"] for f in data["facts"]] == [f"fact{i}" for i in visible]
            assert data["throughMs"] == max(data["sources"])[0]
            assert max(s[0] for s in data["scenes"]) == max(
                [l["toScene"] for l in data["links"]]
                + [t["sceneIds"][-1] for t in data["threads"]]
            )
        if stage == "boundaries":
            requests.append(stage)
            assert data["threads"] == lines
            _assert_mask(_fields(body, _Budget(_TARGET))["ends"], ids, True)
            return _reply({"ends": _mask(ids, [8, 17, 25])})
        return _reply(_answer(stage, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        answer = generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            Event(),
            Mock(),
            VERSION,
            analysis=analysis,
        )
    assert requests == ["threads", "boundaries"]
    assert [t["sceneIds"] for t in answer["threads"]] == lines
    assert [(l["fromScene"], l["toScene"]) for l in answer["links"]] == [
        (1, i) for i in ids[1:]
    ]
    assert [p["sceneIds"][-1] for p in answer["plan"]] == [8, 17, 25]
    saved = json.loads(json.dumps(answer))
    validate_draft(saved, VERSION, memory, story, speech, Event(), analysis)
    assert saved == answer


# @verifies REQ-PLT-001
# @verifies REQ-GEN-011
def test_small_bridge_preserves_sparse_catalogue_and_all_cross_page_pairs() -> None:
    answer = _catalogue(96)
    for scene in answer["scenes"]:
        scene.update(title="Сцена. " * 80, summary="Описание. " * 100)
    pairs: set[tuple[int, int]] = set()

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        assert stage == "bridges"
        ids = [s[0] for s in data["scenes"]]
        fields = _fields(body)
        assert fields["threads"]["minItems"] == 0
        _assert_mask(fields["threads"]["items"]["properties"]["sceneIds"], ids)
        pairs.update(combinations(ids, 2))
        if 5 not in ids or 80 not in ids:
            return _reply(EMPTY)
        assert 40 not in ids
        edge = fields["links"]["items"]["properties"]
        assert 40 not in edge["fromScene"]["enum"] and 40 not in edge["toScene"]["enum"]
        return _reply(
            {
                "threads": [{"sceneIds": _mask(ids, [5, 80])}],
                "links": [{"fromScene": 5, "toScene": 80}],
            }
        )

    result = _bridges(
        Mock(chat=chat), Event(), SMALL, answer, [32, 64, 96], EMPTY, [[]] * 96
    )
    assert result == {
        "threads": [{"sceneIds": [5, 80]}],
        "links": [{"fromScene": 5, "toScene": 80}],
    }
    assert all(
        (a, b) in pairs
        for a, b in combinations(range(1, 97), 2)
        if (a - 1) // 32 != (b - 1) // 32
    )


# @verifies REQ-PLT-001
# @verifies REQ-GEN-011
@pytest.mark.parametrize(
    "decision", ["join", "none", "uncertain", "refusal", "invalid", "length", "cancel"]
)
def test_split_bridge_needs_explicit_continuation_across_three_groups(
    decision: str,
) -> None:
    answer = _catalogue(96)
    for i, scene in enumerate(answer["scenes"], 1):
        scene.update(title="Сцена. " * 80, summary="Описание. " * 100)
        if i > 80:
            scene["title"] = "Будущее"
    fragments = [[5, 80], [6, 80], [22, 80]]
    calls = []
    stop = Event()

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        fields = _fields(body)
        ids = [s[0] for s in data["scenes"]]
        if stage == "bridges":
            assert not {5, 22, 80}.issubset(ids)
            rows = [
                {"sceneIds": _mask(ids, row)}
                for row in fragments
                if set(row) <= set(ids)
            ]
            return _reply({"threads": rows, "links": []})
        assert stage == "bridgeJoin"
        assert data["throughMs"] == 8000 and "Будущее" not in str(data)
        candidates = data["candidates"]
        assert fields == {
            "join": {"type": "string", "enum": ["none", "uncertain", *candidates]}
        }
        assert ids == sorted(set(data["line"]).union(*candidates.values()))
        calls.append(data["line"])
        if len(calls) == 1 or decision in ("length", "invalid"):
            assert ids == [5, 6, 22, 80]
            assert (
                data["line"] == [22, 80] and list(candidates.values()) == fragments[:2]
            )
        else:
            assert data["line"] == ([22, 80] if len(calls) == 2 else [5, 22, 80])
            assert list(candidates.values()) == [[6, 80]]
            return _reply({"join": "none"})
        reply = _reply(
            {
                "join": {"none": "none", "uncertain": "uncertain", "invalid": "t7"}.get(
                    decision, "t0"
                )
            }
        )
        if decision == "refusal":
            reply["choices"][0]["message"]["refusal"] = "Нет"
        if decision == "length":
            reply["choices"][0]["finish_reason"] = "length"
        if decision == "cancel":
            stop.set()
        return reply

    def run() -> Json:
        return _bridges(
            Mock(chat=chat), stop, SMALL, answer, [32, 64, 96], EMPTY, [[]] * 96
        )

    if decision in ("refusal", "invalid", "length", "cancel"):
        with pytest.raises(Cancelled if decision == "cancel" else ServerError):
            run()
        assert len(calls) == (2 if decision in ("invalid", "length") else 1)
        return
    result = run()
    assert not result["links"]
    lines = [t["sceneIds"] for t in result["threads"]]
    if decision == "join":
        assert lines == [[6, 80], [5, 22, 80]] and len(calls) == 3
    else:
        assert lines == fragments and len(calls) == 1


# @verifies REQ-PLT-001
# @verifies REQ-PLT-006
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shared,others", [(5, (22, 23)), (22, (5, 6))])
def test_shared_fragment_can_confirm_two_distinct_lines(
    reverse: bool, shared: int, others: tuple[int, int]
) -> None:
    answer = _catalogue(96)
    for scene in answer["scenes"]:
        scene.update(title="Сцена. " * 80, summary="Описание. " * 100)
    correction = {"scene": 80, "summaryParts": ["Письмо не отправили."]}
    answer["scenes"][79].update(
        summary="Отправили.",
        changes=correction,
        selectedFactIds=["f80"],
        factIds=["f80"],
    )
    sources: list[list[Json]] = [[] for _ in range(96)]
    for i, phrase in [(80, "Нет, письмо осталось у меня."), (81, "Поздняя развязка.")]:
        sources[i - 1] = [
            {
                "eventIds": [f"e{i}"],
                "timeMs": i * 100,
                "roles": {"speaker": [{"segmentId": f"p{i}"}]},
                "facts": [{"id": f"f{i}", "kind": "fact", "text": phrase}],
                "segmentIds": [f"p{i}"],
                "speech": [phrase],
            }
        ]
    wanted = {tuple(sorted((shared, i, 80))) for i in others}
    confirmed = []
    joins = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        _fields(body)
        ids = [s[0] for s in data["scenes"]]
        assert [s[1] for s in data["scenes"]] == [(i - 1) // 32 + 1 for i in ids]
        if 80 in ids:
            assert data["selected"]["80"] == ["f80"]
            assert data["changes"]["80"] == correction
            assert data["scenes"][ids.index(80)][3] == "Отправили."
            assert data["speech"][0] == {
                "segmentId": "p80",
                "text": "Нет, письмо осталось у меня.",
            }
            assert data["facts"][0]["id"] == "f80"
            assert data["eventEvidence"][0]["roles"]["speaker"][0]["segmentId"] == "p80"
        if stage == "bridges":
            refs = sorted((shared, *others), reverse=reverse)
            rows = [
                {"sceneIds": _mask(ids, [i, 80])}
                for i in refs
                if i in ids and 80 in ids
            ]
            return _reply({"threads": rows, "links": []})
        assert stage == "bridgeJoin"
        assert max(ids) == 80 and data["throughMs"] == 8000
        assert "Поздняя развязка" not in str(data) and "p81" not in str(data)
        joins.append(data["line"])
        for key, row in data["candidates"].items():
            union = tuple(sorted(set(data["line"] + row)))
            if union in wanted:
                confirmed.append(union)
                return _reply({"join": key})
        return _reply({"join": "none"})

    result = _bridges(
        Mock(chat=chat), Event(), SMALL, answer, [32, 64, 96], EMPTY, sources
    )
    assert sorted(confirmed) == sorted(wanted)
    assert sorted(tuple(t["sceneIds"]) for t in result["threads"]) == sorted(wanted)
    assert len(joins) <= 4


# @verifies REQ-PLT-001
def test_continuation_across_three_original_chunks_without_overflow() -> None:
    limits = _Budget(_TARGET)
    answer = _catalogue(257)
    requests = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        _fields(body, limits)
        ids = [s[0] for s in data["scenes"]]
        requests.append(stage)
        if stage == "bridgeJoin":
            assert ids == [1, 129, 257]
            assert data["line"] == [129, 257]
            assert data["candidates"] == {"t0": [1, 129]}
            return _reply({"join": "t0"})
        assert stage == "bridges"
        assert [s[1] for s in data["scenes"]] == [(i - 1) // 128 + 1 for i in ids]
        rows = [
            {"sceneIds": _mask(ids, row)}
            for row in ([1, 129], [129, 257])
            if set(row) <= set(ids) and "after" not in data
        ]
        return _reply({"threads": rows, "links": []})

    result = _bridges(
        Mock(chat=chat), Event(), limits, answer, [128, 256, 257], EMPTY, [[]] * 257
    )
    assert result == {"threads": [{"sceneIds": [1, 129, 257]}], "links": []}
    assert requests[-1] == "bridgeJoin" and requests.count("bridgeJoin") == 1


# @verifies REQ-PLT-001
@pytest.mark.parametrize("fault", ["same_line", "same_link", "gap", "legacy_gap"])
def test_bridge_rejects_an_invisible_or_local_reference(fault: str) -> None:
    answer = _catalogue(96)

    def chat(body: Json) -> Json:
        _, data = _request(body)
        ids = [s[0] for s in data["scenes"]]
        if 5 not in ids or 80 not in ids:
            return _reply(EMPTY)
        assert 40 not in ids
        if fault == "same_line":
            return _reply({**EMPTY, "threads": [{"sceneIds": _mask(ids, [4, 5])}]})
        if fault == "legacy_gap":
            return _reply({**EMPTY, "threads": [{"sceneIds": [5, 40, 80]}]})
        return _reply(
            {
                **EMPTY,
                "links": [
                    {"fromScene": 5, "toScene": 6 if fault == "same_link" else 40}
                ],
            }
        )

    with pytest.raises(ServerError, match="bridges"):
        _bridges(
            Mock(chat=chat), Event(), SMALL, answer, [32, 64, 96], EMPTY, [[]] * 96
        )


# @verifies REQ-PLT-001
@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "zero",
        "missing",
        "extra",
        "bool",
        "value",
        "array",
        "mixed",
        "repeat",
        "bad_link",
        "reverse",
        "duplicate_link",
        "length",
        "cancel",
    ],
)
def test_rejects_bad_masks_and_unfinished_output(bridge: bool, fault: str) -> None:
    stop = Event()
    answer = _catalogue(4)

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        assert stage == ("bridges" if bridge else "threads")
        ids = [s[0] for s in data["scenes"]]
        mask = _mask(ids, [1, 4])
        line: Json = {"sceneIds": mask}
        result: Json = {"threads": [line], "links": []}
        if fault == "zero":
            line["sceneIds"] = _mask(ids, [])
        elif fault == "missing":
            del mask["s2"]
        elif fault == "extra":
            mask["s9"] = 0
        elif fault == "bool":
            mask["s1"] = True
        elif fault == "value":
            mask["s1"] = 2
        elif fault == "array":
            line["sceneIds"] = [1, 4]
        elif fault == "mixed":
            result["threads"].append({"sceneIds": [2, 4]})
        elif fault == "repeat":
            result["threads"].append(line)
        elif fault == "bad_link":
            result["links"] = [{"fromScene": 1, "toScene": 9}]
        elif fault == "reverse":
            result["links"] = [{"fromScene": 4, "toScene": 1}]
        elif fault == "duplicate_link":
            result["links"] = [{"fromScene": 1, "toScene": 4}] * 2
        reply = _reply(result)
        if fault == "length":
            reply["choices"][0]["finish_reason"] = "length"
        if fault == "cancel":
            stop.set()
        return reply

    server = Mock(chat=Mock(side_effect=chat))
    with pytest.raises(Cancelled if fault == "cancel" else ServerError):
        if bridge:
            _bridges(server, stop, SMALL, answer, [2, 4], EMPTY, [[]] * 4)
        else:
            draft_structure(server, stop, SMALL, answer, [[]] * 4)
    assert server.chat.call_count == (1 if fault == "cancel" else 2)


# @verifies REQ-FACT-008
@pytest.mark.parametrize("stage", ["scenes", "boundaries"])
@pytest.mark.parametrize(
    "fault", ["ok", "last", "missing", "bool", "length", "duplicate", "array"]
)
def test_selected_ends_are_fixed_and_last_is_required(stage: str, fault: str) -> None:
    answer = _catalogue(4)
    answer.update(threads=[], links=[])
    ids = [1, 2, 3, 4]

    def chat(body: Json) -> Json:
        name, data = _request(body)
        if name == "sceneText":
            return _reply(_answer(name, data))
        assert name == stage
        _assert_mask(_fields(body)["ends"], ids, True)
        ends = _mask(ids, [2, 4])
        if fault == "last":
            ends["s4"] = 0
        if fault == "missing":
            del ends["s1"]
        if fault == "bool":
            ends["s2"] = True
        reply = _reply(
            {
                "ends": [2, 4] if fault == "array" else ends,
                **({"join": False} if name == "scenes" else {}),
            }
        )
        if fault == "length":
            reply["choices"][0]["finish_reason"] = "length"
        if fault == "duplicate":
            message = reply["choices"][0]["message"]
            message["content"] = message["content"].replace(
                '"s1": 0', '"s1": 0, "s1": 0'
            )
        return reply

    def run() -> list[int]:
        if stage == "scenes":
            blocks = [
                dict(s, memoryId=VERSION, text="Встреча.", eventIds=[])
                for s in answer["scenes"]
            ]
            scenes = draft_scenes(Mock(chat=chat), Event(), SMALL, blocks, [[]] * 4)
            return [s["throughMs"] // 100 for s in scenes]
        return list(
            draft_structure(
                Mock(chat=chat), Event(), SMALL, answer, [[]] * 4, boundaries=True
            )["ends"]
        )

    if fault == "ok":
        assert run() == [2, 4]
    else:
        with pytest.raises(ServerError):
            run()
