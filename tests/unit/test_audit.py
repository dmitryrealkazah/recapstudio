from copy import deepcopy

import pytest

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.audit import Finding, apply, gaps, validate
from backend.generation.event_roles import speech_roles


# @verifies REQ-AUDIT-005
# @verifies REQ-CAST-012
def test_silent_replacement_rebuilds_only_its_own_frames_and_roles() -> None:
    speech = deepcopy(SPEECH)
    speech["segments"] = []
    story = deepcopy(STORY)
    story["events"] = story["events"][2:]
    event = story["events"][0]
    event["roles"] = speech_roles(event)
    event["roles"]["actor"].append(
        {
            "sourceId": "f2",
            "basis": "frame",
            "faceId": "p2",
            "name": "Лев",
            "quote": "",
            "confirmed": False,
        }
    )
    row = Finding(
        segmentIds=[],
        eventIds=["e3"],
        checkedIds=["e3"],
        fact="Машина тронулась.",
        reason="Колёса вращаются",
        status="conflict",
        text="Машина тронулась.",
        cutsBefore=[],
        frames=[{"frameId": "f1", "timeMs": 450}, {"frameId": "f2", "timeMs": 490}],
    )
    decisions = [{"index": 0, "action": "accept"}]
    copy = apply(
        story,
        speech,
        [row],
        decisions,
        "copy",
        contradictions=True,
        annotations={
            2: [{"id": "p2", "name": "Лев"}],
            3: [{"id": "p3", "name": "Анна"}],
        },
    )
    edited = copy["events"][0]
    assert edited["characters"] == [{"id": "p2", "name": "Лев"}]
    assert edited["roles"]["actor"] == [] and event["roles"]["actor"]
    assert edited["segmentIds"] == [] and edited["frames"] == row["frames"]
    row["cutsBefore"] = ["f2"]
    with pytest.raises(ValueError, match="оснований"):
        validate([row], story, speech, contradictions=True)
    row["cutsBefore"] = []
    row["frames"][1]["frameId"] = "f3"
    with pytest.raises(ValueError, match="оснований"):
        validate([row], story, speech, contradictions=True)


SPEECH = Transcript(
    bundleId="test",
    revision="1",
    transcriptId="t",
    title="Серия",
    streamIndex=0,
    segments=[
        Segment(segmentId=f"s{i}", startMs=i * 100, endMs=i * 100 + 50, text=str(i))
        for i in range(1, 6)
    ],
)
STORY = Dialogue(
    dialogueId="original",
    transcriptId="t",
    mode="characters",
    castId="cast",
    events=[
        {"eventId": "e1", "segmentIds": ["s2"], "text": "Звонок."},
        {
            "eventId": "e2",
            "segmentIds": ["s2", "s4"],
            "frames": [{"frameId": "f1", "timeMs": 450}],
            "characters": [{"id": "p1", "name": "Анна"}],
            "text": "Анна уехала.",
        },
        {
            "eventId": "e3",
            "segmentIds": [],
            "frames": [{"frameId": "f2", "timeMs": 490}],
            "text": "Машина остановилась.",
        },
    ],
    lines=[{"eventIds": ["e2"], "text": "Черновик."}],
)
ROWS = [
    Finding(
        segmentIds=["s1", "s2"],
        status="covered",
        fact="Звонок",
        eventIds=["e1"],
        text="",
    ),
    Finding(
        segmentIds=["s3"],
        status="missing",
        fact="Просьба",
        eventIds=[],
        text="Её попросили остаться.",
    ),
    Finding(
        segmentIds=["s3"], status="uncertain", fact="Кто просил?", eventIds=[], text=""
    ),
    Finding(
        segmentIds=["s4"],
        status="conflict",
        fact="Отказ",
        eventIds=["e2"],
        text="Анна отказалась ехать.",
    ),
    Finding(
        segmentIds=["s5"],
        status="missing",
        fact="Конец",
        eventIds=[],
        text="Связь оборвалась.",
    ),
]


# @verifies REQ-AUDIT-001
def test_gaps_count_shared_links_once_and_include_edges() -> None:
    assert gaps(STORY, SPEECH) == [["s1"], ["s3"], ["s5"]]
    story = deepcopy(STORY)
    story["events"] = []
    assert gaps(story, SPEECH) == [["s1", "s2", "s3", "s4", "s5"]]
    story["events"] = [
        {"eventId": "e", "segmentIds": gaps(story, SPEECH)[0], "text": "Всё"}
    ]
    assert gaps(story, SPEECH) == []


# @verifies REQ-AUDIT-002
def test_full_report_with_several_facts_and_frame_only_reference() -> None:
    rows = ROWS + [
        Finding(
            segmentIds=["s5"],
            status="merged",
            fact="Остановка",
            eventIds=["e2", "e3"],
            text="",
        ),
        Finding(
            segmentIds=["s5"], status="repeat", fact="Повтор", eventIds=["e3"], text=""
        ),
        Finding(
            segmentIds=["s5"], status="minor", fact="Приветствие", eventIds=[], text=""
        ),
    ]
    assert validate(rows, STORY, SPEECH) == rows


# @verifies REQ-AUDIT-002
@pytest.mark.parametrize(
    "rows",
    [
        None,
        [],
        [None],
        ROWS[1:],
        ROWS[:-1],
        ROWS[::-1],
        ROWS[:3] + ROWS[1:],
        ROWS + ROWS[1:2],
    ],
)
def test_invalid_coverage(rows: object) -> None:
    with pytest.raises(ValueError):
        validate(rows, STORY, SPEECH)


# @verifies REQ-AUDIT-002
@pytest.mark.parametrize("change_status", [False, True])
def test_same_fact_with_different_proposal_is_invalid(change_status: bool) -> None:
    duplicate = deepcopy(ROWS[-1])
    duplicate["fact"] = f"  {duplicate['fact']} \t"
    duplicate["text"] = "Разговор прервался."
    if change_status:
        duplicate["status"] = "conflict"
        duplicate["eventIds"] = ["e3"]
    with pytest.raises(ValueError, match="Повтор факта"):
        validate([*ROWS, duplicate], STORY, SPEECH)


# @verifies REQ-AUDIT-002
@pytest.mark.parametrize("field", list(ROWS[0]))
def test_required_fields(field: str) -> None:
    row: dict[str, object] = dict(ROWS[0])
    del row[field]
    with pytest.raises(ValueError):
        validate([row, *ROWS[1:]], STORY, SPEECH)


def test_apply_rechecks_report_before_using_decisions() -> None:
    story = deepcopy(STORY)
    story["transcriptId"] = "other"
    with pytest.raises(ValueError):
        apply(story, SPEECH, ROWS, [], "bad")
    rows = deepcopy(ROWS)
    rows[1]["text"] = ""
    with pytest.raises(ValueError):
        apply(STORY, SPEECH, rows, [{"index": 1, "action": "accept"}], "bad")


def test_only_accepted_replacement_changes_text() -> None:
    assert apply(STORY, SPEECH, ROWS, [], "new")["events"] == STORY["events"]
    decisions = [{"index": 3, "action": "accept"}]
    changed = apply(STORY, SPEECH, ROWS, decisions, "new")
    assert changed["events"][1] == {**STORY["events"][1], "text": ROWS[3]["text"]}


# @verifies REQ-AUDIT-003
def test_correction_links_narration_without_moving_frame_only_epilogue() -> None:
    rows = deepcopy(ROWS)
    rows[0]["status"] = "conflict"
    rows[0]["eventIds"] = ["e3"]
    rows[0]["text"] = "В эпилоге машина уехала."
    changed = apply(STORY, SPEECH, rows, [{"index": 0, "action": "accept"}], "new")
    assert changed["events"][-1] == {
        **STORY["events"][-1],
        "segmentIds": ["s1", "s2"],
        "text": rows[0]["text"],
    }
    assert STORY["events"][-1]["segmentIds"] == []


# @verifies REQ-AUDIT-003
def test_speech_correction_merges_sources_and_moves_to_first_phrase() -> None:
    story = deepcopy(STORY)
    story["events"].insert(
        0,
        {
            "eventId": "before",
            "segmentIds": [],
            "frames": [{"frameId": "f0", "timeMs": 150}],
            "text": "Рассвет.",
        },
    )
    story["events"][1]["segmentIds"] = ["s2", "s4"]
    rows = deepcopy(ROWS)
    rows[0]["status"] = "conflict"
    rows[0]["text"] = "Раздался звонок."
    changed = apply(story, SPEECH, rows, [{"index": 0, "action": "accept"}], "new")
    assert changed["events"][0]["eventId"] == "e1"
    assert changed["events"][0]["segmentIds"] == ["s1", "s2", "s4"]
    assert story["events"][1]["segmentIds"] == ["s2", "s4"]


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"status": []},
        {"status": "other"},
        {"fact": 1},
        {"fact": " "},
        {"segmentIds": []},
        {"segmentIds": ["s1", "s1"]},
        {"segmentIds": ["s2", "s1"]},
        {"segmentIds": ["s1", "s2", "s3"]},
        {"segmentIds": ["s1", "unknown"]},
        {"segmentIds": "s1"},
        {"segmentIds": [{}]},
        {"eventIds": []},
        {"eventIds": ["e4"]},
        {"eventIds": ["e1", "e1"]},
        {"eventIds": ["e2", "e1"]},
        {"eventIds": [1]},
        {"eventIds": None},
        {"text": None},
        {"text": "Правка"},
        {"status": "merged", "eventIds": []},
        {"status": "missing", "text": "Правка"},
        {"status": "conflict", "text": " "},
        {"status": "conflict", "text": "Правка", "eventIds": []},
        {"status": "conflict", "text": "Правка", "eventIds": ["e1", "e2"]},
    ],
)
def test_invalid_finding(change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        validate([{**ROWS[0], **change}, *ROWS[1:]], STORY, SPEECH)


# @verifies REQ-CAST-012
# @verifies REQ-AUDIT-003
def test_accepted_changes_reset_only_edited_roles() -> None:
    story = deepcopy(STORY)
    speech = deepcopy(SPEECH)
    speech["segments"][1]["text"] = "Звонил друг."
    for event in story["events"]:
        event["roles"] = speech_roles(event)
    story["events"][1]["roles"]["actor"].append(
        {
            "basis": "frame",
            "faceId": "p1",
            "name": "Анна",
            "quote": "",
            "sourceId": "f1",
            "confirmed": False,
        }
    )
    story["events"][0]["roles"]["subject"].append(
        {
            "basis": "phrase",
            "faceId": "",
            "name": "",
            "quote": "друг",
            "sourceId": "s2",
            "confirmed": False,
        }
    )
    result = apply(
        story,
        speech,
        ROWS,
        [{"index": 1, "action": "accept"}, {"index": 3, "action": "accept"}],
        "new",
    )
    first, added, edited, last = result["events"]
    assert first["roles"]["subject"][0]["quote"] == "друг"
    assert added["roles"]["speaker"][0]["sourceId"] == "s3"
    assert not edited["roles"]["actor"] and story["events"][1]["roles"]["actor"]
    assert last == story["events"][2]


# @verifies REQ-AUDIT-003
def test_apply_preserves_sources_and_sorts_by_first_frame() -> None:
    original = deepcopy(STORY)
    decisions = [
        {"index": 4, "action": "accept"},
        {"index": 3, "action": "accept", "text": "Анна осталась."},
        {"index": 1, "action": "accept"},
    ]
    result = apply(STORY, SPEECH, ROWS, decisions, "new")
    first, added, edited, last, ending = result["events"]
    assert first == original["events"][0]
    assert added == {
        "eventId": added["eventId"],
        "segmentIds": ["s3"],
        "text": ROWS[1]["text"],
    }
    assert edited == {**original["events"][1], "text": "Анна осталась."}
    assert last == original["events"][2]
    assert ending["segmentIds"] == ["s5"]
    assert len({e["eventId"] for e in result["events"]}) == 5
    assert result["lines"] == [] and result["dialogueId"] == "new"
    assert result["castId"] == "cast"
    edited["frames"].clear()
    assert STORY == original


# @verifies REQ-AUDIT-003
def test_independent_decisions_on_same_group_and_stable_ids() -> None:
    rows = ROWS + [
        Finding(
            segmentIds=["s5"],
            status="missing",
            fact="Итог",
            eventIds=[],
            text="Она вернулась.",
        ),
        Finding(
            segmentIds=["s5"],
            status="conflict",
            fact="Планы",
            eventIds=["e2"],
            text="Она передумала.",
        ),
    ]
    decisions = [{"index": 5, "action": "accept"}, {"index": 4, "action": "reject"}]
    result = apply(STORY, SPEECH, rows, decisions, "new")
    assert result["events"][:-1] == STORY["events"]
    added = result["events"][-1]
    assert added["text"] == rows[5]["text"]
    both = apply(
        STORY, SPEECH, rows, [decisions[0], {"index": 4, "action": "accept"}], "next"
    )
    assert both["events"][-1] == added
    assert both["events"][-2]["text"] == rows[4]["text"]
    with pytest.raises(ValueError):
        apply(
            STORY,
            SPEECH,
            rows,
            [{"index": i, "action": "accept"} for i in (3, 6)],
            "bad",
        )


# @verifies REQ-AUDIT-003
@pytest.mark.parametrize(
    "decisions",
    [
        {},
        [None],
        [{}],
        [{"index": 1}],
        [{"action": "accept"}],
        [{"index": i, "action": "reject"} for i in (1, 1)],
        [{"index": 1, "action": "accept"}, {"index": 1, "action": "reject"}],
        [{"index": 1, "action": "reject", "text": "Нет"}],
        [{"index": 1, "action": "other"}],
        [{"index": 1, "action": "accept", "extra": 0}],
        *[[{"index": i, "action": "accept"}] for i in (True, 1.0, -1, 5, 0, 2)],
        *[[{"index": 1, "action": "accept", "text": text}] for text in (" ", None, 1)],
        [{"index": 0, "action": "reject"}],
    ],
)
def test_invalid_decisions(decisions: object) -> None:
    with pytest.raises(ValueError):
        apply(STORY, SPEECH, ROWS, decisions, "bad")
