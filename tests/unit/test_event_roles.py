from threading import Event
from unittest.mock import Mock

import pytest

from backend.cast.store import StorySpeech
from backend.contracts.generation import Dialogue, Segment, SpeechSource, StoryEvent
from backend.generation import characters, event_roles, visual_story
from backend.generation.dialogue import _Budget
from backend.generation.story_frames import StoryBatch
from backend.inference.local_api import Target
from backend.inference.server import ContextOverflow, ServerError
from tests.integration.test_dialogue_flow import answer
from tests.unit.test_character_story import _frame

FACES: characters.Annotations = {
    5: [
        {"id": "P001", "name": "Ира", "box": [0, 0, 0.2, 0.3]},
        {"id": "P002", "name": "Лев", "box": [0.6, 0, 0.2, 0.3]},
    ],
    9: [{"id": "P003", "name": "Олег", "box": [0, 0, 0.2, 0.3]}],
    12: [{"id": "P004", "name": "Яна", "box": [0, 0, 0.2, 0.3]}],
}
FIRST = Segment(segmentId="s17", startMs=180, endMs=220, text="Ира, Олег уехал.")
SECOND = Segment(segmentId="s18", startMs=320, endMs=400, text="Лев, он вернётся.")
BATCH = StoryBatch((_frame(5), _frame(9)), (FIRST, SECOND), 160, 420)
LIMITS = _Budget(
    Target(
        baseUrl="http://localhost:9000/v1", model="test", context=32768, reasoning="low"
    )
)


def hint(role: str, source: str, value: str) -> dict[str, str]:
    return {"role": role, "source": source, "value": value}


# @verifies REQ-CAST-012
def test_distinct_roles_survive_merge_without_borrowing_a_speaker() -> None:
    voices = StorySpeech(
        "tracks",
        {
            "s17": SpeechSource(
                **FIRST,
                basis="direct",
                faceId="P004",
                name="Яна",
                reason="Речь",
                frameIds=["f12"],
            ),
            "s18": SpeechSource(
                **SECOND,
                basis="profile",
                faceId="P001",
                name="Ира",
                reason="Профиль",
                frameIds=[],
            ),
        },
    )
    server = Mock()
    server.chat.return_value = answer(
        events=[
            {
                "text": "Обсудили поездку.",
                "sourceIds": ["F1", "S1"],
                "roles": [
                    hint("addressee", "S1", "Ира"),
                    hint("subject", "S1", "Олег"),
                    hint("actor", "F1", "P002"),
                ],
            },
            {
                "text": "Обсудили поездку.",
                "sourceIds": ["F1", "S2"],
                "roles": [
                    hint("addressee", "S2", "Лев"),
                    hint("subject", "S2", "он"),
                    hint("actor", "F1", "P002"),
                ],
            },
        ]
    )
    events: list[StoryEvent] = []
    visual_story._analyse(
        server, Event(), BATCH, events, FACES, voices=voices, limits=LIMITS
    )
    server.chat.assert_called_once()
    system = server.chat.call_args.args[0]["messages"][0]["content"]
    assert "только в roles[].value для actor по кадру F" in system
    assert "Не пиши ID рамок в тексте или sourceIds" in system
    assert "В sourceIds не используй диапазоны, время и ID персонажей" in system
    assert "Не выводи ID персонажей" not in system
    (event,) = events
    roles = event["roles"]
    assert [p["id"] for p in event["characters"]] == ["P001", "P002"]
    assert [
        (p["sourceId"], p["faceId"], p["basis"], p["confirmed"])
        for p in roles["speaker"]
    ] == [("s17", "P004", "direct", True), ("s18", "P001", "profile", False)]
    assert [(p["sourceId"], p["name"]) for p in roles["addressee"]] == [
        ("s17", "Ира"),
        ("s18", "Лев"),
    ]
    assert [(p["quote"], p["faceId"]) for p in roles["subject"]] == [
        ("Олег", "P003"),
        ("он", ""),
    ]
    assert roles["actor"] == [
        {
            "sourceId": "f5",
            "basis": "frame",
            "faceId": "P002",
            "name": "Лев",
            "quote": "",
            "confirmed": False,
        }
    ]
    assert not any(p["confirmed"] for p in roles["subject"] + roles["addressee"])
    story = Dialogue(
        dialogueId="d", transcriptId="t", mode="characters", events=events, lines=[]
    )
    segments = {s["segmentId"]: s for s in BATCH.segments}
    assert event_roles.valid(story, segments, FACES, voices)
    roles["subject"][0]["sourceId"] = "s18"
    assert not event_roles.valid(story, segments, FACES, voices)


# @verifies REQ-CAST-012
def test_reported_actor_does_not_confirm_a_narrator_or_put_anyone_on_screen() -> None:
    voices = StorySpeech(
        "tracks",
        {
            "s17": SpeechSource(
                **FIRST,
                basis="narrator",
                faceId="",
                name="",
                reason="За кадром",
                frameIds=[],
            ),
        },
    )
    server = Mock()
    server.chat.return_value = answer(
        events=[
            {
                "text": "Сообщили об отъезде.",
                "sourceIds": ["S1"],
                "roles": [hint("actor", "S1", "Олег")],
            }
        ]
    )
    events: list[StoryEvent] = []
    visual_story._analyse(
        server,
        Event(),
        StoryBatch((_frame(5),), (FIRST,), 160, 240),
        events,
        FACES,
        voices=voices,
    )
    roles = events[0]["roles"]
    assert not events[0]["characters"] and not events[0]["frames"]
    assert (
        roles["speaker"][0]["basis"] == "narrator"
        and not roles["speaker"][0]["confirmed"]
    )
    assert roles["actor"][0]["faceId"] == "P003" and not roles["actor"][0]["confirmed"]


# @verifies REQ-CAST-012
def test_same_phrase_cannot_confirm_its_own_addressee_as_speaker() -> None:
    event = StoryEvent(
        eventId="e",
        text="Разговор.",
        segmentIds=["s17"],
        speakers=[
            SpeechSource(
                **FIRST,
                basis="direct",
                faceId="P001",
                name="Ира",
                reason="Речь",
                frameIds=["f5"],
            )
        ],
    )
    with pytest.raises(event_roles.InvalidRole):
        event_roles.resolve(
            event,
            [event_roles.Hint("addressee", "s17", "Ира")],
            {"s17": FIRST},
            FACES,
            event_roles.names(FACES),
        )
    event["speakers"][0]["frameIds"] = []
    with pytest.raises(event_roles.InvalidRole):
        event_roles.speech_roles(event)


# @verifies REQ-CAST-012
@pytest.mark.parametrize(
    "bad",
    [
        hint("speaker", "S1", "Ира"),
        hint("subject", "S1", "Оле"),
        hint("actor", "F1", "P003"),
        hint("actor", "F1", "P999"),
        hint("subject", "F1", "P001"),
        hint("subject", "S1", "Ира"),
        hint("subject", "S1", "Лев"),
        hint("subject", "S2", "он"),
        hint("actor", "S1", "P001"),
        hint("subject", "S1", "SPEAKER_02"),
        {"role": "actor", "source": "F1"},
    ],
)
def test_false_evidence_does_not_become_valid_after_merge(bad: dict[str, str]) -> None:
    server = Mock()
    batch = StoryBatch(
        BATCH.frames,
        (Segment(**{**FIRST, "text": "Ира, Олег увидел P001 и SPEAKER_02."}), SECOND),
        160,
        420,
    )
    server.chat.side_effect = [
        answer(
            events=[
                {"text": "Разговор.", "sourceIds": ["F1", "S1"], "roles": [bad]},
                {"text": "Разговор.", "sourceIds": ["F1", "F2", "S2"], "roles": []},
            ]
        ),
        answer(events=[{"text": "Разговор.", "sourceIds": ["S1"], "roles": []}]),
    ]
    events: list[StoryEvent] = []
    visual_story._analyse(server, Event(), batch, events, FACES)
    assert server.chat.call_count == 2
    assert events[0]["roles"]["speaker"][0]["basis"] == "unknown"
    assert events[0]["roles"]["actor"] == []


# @verifies REQ-CAST-012
def test_rebind_local_ids_after_split_and_keep_ambiguous_names_unresolved() -> None:
    server = Mock()
    server.chat.side_effect = [
        ContextOverflow("лимит"),
        *(
            answer(
                events=[
                    {
                        "text": "Разговор.",
                        "sourceIds": ["F1", "S1"],
                        "roles": [
                            hint("actor", "F1", gid),
                            hint("addressee", "S1", quote),
                        ],
                    }
                ]
            )
            for gid, quote in [("P002", "Ира"), ("P003", "Лев")]
        ),
    ]
    events: list[StoryEvent] = []
    faces = {**FACES, 13: [{"id": "P005", "name": "Ира", "box": []}]}
    visual_story._analyse(server, Event(), BATCH, events, faces)
    assert [e["roles"]["actor"][0]["sourceId"] for e in events] == ["f5", "f9"]
    assert [
        (e["roles"]["addressee"][0]["sourceId"], e["roles"]["addressee"][0]["faceId"])
        for e in events
    ] == [("s17", ""), ("s18", "P002")]


# @verifies REQ-CAST-012
def test_neutral_retry_cannot_introduce_a_role() -> None:
    server = Mock()
    batch = StoryBatch((_frame(5),), (), 160, 220)
    server.chat.side_effect = [
        answer(
            events=[
                {
                    "text": "Шаг.",
                    "sourceIds": ["F1"],
                    "roles": [hint("actor", "F1", gid)],
                }
            ]
        )
        for gid in ("P999", "P999", "P001")
    ]
    with pytest.raises(ServerError, match="роль участника"):
        visual_story._analyse(server, Event(), batch, [], FACES, limits=LIMITS)
    neutral = server.chat.call_args.args[0]["messages"][0]["content"]
    assert "roles: []" in neutral and event_roles.GUIDE not in neutral
    assert characters.SPEAKER_GUIDE not in neutral


# @verifies REQ-CAST-012
def test_missing_roles_in_one_event_requires_retry() -> None:
    server = Mock()
    first = {"sourceIds": ["F1"], "text": "Шаг.", "roles": []}
    second = {"sourceIds": ["S1"], "text": "Обсудили отъезд."}
    server.chat.side_effect = [
        answer(events=[first, second]),
        answer(events=[first, {**second, "roles": []}]),
    ]
    events: list[StoryEvent] = []
    visual_story._analyse(server, Event(), BATCH, events, FACES)
    assert server.chat.call_count == 2 and len(events) == 2
    assert (
        "обязательны roles" in server.chat.call_args.args[0]["messages"][0]["content"]
    )
    speech, silent = events
    assert not any(silent["roles"].values())
    assert speech["roles"]["speaker"][0]["basis"] == "unknown"


# @verifies REQ-CAST-012
@pytest.mark.parametrize(
    ("full", "part"),
    [
        ("Анна-Мария", "Анна"),
        ("Анна-Мария", "Мария"),
        ("Анна‑Мария", "Анна"),
        ("Анна Петровна", "Анна"),
        ("Анна Петровна", "Петровна"),
    ],
)
def test_partial_name_rejected_in_reply_and_saved_roles(full: str, part: str) -> None:
    faces: characters.Annotations = {
        9: [{"id": "P001", "name": part, "box": []}],
        12: [{"id": "P002", "name": full, "box": []}],
    }
    phrase = Segment(segmentId="s17", startMs=180, endMs=220, text=f"{full} уехала.")
    batch = StoryBatch((_frame(5),), (phrase,), 160, 240)
    server = Mock()
    server.chat.side_effect = [
        answer(
            events=[
                {
                    "text": "Сообщили об отъезде.",
                    "sourceIds": ["S1"],
                    "roles": [hint("subject", "S1", value)],
                }
            ]
        )
        for value in (part, full)
    ]
    events: list[StoryEvent] = []
    visual_story._analyse(server, Event(), batch, events, faces)
    assert server.chat.call_count == 2
    person = events[0]["roles"]["subject"][0]
    assert person["faceId"] == "P002" and person["quote"] == full
    story = Dialogue(
        dialogueId="d", transcriptId="t", mode="characters", events=events, lines=[]
    )
    assert event_roles.valid(story, {"s17": phrase}, faces, None)
    person.update({"faceId": "P001", "name": part, "quote": part})
    assert not event_roles.valid(story, {"s17": phrase}, faces, None)
