import json
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pytest

from backend.cast import name_model, names, store
from backend.contracts.generation import Segment, Transcript
from backend.generation import voice_map
from backend.ipc import cast_commands
from backend.project import Draft, ProjectFile, create_project
from tests.integration.test_cast_auto_flow import NAMES, SPEECH, TARGET, _catalog
from tests.integration.test_cast_store_flow import _faces, _save

PAIR = {"id": "P001", "targetId": "P002"}


# @verifies REQ-CAST-007
# @verifies REQ-CAST-009
def test_disputed_introduction_blocks_observed_speaker(project: ProjectFile) -> None:
    segments = [
        Segment(segmentId=f"s{i}", startMs=t, endMs=t + 800, text=text)
        for i, (t, text) in enumerate(
            [
                (4900, "Я Вера."),
                (11900, "Вера, ты здесь?"),
                (12900, "Да."),
                (15900, "Я Нина."),
            ]
        )
    ]
    frames = {
        "f123": (0, {"P002": "YWJj"}),
        "f300": (1, {"P001": "YWJj"}),
        "f325": (2, {"P002": "YWJj"}),
        "f400": (3, {"P001": "YWJj", "P002": "YWJj"}),
    }
    faces = [
        dict(
            _faces()[0],
            faceId=f"{frame}:{j}",
            frame=int(frame[1:]),
            timeMs=int(frame[1:]) * 40,
            groupId=gid,
        )
        for frame, (_, people) in frames.items()
        for j, gid in enumerate(people)
    ]
    _save(project, faces)
    speaking = {0: "P002", 1: "P001", 2: "P002", 3: "P002"}
    claims = []
    for i, name, frame, speaker in [
        (0, "Вера", "f123", "P002"),
        (1, "Вера", "f325", "P001"),
        (3, "Нина", "f400", "P001"),
    ]:
        row = {
            "kind": "address" if i == 1 else "self",
            "name": name,
            "frameId": frame,
            "speaker": speaker,
            "addressee": "P002" if i == 1 else "",
        }
        claim = names._evidence(row, segments, i, frames, speaking)
        assert claim and claim[1] == (i != 3)
        claims.append(claim)
    verdict = Mock(return_value=True)
    result = names._resolve({"P001", "P002"}, claims, segments, verdict)
    verdict.assert_not_called()
    store.automate(project, _catalog(project)["castId"], os.replace, names=result)
    groups = {g["id"]: g for g in _catalog(project)["groups"]}
    for gid, rival in (("P001", "P002"), ("P002", "P001")):
        assert not groups[gid]["name"]
        for item in groups[gid]["evidence"]:
            assert item["conflict"] and item["conflictSegmentIds"] == ["s3"]
            assert item["conflictingIds"] == [rival]
    (disputed,) = groups["P001"]["evidence"]
    assert disputed["subject"] == "P001" and disputed["speaker"] == "P002"
    assert [r["segmentId"] for r in groups["P002"]["evidence"]] == ["s0", "s1"]


# @verifies REQ-CAST-007
# @verifies REQ-CAST-010
@pytest.mark.parametrize(
    "alias,reply",
    [
        ("Лера", "Да, я здесь."),
        ("Валерия", "Да, я здесь."),
        ("Лерочка", "Да, я здесь."),
        ("Лера", "Меня не зовут Лера."),
    ],
)
def test_series_name_to_story(project: ProjectFile, alias: str, reply: str) -> None:
    faces = _faces()
    faces[-1].update(frame=325, faceId="f325:1", timeMs=13000)
    _save(project, faces)
    segments = [
        Segment(segmentId=f"s{i}", startMs=t, endMs=t + 800, text=text)
        for i, (t, text) in enumerate(
            [
                (4900, "Меня зовут Валерия, зовите меня Лера."),
                (11900, f"{alias}, ты здесь?"),
                (12900, reply),
            ]
        )
    ]
    speech = Transcript(
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=1,
        transcriptId=SPEECH["transcriptId"],
        segments=segments,
    )
    rows = [
        dict(_rows("direct")[0], **s, faceId=p, voice=p, frameIds=[f])
        for s, p, f in zip(
            segments, ("P001", "P002", "P001"), ("f123", "f300", "f325"), strict=True
        )
    ]
    intro = {"segmentId": "s0", "kind": "self", "name": "Валерия"}
    address = {"segmentId": "s1", "kind": "address", "name": alias}
    claims = [
        dict(intro, speaker="P001", addressee="", frameId="f123"),
        dict(address, speaker="P002", addressee="P001", frameId="f325"),
    ]
    video = Mock(pts=list(range(500)))
    video.film.source.fps = 25
    video.film.source.time_base = Fraction(1, 25)
    with (
        patch.object(cast_commands, "read_transcript_by_id", return_value=speech),
        patch.object(voice_map, "analyze", return_value=rows) as analyze,
        patch.object(voice_map, "support", return_value=[]),
        patch.object(names, "connect"),
        patch.object(names, "admit", return_value=video),
        patch.object(names, "_check_film"),
        patch.object(names, "_images", return_value=([], {"f123": {}, "f325": {}})),
        patch.object(name_model, "select", return_value=[intro, address]),
        patch.object(
            name_model,
            "verify",
            side_effect=[[claims[0]] * 2, [claims[1]] * 2, [claims[0]], [claims[1]]],
        ),
        patch.object(name_model, "independent", return_value=True) as independent,
    ):
        assert _run(project, "tracks", Event(), Mock()) == "castReady"
        group = _catalog(project)["groups"][0]
        first, second = group["evidence"]
        assert first["variant"] == "Лера" and first["segmentId"] == "s0"
        assert second["replySegmentId"] == "s2" and second["segmentId"] == "s1"
        if reply == "Меня не зовут Лера.":
            assert second["denialSegmentId"] == "s2" and second["denialText"] == reply
            assert first["conflictSegmentIds"] == ["s2"]
            (_, frames), story = store.story_sources(project, speech)
            assert not frames[123][0]["name"]
            assert story and not story.sources["s2"]["name"]
        if alias == "Лерочка" or reply == "Меня не зовут Лера.":
            assert first["conflict"] and second["conflict"] and not group["name"]
            independent.assert_not_called()
            return
        assert group["autoName"] and group["name"] == "Валерия"
        assert first["addressSegmentId"] == "s1" and second["introSegmentId"] == "s0"
        (_, frames), story = store.story_sources(project, speech)
        assert frames[123][0]["name"] == "Валерия"
        assert story and story.sources["s2"]["name"] == "Валерия"
        assert story.sources["s2"]["faceId"] == "P001"
        film = project.path.with_name("second.mkv")
        film.write_bytes(b"second")
        other = replace(project, draft=replace(project.draft, film=film))
        _save(other, faces)
        (_, other_frames), other_story = store.story_sources(other, speech)
        assert other_frames[123][0]["id"] == "P001"
        assert not other_frames[123][0]["name"] and other_story is None
        # Повторный запуск: прежнее назначение не заменяет прямую опору.
        rows[0]["basis"] = "profile"
        assert _run(project, "tracks", Event(), Mock()) == "castReady"
        assert not analyze.call_args.args[2][123][0]["name"]
        assert not _catalog(project)["groups"][0]["name"]
        independent.assert_called_once()


# @verifies REQ-FACT-013
# @verifies REQ-CAST-009
@pytest.mark.parametrize(
    "text,kind,relations",
    [
        ("Его сестра Вера тогда жила далеко.", "mention", ["сестра"]),
        ("Я Вера.", "self", []),
        ("Вера, ты дома?", "address", []),
    ],
)
def test_narrator_and_family_context(
    project: ProjectFile, text: str, kind: str, relations: list[str]
) -> None:
    segment = Segment(
        segmentId="s1",
        text=text,
        startMs=4900,
        endMs=5500,
    )
    line = dict(
        _rows("direct")[0], **segment, status="narrator", basis="narrator", faceId=""
    )
    with (
        patch.object(
            cast_commands,
            "read_transcript_by_id",
            return_value=dict(SPEECH, segments=[segment]),
        ),
        patch.object(voice_map, "analyze", return_value=[line]),
        patch.object(voice_map, "support", return_value=[]),
        patch.object(names, "connect") as connect,
        patch.object(names, "admit") as admit,
    ):
        result = {
            "rows": [
                {"segmentId": "s1", "name": n, "kind": kind} for n in ("Вера", "Венера")
            ]
        }
        connect.return_value.__enter__.return_value.chat.return_value = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
            ]
        }
        assert _run(project, "tracks", Event(), Mock()) == "castReady"
    admit.assert_not_called()
    cast = _catalog(project)
    (saved,) = cast["dialogues"]["speakers"]
    assert saved["segmentId"] == "s1" and saved["mentionedName"] == "Вера"
    assert saved.get("kinship", []) == relations and not saved["faceId"]
    assert all(not g["name"] and not g.get("evidence") for g in cast["groups"])


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProjectFile:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    _save(project, _faces())
    store.automate(
        project, _catalog(project)["castId"], os.replace, merges=[], suggestions=[PAIR]
    )
    speech = dict(
        SPEECH,
        segments=[
            {"segmentId": "s1", "text": "Я Ира.", "startMs": 4900, "endMs": 5500},
        ],
    )
    monkeypatch.setattr(
        cast_commands, "read_transcript_by_id", Mock(return_value=speech)
    )
    return project


def _run(project: ProjectFile, model: str, stop: Event, emit: Mock) -> str:
    choice = cast_commands.selection(
        project,
        {
            "operation": "names",
            "castId": store.cast_id(project),
            "transcriptId": SPEECH["transcriptId"],
            "target": TARGET,
            "voiceModel": model,
        },
    )
    return cast_commands.run(choice, "run", stop, emit, os.replace)["event"]


def _rows(basis: str) -> list[dict[str, Any]]:
    return [
        {
            "segmentId": "s1",
            "text": "Я Ира.",
            "startMs": 4900,
            "endMs": 5500,
            "voice": "a",
            "faceId": "P001",
            "status": "candidate",
            "basis": basis,
            "reason": "Проверка",
            "frameIds": ["f123"],
            "name": "Устаревшее",
        }
    ]


# @verifies REQ-CAST-009
# @verifies REQ-CAST-010
@pytest.mark.parametrize("basis", ["direct", "profile"])
def test_precomputed_bindings(project: ProjectFile, basis: str) -> None:
    video = Mock(pts=list(range(500)))
    video.film.source.fps = 25
    video.film.source.time_base = Fraction(1, 25)
    intro = {"segmentId": "s1", "name": "Ира", "kind": "self"}
    emit = Mock()

    def analyze(*args: Any) -> list[dict[str, Any]]:
        args[-1](1, 2)
        args[-1](2, 2)
        return _rows(basis)

    with (
        patch.object(voice_map, "analyze", analyze),
        patch.object(voice_map, "support", return_value=[PAIR]),
        patch.object(names, "connect"),
        patch.object(names, "admit", return_value=video),
        patch.object(names, "_check_film"),
        patch.object(names, "_images", return_value=([], {"f123": {}})),
        patch.object(names, "voices", side_effect=AssertionError),
        patch.object(name_model, "select", return_value=[intro]),
        patch.object(
            name_model,
            "verify",
            return_value=[dict(intro, frameId="f123", speaker="P001", addressee="")],
        ) as verify,
    ):
        assert _run(project, "tracks", Event(), emit) == "castReady"
    assert verify.call_args.args[-1][0]["basis"] == basis
    times = [c.args[0]["current"] / c.args[0]["total"] for c in emit.call_args_list]
    assert times == sorted(set(times)) and times[:2] == [0.25, 0.5] and times[-1] == 1
    group = _catalog(project)["groups"][0]
    assert not group["name"]
    assert group["evidence"][0]["speaker"] == ("P001" if basis == "direct" else "")


# @verifies REQ-CAST-007
# @verifies REQ-CAST-009
def test_mentioned_person_is_not_the_visible_speaker(project: ProjectFile) -> None:
    segment = {
        "segmentId": "s38",
        "text": "Алла её зовут.",
        "startMs": 4900,
        "endMs": 5500,
    }
    speech = dict(SPEECH, segments=[segment])
    line = {**_rows("direct")[0], **segment}
    false_claim = {"segmentId": "s38", "name": "Алла", "kind": "self"}
    with (
        patch.object(cast_commands, "read_transcript_by_id", return_value=speech),
        patch.object(voice_map, "analyze", return_value=[line]),
        patch.object(voice_map, "support", return_value=[PAIR]),
        patch.object(names, "connect"),
        patch.object(name_model, "select", return_value=[false_claim]),
        patch.object(name_model, "verify") as verify,
    ):
        assert _run(project, "tracks", Event(), Mock()) == "castReady"
    verify.assert_not_called()
    cast = _catalog(project)
    speaker = cast["dialogues"]["speakers"][0]
    assert speaker["mentionedName"] == "Алла"
    assert speaker["faceId"] == "P001" and speaker["name"] == ""
    for group in cast["groups"]:
        assert not group["name"]
        assert all(item["segmentId"] != "s38" for item in group.get("evidence", []))


# @verifies REQ-CAST-008
# @verifies REQ-CAST-011
@pytest.mark.parametrize("before", [True, False])
def test_different_manual_names_veto_voice_only(
    project: ProjectFile, before: bool
) -> None:
    def rename(person: str, name: str) -> None:
        store.edit(
            project,
            {
                "castId": store.cast_id(project),
                "action": "rename",
                "id": person,
                "name": name,
            },
        )

    rename("P001", "Ира")
    if before:
        rename("P002", "Алла")
    with (
        patch.object(voice_map, "analyze", return_value=_rows("direct")),
        patch.object(
            voice_map, "support", return_value=[dict(PAIR, voiceSupport=True)]
        ),
        patch.object(names, "identify", return_value={}),
    ):
        assert _run(project, "tracks", Event(), Mock()) == "castReady"
    if not before:
        assert _catalog(project)["suggestions"][0]["voiceSupport"]
        rename("P002", "Алла")
    cast = _catalog(project)
    assert cast["suggestions"] == [PAIR]
    assert cast["dialogues"]["speakers"][0]["name"] == "Ира"
    assert {g["name"] for g in cast["groups"]} == {"Ира", "Алла"}


# @verifies REQ-CAST-008
# @verifies REQ-CAST-011
@pytest.mark.parametrize("manual", ["Автор", ""])
def test_author_and_current_name(project: ProjectFile, manual: str) -> None:
    def rename(name: str) -> None:
        store.edit(
            project,
            {
                "castId": store.cast_id(project),
                "action": "rename",
                "id": "P001",
                "name": name,
            },
        )

    rename(manual)
    with (
        patch.object(voice_map, "analyze", return_value=_rows("direct")) as analyze,
        patch.object(
            voice_map, "support", return_value=[dict(PAIR, voiceSupport=True)]
        ),
        patch.object(names, "identify", return_value=NAMES),
    ):
        assert _run(project, "community", Event(), Mock()) == "castReady"
    assert analyze.call_args.args[3] == "community"
    assert not analyze.call_args.args[2][123][0]["name"]
    current = store._load(project)
    assert current
    operation = json.loads(current.journal)[-1]
    assert operation["names"] == {}
    assert "name" not in operation["dialogues"]["speakers"][0]
    cast = _catalog(project)
    assert len(cast["groups"]) == 2 and cast["suggestions"][0]["voiceSupport"]
    assert cast["dialogues"]["speakers"][0]["name"] == manual
    rename("Новое")
    assert _catalog(project)["dialogues"]["speakers"][0]["name"] == "Новое"
    store.edit(
        project,
        {
            "castId": store.cast_id(project),
            "action": "exclude",
            "id": "P002",
            "excluded": True,
        },
    )
    assert "dialogues" not in _catalog(project)


# @verifies REQ-CAST-010
# @verifies REQ-CAST-011
@pytest.mark.parametrize(
    "action", ["cancel", "failure", "profiles", "regroup", "tracks"]
)
def test_atomic_replacement(project: ProjectFile, action: str) -> None:
    stop = Event()
    with (
        patch.object(voice_map, "analyze", return_value=_rows("direct")),
        patch.object(
            voice_map, "support", return_value=[dict(PAIR, voiceSupport=True)]
        ) as support,
        patch.object(names, "identify", return_value={}) as identify,
    ):
        assert _run(project, "community", stop, Mock()) == "castReady"
        before = _catalog(project)
        assert before["dialogues"]["voiceModel"] == "community"
        assert before["suggestions"][0]["voiceSupport"]
        support.return_value = [PAIR]
        if action in ("cancel", "failure"):

            def interrupt(*args: object) -> dict[str, Any]:
                if action == "failure":
                    raise ValueError("Сбой модели")
                stop.set()
                return NAMES

            identify.side_effect = interrupt
            assert _run(project, "tracks", stop, Mock()) == (
                "failed" if action == "failure" else "stopped"
            )
            assert _catalog(project) == before
            return
        if action == "regroup":
            store.automate(
                project, before["castId"], os.replace, merges=[], suggestions=[PAIR]
            )
        else:
            assert _run(project, action, stop, Mock()) == "castReady"
    after = _catalog(project)
    assert after["suggestions"] == [PAIR]
    if action == "tracks":
        assert after["dialogues"]["voiceModel"] == action
        assert "voiceSupport" not in support.call_args.args[1][0]
    else:
        assert "dialogues" not in after
