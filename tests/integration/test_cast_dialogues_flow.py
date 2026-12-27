import json
import os
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pytest

from backend.cast import name_model, names, store
from backend.generation import voice_map
from backend.ipc import cast_commands
from backend.project import Draft, ProjectFile, create_project
from tests.integration.test_cast_auto_flow import NAMES, SPEECH, TARGET, _catalog
from tests.integration.test_cast_store_flow import _faces, _save

PAIR = {"id": "P001", "targetId": "P002"}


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
