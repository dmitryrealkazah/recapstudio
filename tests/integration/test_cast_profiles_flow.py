import os
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pytest

from backend.cast import name_model, names, store
from backend.contracts.generation import Segment
from backend.generation.speakers import _Evidence
from backend.generation.speakers_audio import Voice
from backend.ipc import cast_commands
from backend.project import Draft, ProjectFile, create_project
from tests.integration.test_cast_auto_flow import TARGET, _catalog
from tests.integration.test_cast_store_flow import _faces, _save


@pytest.fixture
def project(tmp_path: Path) -> ProjectFile:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    p = create_project(tmp_path, Draft("Серия", 5, film))
    faces = _faces()
    faces[1]["groupId"] = "P003"
    _save(p, faces)
    return p


PAIR = {"id": "P002", "targetId": "P001", "score": 0.78, "reason": "Разные ракурсы"}


def _ensemble(
    project: ProjectFile,
    merges: list[tuple[str, str]],
    pairs: list[dict[str, Any]],
    *,
    cancel: bool = False,
) -> str:
    choice = cast_commands.selection(
        project,
        {
            "operation": "regroup",
            "castId": store.cast_id(project),
            "faceModel": "ensemble",
        },
    )
    stop = Event()
    paths = (Path("yunet"), Path("sface"))
    with (
        patch("backend.models.verified_face_paths", return_value=paths),
        patch("backend.models.verified_comparison_path", return_value=Path("mobile")),
        patch("backend.cast.ensemble.compare") as compare,
    ):

        def finish(*args: Any) -> object:
            assert args[1:4] == (paths, Path("mobile"), stop)
            if cancel:
                stop.set()
            return merges, pairs

        compare.side_effect = finish
        result = cast_commands.run(choice, "run", stop, Mock(), os.replace)
        compare.assert_called_once()
        return result["event"]


# @verifies REQ-CAST-002
# @verifies REQ-CAST-005
def test_ensemble_transaction(project: ProjectFile) -> None:
    before = _catalog(project)
    merges = [("P003", "P001")]
    assert _ensemble(project, merges, [PAIR], cancel=True) == "stopped"
    assert _catalog(project) == before
    assert _ensemble(project, merges, [dict(PAIR, id="P003")]) == "failed"
    assert _catalog(project) == before
    assert _ensemble(project, merges, [PAIR]) == "castReady"
    after = _catalog(project)
    assert after["castId"] != before["castId"]
    assert after["suggestions"] == [PAIR]
    assert [(g["id"], g["count"]) for g in after["groups"]] == [
        ("P001", 3),
        ("P002", 1),
    ]
    assert _ensemble(project, [], [PAIR]) == "castReady"
    assert _catalog(project) == after
    assert _ensemble(project, [], []) == "castReady"
    assert "suggestions" not in _catalog(project)
    assert _ensemble(project, [], [PAIR]) == "castReady"
    assert _catalog(project)["suggestions"] == [PAIR]
    assert project.draft.film
    project.draft.film.write_bytes(b"other film")
    _save(project, _faces())
    assert "suggestions" not in _catalog(project)


# @verifies REQ-CAST-008
def test_manual_split_retires_pairs(project: ProjectFile) -> None:
    assert _ensemble(project, [], [PAIR]) == "castReady"
    old = store.cast_id(project)
    store.edit(
        project, {"castId": old, "action": "split", "id": "P001", "faceIds": ["f123:1"]}
    )
    restored = _catalog(project)
    assert "suggestions" not in restored and not restored["canRegroup"]
    assert old
    with pytest.raises(ValueError, match="устарел"):
        store.automate(project, old, os.replace, merges=[], suggestions=[PAIR])


# @verifies REQ-CAST-005
# @verifies REQ-CAST-008
def test_independent_pairs_survive_manual_review(project: ProjectFile) -> None:
    faces = _faces()
    faces[1]["groupId"] = "P003"
    faces[3]["groupId"] = "P004"
    _save(project, faces)
    other = dict(PAIR, id="P004", targetId="P003")
    assert _ensemble(project, [], [PAIR, other]) == "castReady"
    before = _catalog(project)
    renamed = store.edit(
        project,
        {"castId": before["castId"], "action": "rename", "id": "P001", "name": "Ира"},
    )
    assert _catalog(project) == renamed
    assert renamed["suggestions"] == [PAIR, other] and not renamed["canRegroup"]
    merged = store.edit(
        project,
        {
            "castId": renamed["castId"],
            "action": "merge",
            "id": "P002",
            "targetId": "P001",
        },
    )
    assert _catalog(project) == merged
    assert merged["suggestions"] == [other]
    assert merged["groups"][0]["name"] == "Ира"
    store.edit(
        project,
        {
            "castId": merged["castId"],
            "action": "exclude",
            "id": "P003",
            "excluded": True,
        },
    )
    assert "suggestions" not in _catalog(project)


# @verifies REQ-CAST-006
# @verifies REQ-FACT-010
@pytest.mark.parametrize("direct", [True, False])
def test_profiles_and_missed_address(project: ProjectFile, direct: bool) -> None:
    lines = ["Я Вера.", "Да.", "Вера, ты здесь?", "Здесь.", "Хорошо."]
    segments = [
        Segment(segmentId=str(i), text=text, startMs=t, endMs=t + 1000)
        for i, (text, t) in enumerate(
            zip(lines, [0, 4000, 12000, 13000, 18000], strict=True)
        )
    ]
    frames = [10, 110, 310, 335, 460]
    people = ["P001", "P002", "P002", "P001", "P002"]
    faces = [
        dict(_faces()[0], faceId=f"f{f}:1", frame=f, timeMs=f * 40, groupId=p)
        for f, p in zip(frames, people, strict=True)
    ]
    _save(project, faces)
    choice = cast_commands.selection(
        project,
        {
            "operation": "names",
            "voiceModel": "profiles",
            "castId": store.cast_id(project),
            "target": TARGET,
            "transcriptId": "t",
        },
    )
    video = Mock(pts=list(range(500)))
    video.film.source.time_base = Fraction(1, 25)
    audio = [Voice(p, frozenset(range(0, 800, 20)), "") for p in people]
    evidence = [_Evidence(moving={p: p}) for p in people]
    if not direct:
        evidence[2] = _Evidence()
    intro = {"name": "Вера", "kind": "self", "segmentId": "0"}
    address = {"name": "Вера", "kind": "address", "segmentId": "2"}
    with (
        patch.object(
            cast_commands.Selection,
            "speech",
            return_value={"transcriptId": "t", "segments": segments},
        ),
        patch.object(names, "admit", return_value=video),
        patch.object(names, "_check_film"),
        patch.object(names, "connect"),
        patch.object(name_model, "select", return_value=[intro]),
        patch.object(
            name_model,
            "verify",
            side_effect=[
                [dict(intro, frameId="f10", speaker="P001", addressee="")],
                [dict(address, frameId="f335", speaker="P002", addressee="P001")],
            ],
        ) as verify,
        patch.object(name_model, "independent", return_value=True) as independent,
        patch.object(names, "_images", return_value=([], {"f10": {}, "f335": {}})),
        patch("backend.generation.diarization.voices", return_value=audio),
        patch(
            "backend.generation.speaker_profiles.inspect", return_value=evidence
        ) as inspect,
    ):
        result = cast_commands.run(choice, "run", Event(), Mock(), os.replace)
    assert result["event"] == "castReady"
    inspect.assert_called_once()
    assert set(inspect.call_args.args[1]) == set(frames)
    assert verify.call_args.args[3] == [address]
    assert independent.call_count == int(direct)
    group = next(g for g in _catalog(project)["groups"] if g["id"] == "P001")
    row = group["evidence"][1]
    assert row["speaker"] == ("P002" if direct else "")
    assert ("профиль" in row["reason"]) != direct
    assert (
        group["name"]
        == store.annotations(project)[1][10][0]["name"]
        == ("Вера" if direct else "")
    )
    store.edit(
        project,
        {
            "castId": store.cast_id(project),
            "action": "split",
            "id": "P002",
            "faceIds": ["f460:1"],
        },
    )
    assert all(
        not g.get("evidence") and not g["name"] for g in _catalog(project)["groups"]
    )
