import json
from base64 import b64decode
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.cache.files import Files
from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.claim_recheck import _conversation, _windows, verify
from backend.generation.dialogue import Json, _Budget
from backend.generation.fact_review import generate_review
from backend.generation.recap_correction import corrected, proposal
from backend.generation.recheck import generate_recheck
from backend.generation.recheck_frames import extract_windows
from backend.inference.local_api import Target
from backend.inference.server import Cancelled, ServerError
from backend.ipc import insight_commands
from backend.ipc.recheck_commands import Inputs
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg
from tests.integration.test_fact_review_flow import _inputs
from tests.integration.test_fact_review_flow import _reply as review_reply


def _speech() -> Transcript:
    return Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=0,
        segments=[],
    )


def _focus(role: str = "open", lemma: str = "") -> Json:
    data = {"kind": "action" if lemma else "open", "role": role, "lemma": lemma}
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]
    }


def _reply(*, compare: bool = False, parsed: bool = False, **fields: object) -> Json:
    result: Json = {
        "status": "uncertain",
        "answer": "Надпись не читается.",
        "fact": "",
        "speaker": "",
        "addressee": "",
        "subject": "",
        "actor": "",
        "action": "",
        "state": "",
        "knowledge": "",
        "alternatives": [],
        "segmentIds": [],
        "frameIds": [],
    }
    if compare:
        result = {
            "status": "uncertain",
            "claimKey": "event:e2",
            "distinct": [],
        }
    elif parsed:
        result = {
            "status": "confirmed",
            "speaker": "",
            "actor": "",
            "subject": "",
            "addressee": "",
            "action": "",
            "state": "",
        }
    elif "frameIds" not in fields:
        result["priorEvidence"] = []
        result["anchor"] = ""
    result.update(fields)
    return {
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
        ]
    }


# @verifies REQ-FACT-003
# @verifies REQ-FACT-007
def test_review_wrong_memory_without_event(tmp_path: Path) -> None:
    film = tmp_path / "Разговор.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=1",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story, speech, analysis, memory = _inputs(4)
    for s, phrase in zip(
        speech["segments"],
        ["Ты придёшь?", "Я не приду.", "Жаль.", "Позднее признание."],
        strict=True,
    ):
        s["text"] = phrase
    story["events"].pop(1)
    analysis["scenes"] = [
        {"title": "Подсказка", "blocks": [{"eventIds": ["e1", "e3"]}]},
        analysis["scenes"][-1],
    ]
    claim = "Пётр предупредил Анну о визите"
    fact = memory["facts"][1]
    fact.update(text=claim + ".", eventIds=[], certainty="confirmed")
    fact["roles"] = {
        **fact["roles"],
        "speaker": "Пётр",
        "addressee": "Анна",
        "action": "предупредить",
        "subject": "визит",
    }
    memory["facts"] = [fact]
    sentence = claim + ", а свет погас."
    narrative: Json = {
        "narrativeId": "n",
        "recap": [{"sceneIds": [1], "text": "  " + sentence + "  "}],
    }
    server = Mock()
    server.chat.side_effect = [
        review_reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "scene": 1,
                        "kind": "fact",
                        "claim": part,
                        "roles": fact["roles"]
                        if part == claim
                        else {
                            **dict.fromkeys(fact["roles"], ""),
                            "actor": "свет",
                            "action": "погаснуть",
                        },
                    }
                    for part in (claim, "свет погас")
                ]
            }
        ),
        review_reply(
            {"rows": [{"n": n, "refs": [], "status": "uncertain"} for n in (1, 2)]}
        ),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        rows = generate_review(
            story, speech, analysis, narrative, memory, None, Event(), Mock()
        )["rows"]
    row = rows[0]
    assert (
        row["status"] == "confirmed"
        and row["eventIds"] == []
        and row["segmentIds"] == ["s2"]
    )
    primary = {
        "explanation": "Отказ",
        "alternative": "Может передумать",
        "basis": "Не приду",
        "certainty": "clear",
        "frameIds": ["f5"],
        "segmentIds": ["s2"],
    }
    judge = {
        "verdict": "conflict",
        "comparison": "Обещания нет",
        "limitation": "Неизвестен говорящий",
        "quoteId": "s2",
        "frameIds": ["f5"],
        "segmentIds": ["s2"],
    }

    def run() -> Json:
        with patch(
            "backend.generation.dialogue.connect", return_value=nullcontext(server)
        ):
            return verify(
                project,
                story,
                speech,
                analysis,
                narrative,
                memory,
                rows,
                row,
                True,
                None,
                Event(),
                Mock(),
            )

    server.reset_mock()
    server.chat.side_effect = [review_reply(primary), review_reply(judge)]
    result = run()
    first, second = server.chat.call_args_list
    parts = first.args[0]["messages"][1]["content"]
    data = json.loads(parts[0]["text"])
    assert [s["text"] for s in data["speech"]] == [
        "Ты придёшь?",
        "Я не приду.",
        "Жаль.",
    ]
    assert data["omittedPhrases"] == 1 and data["targetSegmentIds"] == ["s2"]
    assert not any(
        word in str(data)
        for word in ("Пётр", "Подсказка", "Событие", "Анна", "погас", "roles", "Память")
    )
    assert parts[2]["image_url"]["url"].startswith("data:image/png;base64,")
    assert (
        json.loads(second.args[0]["messages"][1]["content"][0]["text"])["review"] == row
    )
    assert result["frames"][0]["timeMs"] == 200
    assert (
        corrected(narrative, result, rows, speech)["recap"][0]["text"]
        == "  В разговоре звучит: «Я не приду.», а свет погас.  "
    )
    assert narrative["recap"][0]["text"] == "  " + sentence + "  "
    overlapping = dict(row, claim=sentence)
    assert proposal(narrative, [row, overlapping], overlapping, "Замена") is None
    repeated = dict(row, text=f"{claim} или {claim}?")
    assert proposal(narrative, [repeated], repeated, "Замена") is None
    # Закадровую речь не превращаем в уверенную правку даже при настойчивом судье.
    server.chat.side_effect = [
        review_reply(dict(primary, certainty="uncertain")),
        review_reply(judge),
    ]
    uncertain = run()
    assert (
        uncertain["proposal"] is None
        and uncertain["judgement"]["verdict"] == "uncertain"
    )
    with pytest.raises(ValueError, match="Нет обоснованного"):
        corrected(narrative, uncertain, rows, speech)
    with (
        patch("backend.generation.claim_recheck.extract_windows", return_value=[]),
        pytest.raises(ValueError, match="Нет кадров"),
    ):
        run()
    server.chat.side_effect = [review_reply(dict(primary, frameIds=["f999"]))]
    with pytest.raises(ValueError, match="frameIds"):
        run()


def _review_one(
    story: Dialogue,
    speech: Transcript,
    analysis: Json,
    memory: Json,
    narrative: Json,
    kind: str,
    scene: int,
    refs: list[int],
) -> list[Json]:
    claim = {
        "n": 1,
        "scene": scene,
        "kind": kind,
        "claim": narrative["recap"][0]["text"],
        "roles": memory["facts"][0]["roles"],
    }
    server = Mock()
    server.chat.side_effect = [
        review_reply({"rows": [claim]}),
        review_reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "refs": refs,
                        "status": "confirmed" if refs else "uncertain",
                    }
                ]
            }
        ),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        rows: list[Json] = generate_review(
            story, speech, analysis, narrative, memory, None, Event(), Mock()
        )["rows"]
    return rows


def _assertive_server(segment: str, comparison: str = "Противоречие") -> Mock:
    server = Mock()
    refs = {"segmentIds": [segment], "frameIds": []}
    server.chat.side_effect = [
        review_reply(
            {
                **refs,
                "explanation": "Событие",
                "alternative": "Иная версия",
                "basis": "Реплика",
                "certainty": "clear",
            }
        ),
        review_reply(
            {
                **refs,
                "comparison": comparison,
                "limitation": "Только речь",
                "verdict": "conflict",
                "quoteId": segment,
            }
        ),
    ]
    return server


# @verifies REQ-FACT-003
@pytest.mark.parametrize("cut", ["scene", "block"])
def test_overlapping_future_speech_and_frames_are_excluded(cut: str) -> None:
    story, speech, analysis, memory = _inputs(3)
    for i, (start, end) in enumerate([(8000, 10000), (9000, 9300), (9500, 9700)]):
        speech["segments"][i].update({"startMs": start, "endMs": end})
        memory["facts"][i].update(startMs=start, endMs=end)
    story["events"][1]["frames"] = [{"frameId": "f220", "timeMs": 8800}]
    if cut == "block":
        analysis["scenes"] = [{"blocks": [s["blocks"][0] for s in analysis["scenes"]]}]
    narrative = {"recap": [{"sceneIds": [1], "blockIds": [1], "text": "Первая сцена."}]}
    row = {
        "paragraph": 1,
        "sentence": 1,
        "text": "Первая сцена.",
        "claimScene": 1,
        "segmentIds": ["s1"],
        "eventIds": ["e1"],
    }
    data, windows, _ = _conversation(
        story, speech, analysis, narrative, memory, row, 10000, Event()
    )
    assert data["speech"] == speech["segments"][:1]
    assert windows == [(8000, 8800)]
    # Даже фраза без собственного события недоступна, если её раскрывает
    # тот же факт, что и свидетельство следующей сцены.
    story["events"].pop()
    if cut == "block":
        analysis["scenes"][0]["blocks"].pop()
    else:
        analysis["scenes"].pop()
    memory["facts"].pop()
    memory["facts"][1].update(segmentIds=["s2", "s3"], endMs=9700)
    data, _, _ = _conversation(
        story, speech, analysis, narrative, memory, row, 10000, Event()
    )
    assert data["speech"] == speech["segments"][:1]
    memory["facts"][1].update(segmentIds=["s3"], eventIds=[], startMs=9500)
    analysis["scenes"][-1]["blocks"][-1]["factIds"] = ["f2"]
    data, _, _ = _conversation(
        story, speech, analysis, narrative, memory, row, 10000, Event()
    )
    assert data["speech"] == speech["segments"][:1]


# @verifies REQ-FACT-003
# @verifies REQ-FACT-004
@pytest.mark.parametrize("case", ["knowledge", "scene", "no_refs"])
def test_no_confident_edit_from_late_admission_or_unlinked_scene(case: str) -> None:
    story, speech, analysis, memory = _inputs()
    speech["segments"][0]["text"] = "Я только подозреваю."
    speech["segments"][1]["text"] = "Признаюсь, это я."
    memory["facts"][0].update(kind="suspicion", text="Анна подозревала Ивана.")
    memory["facts"][1].update(text="Позже Иван признался в краже.")
    scenes = [1, 2]
    if case != "scene":
        scenes = [1]
        analysis["scenes"] = [{"blocks": [{"eventIds": ["e1", "e2"]}]}]
    narrative = {
        "recap": [{"sceneIds": scenes, "text": "Анна знала о краже с самого начала."}]
    }
    rows = _review_one(
        story,
        speech,
        analysis,
        memory,
        narrative,
        "knowledge" if case == "knowledge" else "fact",
        0 if case == "scene" else 1,
        [2] if case == "knowledge" else [],
    )
    row = rows[0]
    assert row["ambiguous"] == (case != "no_refs")
    if case == "no_refs":
        assert not row["segmentIds"] and not row["eventIds"]
    if case == "knowledge":
        assert row["segmentIds"] == ["s2"] and row["status"] == "uncertain"
    server = _assertive_server("s1")
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        result = verify(
            Mock(),
            story,
            speech,
            analysis,
            narrative,
            memory,
            rows,
            row,
            False,
            None,
            Event(),
            Mock(),
        )
    assert result["judgement"]["verdict"] == "uncertain"
    assert result["proposal"] is None and not result["judgement"]["quoteId"]
    assert result["targetSegmentIds"] == [] and result["primary"]["segmentIds"] == []
    assert result["judgement"]["segmentIds"] == []
    server.chat.assert_not_called()
    with (
        patch("backend.generation.claim_recheck.extract_windows") as extract,
        pytest.raises(ValueError, match="Проверка с кадрами невозможна"),
    ):
        verify(
            Mock(),
            story,
            speech,
            analysis,
            narrative,
            memory,
            rows,
            row,
            True,
            None,
            Event(),
            Mock(),
        )
    extract.assert_not_called()
    if case != "no_refs":
        assert result["shownIds"] == ["s1"]
        assert "Момент" in result["judgement"]["limitation"]
    else:
        assert "нет прямых ссылок" in result["judgement"]["limitation"]


# @verifies REQ-FACT-003
# @verifies REQ-FACT-004
def test_ambiguous_keeps_earlier_targets_and_only_uses_first_event_as_context() -> None:
    story, speech, analysis, memory = _inputs(6)
    analysis["scenes"] = [
        {"blocks": [{"eventIds": ["e1", "e2", "e3"]}]},
        analysis["scenes"][3],
        {"blocks": [{"eventIds": ["e5", "e6"]}]},
    ]
    narrative = {"recap": [{"sceneIds": [3], "text": "Уже знала."}]}
    row = {
        "paragraph": 1,
        "sentence": 1,
        "claim": "Уже знала",
        "text": "Уже знала.",
        "claimScene": 3,
        "ambiguous": True,
        "status": "uncertain",
        "segmentIds": ["s1", "s2", "s3", "s6"],
        "eventIds": ["e1", "e2", "e3", "e6"],
    }
    server = _assertive_server("s2")
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        check = verify(
            Mock(),
            story,
            speech,
            analysis,
            narrative,
            memory,
            [row],
            row,
            False,
            None,
            Event(),
            Mock(),
        )
    assert check["targetSegmentIds"] == ["s1", "s2", "s3"]
    assert "s5" in check["shownIds"] and "s6" not in check["shownIds"]
    assert check["judgement"]["verdict"] == "uncertain" and check["proposal"] is None
    for call in server.chat.call_args_list:
        data = json.loads(call.args[0]["messages"][1]["content"])
        assert data["targetSegmentIds"] == ["s1", "s2", "s3"] and "Фраза 6" not in str(
            data
        )
    _, windows, _ = _conversation(
        story, speech, analysis, narrative, memory, row, 10000, Event()
    )
    assert windows == [(100, 180), (200, 280), (300, 380)]


# @verifies REQ-FACT-003
@pytest.mark.parametrize("linked", [True, False])
def test_compound_fact_does_not_hide_separately_available_phrase(linked: bool) -> None:
    story, speech, analysis, memory = _inputs(2)
    first, compound = memory["facts"]
    compound.update(segmentIds=["s1", "s2"], startMs=100)
    if not linked:
        first["eventIds"] = []
        story["events"][0]["segmentIds"] = []
        story["events"][0]["frames"] = [{"frameId": "f4", "timeMs": 180}]
    narrative = {"recap": [{"sceneIds": [1], "text": "Сначала."}]}
    row = {
        "paragraph": 1,
        "sentence": 1,
        "text": "Сначала.",
        "claimScene": 1,
        "segmentIds": ["s1"],
        "eventIds": first["eventIds"],
    }
    data, windows, _ = _conversation(
        story, speech, analysis, narrative, memory, row, 10000, Event()
    )
    assert data["targetSegmentIds"] == ["s1"] and windows == [(100, 180)]
    assert data["speech"] == speech["segments"][:1]
    compound["revealedMs"] = 400
    data, windows, limit = _conversation(
        story, speech, analysis, narrative, memory, row, 10000, Event()
    )
    assert not data["targetSegmentIds"] and not windows and limit and not data["speech"]


# @verifies REQ-FACT-007
def test_both_missing_facts_share_disclosure_without_event() -> None:
    story, speech, analysis, memory = _inputs()
    story["events"].pop(0)
    analysis["scenes"].pop(0)
    fact = memory["facts"][0]
    fact.update(eventIds=[], revealedMs=200)
    memory["facts"] = [
        fact,
        dict(fact, id="other", text="Вторая версия", revealedMs=270),
    ]
    narrative = {"recap": [{"sceneIds": [1], "text": "Гаснет свет."}]}
    rows = _review_one(story, speech, analysis, memory, narrative, "fact", 1, [])
    missing = [r for r in rows if r["status"] == "missing"]
    assert len(missing) == 2
    for row in missing:
        assert row["availableMs"] == 270 and not row["eventIds"]
        with patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(_assertive_server("s1")),
        ):
            check = verify(
                Mock(),
                story,
                speech,
                analysis,
                narrative,
                memory,
                rows,
                row,
                False,
                None,
                Event(),
                Mock(),
            )
        assert check["shownIds"] == ["s1"] and check["proposal"] is None


def _grid() -> Mock:
    video = Mock()
    video.pts = tuple(range(1234, 1234 + 1390000, 40))
    video.film.source.time_base = Fraction(1, 1000)
    return video


def _pixels(
    video: object, positions: list[int], side: int, *, checkpoint: Callable[[], None]
) -> Iterator[tuple[int, bytes]]:
    for i in positions:
        checkpoint()
        yield i, b"png"


# @verifies REQ-FACT-003
@pytest.mark.parametrize("extra_holes", [False, True])
def test_fragmented_phrase_windows_share_one_pts_grid(extra_holes: bool) -> None:
    spans = [(1384020, 1385600), (1386280, 1387800), (1387920, 1389600)]
    phrases = [
        Segment(segmentId=f"s{551 + i}", startMs=a, endMs=b, text="Фраза")
        for i, (a, b) in enumerate(spans)
    ]
    forbidden = [1388600, 1388800, 1389000, 1389160, 1389200, 1389400]
    if extra_holes:
        forbidden.extend(range(1384080, 1385600, 80))
    windows = _windows(phrases, [(t, t + 1) for t in forbidden])
    assert (1389161, 1389200) in windows
    assert (len(windows) > 12) == extra_holes
    with (
        patch("backend.generation.recheck_frames.admit", return_value=_grid()) as admit,
        patch(
            "backend.generation.recheck_frames.decode", side_effect=_pixels
        ) as decode,
        patch("backend.generation.recheck_frames._check_film") as check,
    ):
        frames = extract_windows(Mock(), windows, spans, Event(), 512)
    admit.assert_called_once()
    decode.assert_called_once()
    check.assert_called_once()
    times = [f["timeMs"] for f in frames]
    assert times == sorted(set(times)) and len(times) == 12
    assert all(
        t % 40 == 0 and t not in forbidden and any(a <= t < b for a, b in windows)
        for t in times
    )
    assert all(any(a <= t < b for t in times) for a, b in spans)
    assert decode.call_args.args[1] == [t // 40 for t in times]


# @verifies REQ-FACT-003
def test_empty_pts_windows_cannot_supply_a_frame() -> None:
    with (
        patch("backend.generation.recheck_frames.admit", return_value=_grid()),
        patch("backend.generation.recheck_frames.decode") as decode,
        pytest.raises(ValueError, match="Нет кадров MKV"),
    ):
        extract_windows(Mock(), [(1, 40), (41, 80)], [(0, 80)], Event(), 512)
    decode.assert_not_called()


# @verifies REQ-FACT-003
def test_real_pts_and_phrase_budget_not_nominal_fps() -> None:
    video = _grid()
    # 24 кадра/с с округлением PTS до тиков контейнера и ненулевым началом.
    times = [round(i * 1000 / 24) for i in range(30)]
    video.pts = tuple(1234 + t for t in times)
    spans = [(t, t + 1) for t in times[::2]]
    with (
        patch("backend.generation.recheck_frames.admit", return_value=video),
        patch(
            "backend.generation.recheck_frames.decode", side_effect=_pixels
        ) as decode,
        patch("backend.generation.recheck_frames._check_film"),
    ):
        frames = extract_windows(Mock(), spans, spans, Event(), 512)
    decode.assert_called_once()
    selected = [f["timeMs"] for f in frames]
    assert len(set(selected)) == len(selected) == 12
    assert set(selected).issubset(times[::2])
    assert (selected[0], selected[-1]) == (times[0], times[-2])


# @verifies REQ-FACT-004
@pytest.mark.parametrize("partial", [False, True])
def test_no_frames_between_remote_phrases(partial: bool) -> None:
    story, speech, analysis, memory = _inputs(4 if partial else 3)
    if partial:
        # Начало следующей сцены перекрывает последний интервал речи.
        story["events"][3]["frames"] = [{"frameId": "f34500", "timeMs": 1380000}]
        speech["segments"][3].update({"startMs": 1381000, "endMs": 1382000})
        memory["facts"][3].update(startMs=1381000, endMs=1382000)
    for i, at in enumerate([0, 600000, 1380000]):
        speech["segments"][i].update({"startMs": at, "endMs": at + 1000})
        memory["facts"][i].update(startMs=at, endMs=at + 1000)
    narrative = {"recap": [{"sceneIds": [3], "text": "Два эпизода."}]}
    row = {
        "paragraph": 1,
        "sentence": 1,
        "text": "Два эпизода.",
        "claim": "Два эпизода",
        "status": "uncertain",
        "claimScene": 3,
        "segmentIds": ["s1", "s3"],
        "eventIds": ["e1", "e3"],
    }

    server = _assertive_server("s1")
    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(server),
        ),
        patch("backend.generation.recheck_frames.admit", return_value=_grid()) as admit,
        patch(
            "backend.generation.recheck_frames.decode", side_effect=_pixels
        ) as decode,
        patch("backend.generation.recheck_frames._check_film") as check,
    ):
        result = verify(
            Mock(),
            story,
            speech,
            analysis,
            narrative,
            memory,
            [row],
            row,
            True,
            None,
            Event(),
            Mock(),
        )
    admit.assert_called_once()
    check.assert_called_once()
    assert decode.call_count == (1 if partial else 2)
    times = [f["timeMs"] for f in result["frames"]]
    assert len(times) <= 12 and all(t < 1000 or 1380000 <= t < 1381000 for t in times)
    assert result["shownIds"] == ["s1", "s3"]
    if partial:
        assert max(times) < 1000
        assert "Без визуальной проверки: s3" in result["judgement"]["limitation"]
        assert (
            result["judgement"]["verdict"] == "uncertain"
            and not result["judgement"]["quoteId"]
        )
        assert result["proposal"] is None
        first = server.chat.call_args_list[0].args[0]["messages"][1]["content"]
        assert json.loads(first[0]["text"])["segmentsWithoutFrames"] == ["s3"]
    else:
        assert min(times) < 1000 and max(times) >= 1380000
        assert "без промежутков" in result["judgement"]["limitation"]
        assert result["judgement"]["verdict"] == "conflict" and result["proposal"]


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    "text,other",
    [
        ("Пётр вошёл и сел.", "сел"),
        ("Пётр вошёл, а затем сел.", "затем сел"),
        ("Пётр вошёл, но не сел.", "не сел"),
        ("Пётр вошёл, а спокойно сел.", "спокойно сел"),
    ],
)
def test_replacement_does_not_remove_shared_subject(text: str, other: str) -> None:
    narrative = {"recap": [{"text": text, "sceneIds": [1]}]}
    row = {"paragraph": 1, "sentence": 1, "text": text, "claim": "Пётр вошёл"}
    assert (
        proposal(
            narrative,
            [row, dict(row, claim=other, clauseSubject="Пётр")],
            row,
            "Дверь открылась",
        )
        is None
    )


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    "other,subject",
    [
        ("он не сел", "он"),
        ("он сел", "он"),
        ("тот замолчал", "тот"),
        ("Вера его увидела", "Вера"),
        ("Вера подошла к нему", "Вера"),
        ("его сестра улыбнулась", "его сестра"),
    ],
)
def test_replacement_preserves_pronoun_antecedent(other: str, subject: str) -> None:
    conjunction = "но" if subject == "он" else "а"
    text = f"Пётр вошёл, {conjunction} {other}."
    narrative = {"recap": [{"text": text, "sceneIds": [1]}], "narrativeId": "n"}
    row = {
        "paragraph": 1,
        "sentence": 1,
        "text": text,
        "claim": "Пётр вошёл",
        "segmentIds": ["s1"],
    }
    rows = [row, dict(row, claim=other, clauseSubject=subject)]
    assert proposal(narrative, rows, row, "Дверь открылась") is None
    # Проверяем также принятие предложения из старого кэша.
    cached = {
        "row": row,
        "judgement": {"quoteId": "s1"},
        "proposal": {
            "paragraph": 1,
            "before": text,
            "after": text.replace("Пётр вошёл", "Дверь открылась"),
        },
    }
    with pytest.raises(ValueError, match="Нет обоснованного"):
        corrected(narrative, cached, rows, _speech())


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    "quote",
    [
        "Максим предупредил родителей,",
        "Максим предупредил родителей: ",
        "Максим предупредил родителей;",
        "Максим предупредил —",
        "Максим предупредил родителей…",
        "Максим предупредил родителей...",
        ", что приведёт Аллу.",
        "…и привёл Аллу.",
        "что приведёт Аллу.",
        "Что приведёт Аллу.",
        "И привёл Аллу.",
        "Максим предупредил, что",
        "Максим предупредил родителей, что он",
        "Максим разговаривал со",
        "Он предупредил P001.",
    ],
)
def test_incomplete_quote_is_not_a_proposal(quote: str) -> None:
    story, speech, analysis, memory = _inputs(4)
    analysis["scenes"] = [{"blocks": [{"eventIds": ["e1", "e2", "e3", "e4"]}]}]
    for s, text in zip(
        speech["segments"],
        [
            "Прошло три дня.",
            quote,
            "что приведёт Аллу.",
            "Девушка произвела хорошее впечатление.",
        ],
        strict=True,
    ):
        s["text"] = text
    sentence = "Спустя три дня Макс привёл Аллу к родителям."
    narrative = {"narrativeId": "n", "recap": [{"sceneIds": [1], "text": sentence}]}
    row = {
        "paragraph": 1,
        "sentence": 1,
        "text": sentence,
        "claim": sentence[:-1],
        "status": "uncertain",
        "claimScene": 1,
        "segmentIds": ["s2"],
        "eventIds": ["e2"],
        "reason": "Говорящий P001",
    }
    server = _assertive_server("s2")
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        result = verify(
            Mock(),
            story,
            speech,
            analysis,
            narrative,
            memory,
            [row],
            row,
            False,
            None,
            Event(),
            Mock(),
        )
    assert result["judgement"]["verdict"] == "conflict"
    assert result["proposal"] is None and not result["judgement"]["quoteId"]
    assert result["shownIds"] == ["s1", "s2", "s3", "s4"]
    prompt = server.chat.call_args.args[0]["messages"][0]["content"]
    assert "не доказывает противоречия" in prompt and "Не копируй ID лиц" in prompt
    with pytest.raises(ValueError, match="Нет обоснованного"):
        corrected(narrative, result, [row], speech)


# @verifies REQ-FACT-004
def test_comparison_must_not_repeat_face_id_from_report() -> None:
    story, speech, analysis, memory = _inputs(1)
    sentence = "Максим приехал."
    narrative = {"recap": [{"sceneIds": [1], "text": sentence}]}
    row = {
        "paragraph": 1,
        "sentence": 1,
        "text": sentence,
        "claim": sentence[:-1],
        "status": "uncertain",
        "claimScene": 1,
        "segmentIds": ["s1"],
        "eventIds": ["e1"],
        "reason": "Говорящий P001",
    }
    server = _assertive_server("s1", "Говорящий P001")
    with (
        patch("backend.generation.dialogue.connect", return_value=nullcontext(server)),
        pytest.raises(ValueError, match="вместо ID лица"),
    ):
        verify(
            Mock(),
            story,
            speech,
            analysis,
            narrative,
            memory,
            [row],
            row,
            False,
            None,
            Event(),
            Mock(),
        )


# @verifies REQ-FACT-007
# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    "quote,allowed",
    [
        ("Максим предупредил родителей,", False),
        ("Максим предупредил родителей, что он", False),
        ("Максим разговаривал со", False),
        ("что приведёт Аллу.", False),
        ("Максим предупредил родителей, что он задержится.", True),
        ("Максим разговаривал со мной.", True),
        ("Прошло три дня.", True),
        ("Максим не приехал!", True),
        ("Девушка произвела на них хорошее впечатление", True),
    ],
)
def test_old_quote_is_rechecked_before_display_and_acceptance(
    tmp_path: Path, quote: str, allowed: bool
) -> None:
    story, speech, _, memory = _inputs(1)
    speech["segments"][0]["text"] = quote
    text = "Максим приехал."
    narrative: Json = {"narrativeId": "n", "recap": [{"sceneIds": [1], "text": text}]}
    inputs = Inputs(story, speech, None, narrative, None)
    choice = Mock(
        project=create_project(tmp_path, Draft("Серия", 5)),
        film="film",
        narrative_id="n",
    )
    choice.scenes.source.key = "source"
    choice.scenes.source.dialogue_id = "d"
    choice.narrative.key = "story"
    files = Files(choice.project)
    row = {
        "claimId": "c",
        "paragraph": 1,
        "sentence": 1,
        "text": text,
        "claim": text[:-1],
        "segmentIds": ["s1"],
    }
    edit = {"paragraph": 1, "before": text, "after": f"В разговоре звучит: «{quote}»."}
    check = {
        "row": row,
        "judgement": {"quoteId": "s1", "comparison": "Сохранённый разбор"},
        "proposal": edit,
    }

    def store(kind: str, identity: str, answer: Json, **options: str) -> None:
        summary = {"kind": kind, "insightId": identity, **options}
        record: Json = {"summary": summary, "answer": answer}
        if kind != "facts":
            saved = insight_commands.dependencies(choice, summary, inputs)
            record["binding"] = insight_commands.binding(inputs, saved, record)
        files.put(
            insight_commands.prefix(choice, kind != "facts") + identity,
            json.dumps(record).encode(),
        )

    memory_id, report_id, check_id, old_id = (k * 32 for k in "abcd")
    store("facts", memory_id, memory)
    store("review", report_id, {"rows": [row]}, memoryId=memory_id)
    ids = {"memoryId": memory_id, "reportId": report_id, "claimId": "c"}
    store("verification", check_id, check, **ids)
    store(
        "correction",
        old_id,
        {**check, "recap": [{"text": edit["after"]}]},
        **ids,
        verificationId=check_id,
    )
    viewed = next(insight_commands.records(choice, check_id, inputs=inputs))["answer"]
    assert viewed["judgement"]["comparison"] == "Сохранённый разбор"
    assert viewed["proposal"] == (edit if allowed else None)
    assert viewed["judgement"]["quoteId"] == ("s1" if allowed else "")
    assert (
        next(insight_commands.records(choice, old_id, inputs=inputs))["answer"][
            "recap"
        ][0]["text"]
        == edit["after"]
    )
    options = {**ids, "kind": "correction", "verificationId": check_id}
    saved = insight_commands.dependencies(choice, options, inputs)
    assert saved["verification"] == check

    def accept() -> Json:
        return insight_commands.generate(
            choice, inputs, options, saved, Event(), Mock()
        )

    if allowed:
        assert accept()["recap"][0]["text"] == edit["after"]
    else:
        with pytest.raises(ValueError, match="Нет обоснованного"):
            accept()


# @verifies REQ-REV-002
# @verifies REQ-CAST-006
def test_silent_short_action_between_anchors(tmp_path: Path) -> None:
    film = tmp_path / "Немая сцена.mkv"
    ffmpeg(
        "-itsoffset",
        "1.2",
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=6,drawbox=x=80:y=50:w=160:h=80:color=red:t=fill:enable='between(n,75,76)'",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story = Dialogue(
        mode="characters",
        castId="v1",
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e2",
                "text": "Виден документ.",
                "segmentIds": [],
                "frames": [
                    {"frameId": "f50", "timeMs": 2000},
                    {"frameId": "f100", "timeMs": 4000},
                ],
            }
        ],
    )

    stop = Event()
    speech = _speech()

    def run() -> Json:
        return generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Что видно?",
            True,
            None,
            None,
            None,
            None,
            stop,
            Mock(),
        )

    face = {"id": "P001", "name": "Ира", "box": [0.1, 0.1, 0.2, 0.2]}
    with (
        patch("backend.cast.store.annotations") as annotations,
        patch("backend.generation.recheck.Server") as server,
    ):
        annotations.return_value = ("other", {})
        with pytest.raises(ValueError, match="Каталог"):
            run()
        server.assert_not_called()
        annotations.return_value = ("v1", {75: [face]})
        chat = server.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _focus(),
            _reply(
                status="confirmed",
                answer="Виден красный прямоугольник.",
                fact="Виден красный прямоугольник.",
                action="видеть",
                frameIds=["f75"],
            ),
            _reply(compare=True, status="confirmed", segmentIds=[]),
            _reply(parsed=True, action="видеть", anchor="Виден документ"),
        ]
        result = run()
        _, first, second, _ = chat.call_args_list
        parts = first.args[0]["messages"][1]["content"]
        data = json.loads(parts[0]["text"])
        assert data["speech"] == ""
        assert "events" not in data and "Виден документ" not in parts[0]["text"]
        properties = first.args[0]["response_format"]["json_schema"]["schema"][
            "properties"
        ]
        assert properties["frameIds"]["items"]["enum"] == [
            f["frameId"] for f in result["frames"]
        ]
        assert properties["segmentIds"]["maxItems"] == 0
        comparison = json.loads(second.args[0]["messages"][1]["content"])
        assert comparison["primary"]["frameIds"] == ["f75"]
        assert "frames" not in comparison
        assert [(f["frameId"], f["faces"]) for f in data["frames"] if f["faces"]] == [
            ("f75", [face])
        ]
        assert [p["image_url"]["url"] for p in parts if p["type"] == "image_url"] == [
            "data:image/png;base64," + f["png"] for f in result["frames"]
        ]
        assert result["frameIds"] == ["f75"]
        assert [f["timeMs"] for f in result["frames"] if f["original"]] == [2000, 4000]
        red = []
        for frame in result["frames"]:
            assert 2000 <= frame["timeMs"] <= 4000
            image = cv2.imdecode(
                np.frombuffer(b64decode(frame["png"]), np.uint8), cv2.IMREAD_COLOR
            )
            assert image is not None
            if image[90, 160, 2] > 200:
                red.append((frame["timeMs"], frame["original"]))
        assert red == [(3000, False)]
        speech["segments"] = [
            Segment(segmentId="s1", startMs=1960, endMs=2000, text="Группа крови II.")
        ]
        story["events"][0]["segmentIds"] = ["s1"]
        story["events"][0]["frames"] = [
            {"frameId": "f50", "timeMs": 2000},
            {"frameId": "f54", "timeMs": 2160},
        ]
        chat.side_effect = [
            _focus(),
            _reply(frameIds=["f52"]),
            _reply(compare=True, segmentIds=["s1"]),
        ]
        widened = run()
        visual, matching = chat.call_args_list[-2:]
        assert "Группа крови" not in visual.args[0]["messages"][1]["content"][0]["text"]
        versions = json.loads(matching.args[0]["messages"][1]["content"])
        assert versions["speech"] == "s1: Группа крови II."
        assert versions["targetRange"] == {"first": "s1", "last": "s1"}
        assert versions["primary"]["status"] == "uncertain"
        assert widened["status"] == "uncertain"
        assert (
            widened["answer"]
            == "По кадрам: Надпись не читается.\nВ речи: Группа крови II."
        )
        assert widened["frameIds"] == ["f52"] and widened["segmentIds"] == ["s1"]
        assert [(f["timeMs"], f["original"]) for f in widened["frames"]] == [
            (1960, False),
            (2000, True),
            (2080, False),
            (2160, True),
        ]
        speech["segments"] = []
        story["events"][0]["segmentIds"] = []
        story["events"][0]["frames"] = [{"frameId": "f5", "timeMs": 200}]
        chat.side_effect = [
            _focus(),
            _reply(frameIds=["f5"]),
            _reply(compare=True, segmentIds=[]),
        ]
        unclear = run()
        assert unclear["status"] == "uncertain" and not unclear["correction"]
        assert (unclear["startMs"], unclear["endMs"]) == (0, 1200)
        assert all(0 <= f["timeMs"] < 1200 for f in unclear["frames"])
        story["events"][0]["frames"] = [{"frameId": "f5", "timeMs": 201}]
        with pytest.raises(ValueError, match="Опорный"):
            run()
        story["events"][0]["frames"] = [{"frameId": "f149", "timeMs": 5960}]
        with patch("backend.generation.recheck_frames.decode") as decode:

            def cancel(*args: object, checkpoint: Callable[[], None]) -> None:
                stop.set()
                checkpoint()

            decode.side_effect = cancel
            with pytest.raises(Cancelled):
                run()
            assert decode.call_args.args[1][-1] == 149
            assert chat.call_count == 10


# @verifies REQ-REV-003
# @verifies REQ-GEN-002
def test_text_context_across_scene_boundary_without_video(tmp_path: Path) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    words = {
        332: "У нас с Аллой",
        333: "будет ребёнок.",
        341: "Он откладывал встречу с Олей.",
        342: "Он не знал, как сказать",
        343: "что придётся",
        344: "расстаться",
        345: "с Олей.",
        346: "Она",
        347: "Что?",
        348: "Она беременна.",
        349: "Ты уверен?",
    }
    speech["segments"] = [
        Segment(
            segmentId=f"s{i}",
            startMs=i * 2250,
            endMs=i * 2250 + 2000,
            text=words.get(i, "Да."),
        )
        for i in range(300, 350)
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e1",
                "text": "Разговор о ребёнке.",
                "segmentIds": ["s332", "s333"],
            },
            {
                "eventId": "e2",
                "text": "Он уверен, что Оля беременна.",
                "segmentIds": ["s345", "s348"],
            },
        ],
    )
    analysis = {
        "scenes": [
            {
                "title": "Известие",
                "summary": "Ожидают ребёнка",
                "blocks": [{"eventIds": ["e1"]}],
            },
            {
                "title": "Встреча",
                "summary": "Новость об Оле",
                "blocks": [{"eventIds": ["e2"]}],
            },
            *[
                {"title": "Другая сцена", "summary": "В пути", "blocks": []}
                for _ in range(3)
            ],
            {"title": "Эпилог", "summary": "Признание", "blocks": []},
        ]
    }
    narrative = {
        "recap": [
            {"sceneIds": [2], "text": "Пересказ разговора."},
            {"sceneIds": [1], "text": "Другой текст."},
        ]
    }
    changes = [
        {"scene": 2, "kind": "belief", "text": "Он подозревает."},
        {"scene": 6, "kind": "knowledge", "text": "Он слышит признание."},
    ]
    warnings = [{"sceneIds": [2, 6], "text": "Когда брат узнал правду?"}]
    continuity = {
        "histories": [{"name": "Брат", "changes": changes, "warnings": warnings}]
    }
    target = Target(
        baseUrl="http://127.0.0.1:8080/v1", model="test", context=12288, reasoning="off"
    )
    with (
        patch("backend.generation.recheck.connect") as connect,
        patch("backend.generation.recheck_frames.admit") as admit,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        observation = _reply(
            answer="Голос за кадром не опознан.",
            knowledge="Подозрение, не знание до признания.",
            alternatives=["Алла: ждут ребёнка.", "Оля: упомянута перед местоимением."],
            priorEvidence=["s332", "s333"],
            segmentIds=["s333", "s345", "s348"],
        )
        chat.side_effect = [
            _focus(),
            observation,
            _reply(compare=True, claimKey="warning:1:1"),
        ]
        result = generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кто говорит и о ком?",
            False,
            target,
            analysis,
            narrative,
            continuity,
            Event(),
            Mock(),
        )
        admit.assert_not_called()
        _, initial, matched = chat.call_args_list
        source = json.loads(initial.args[0]["messages"][1]["content"])
        assert "targetSegmentIds" not in source
        assert source["targetRange"] == {"first": "s345", "last": "s348"}
        schema = initial.args[0]["response_format"]["json_schema"]["schema"][
            "properties"
        ]
        assert list(schema)[:2] == ["priorEvidence", "anchor"]
        assert schema["anchor"]["enum"] == ["", "s345", "s348"]
        assert list(schema).index("subject") < list(schema).index("fact")
        earlier = schema["priorEvidence"]["items"]["enum"]
        assert "s332" in earlier and "s344" in earlier and "s345" not in earlier
        continuous = "\n".join(
            f"{s['segmentId']}: {s['text']}" for s in speech["segments"][-18:]
        )
        assert source["speech"].endswith(continuous) and "→" not in source["speech"]
        assert "startMs" not in source["speech"] and "endMs" not in source["speech"]
        assert not source.keys() & {
            "events",
            "scenes",
            "recap",
            "histories",
            "threads",
            "arcs",
        }
        assert connect.call_args.args[0] == target
        request = matched.args[0]
        assert request["response_format"]["json_schema"]["strict"]
        properties = request["response_format"]["json_schema"]["schema"]["properties"]
        data = json.loads(request["messages"][1]["content"])
        claims = data["claims"]
        assert properties["claimKey"]["enum"] == ["", *claims]
        assert data["sceneId"] == 2 and claims["title:2"]["text"] == "Встреча"
        assert claims["history:1:1"]["kind"] == "belief"
        assert claims["history:1:2"]["text"] == changes[1]["text"]
        assert claims["warning:1:1"]["text"] == warnings[0]["text"]
        assert "summary:4" not in claims and claims["summary:6"]["text"] == "Признание"
        assert result["sceneIds"] == [2, 6]
        assert (
            claims["recap:1"]["text"] == "Пересказ разговора."
            and "recap:2" not in claims
        )
        assert data["speech"].endswith(continuous) and "s300:" not in data["speech"]
        assert result["frames"] == [] and result["speaker"] == ""
        assert result["status"] == "uncertain" and len(result["alternatives"]) == 2
        assert result["knowledge"] == "Подозрение, не знание до признания."
        assert result["segmentIds"] == ["s332", "s333", "s345", "s348"]
        assert data["primary"]["segmentIds"] == result["segmentIds"]
        invalid = _reply(compare=True, claimKey="summary:4")
        chat.side_effect = [_focus(), observation, invalid, invalid]
        with pytest.raises(ServerError, match="ссылки"):
            generate_recheck(
                project,
                story,
                speech,
                "e2",
                "Когда?",
                False,
                target,
                analysis,
                narrative,
                continuity,
                Event(),
                Mock(),
            )
    target["baseUrl"] = "https://example.org/v1"
    with pytest.raises(ValueError, match="127.0.0.1"):
        generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кто?",
            False,
            target,
            None,
            None,
            None,
            Event(),
            Mock(),
        )


# @verifies REQ-REV-003
@pytest.mark.parametrize("long_context", [False, True])
def test_unlinked_previous_phrase_in_epilogue(
    tmp_path: Path, long_context: bool
) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    speech["segments"] = [
        Segment(
            segmentId="s1", startMs=10, endMs=500, text="Мать и новорождённый дома."
        ),
        Segment(segmentId="s2", startMs=510, endMs=900, text="Им помогают соседи."),
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {"eventId": "e2", "text": "Соседи помогают семье.", "segmentIds": ["s2"]}
        ],
    )
    analysis = {
        "scenes": [
            {
                "title": "Ранее",
                "summary": "Семья в пути",
                "blocks": [{"eventIds": ["e1"]}],
            },
            {
                "title": "Эпилог",
                "summary": "Соседи помогают матери и ребёнку.",
                "blocks": [{"eventIds": ["e2"]}],
            },
        ]
    }
    correct = "Соседи помогают матери и ребёнку."
    wrong = "Соседи помогают родителям."
    prefix = "Описание предыстории. " * 500 if long_context else ""
    narrative = {
        "recap": [{"sceneIds": [2], "text": correct}],
        "threads": [
            {"sceneIds": [1], "title": "Дорога", "text": "Поездка."},
            {"sceneIds": [2], "title": "Семья", "text": prefix + wrong},
        ],
    }
    phase = {"status": "present", "text": "Поездка.", "sceneIds": [1], "segmentIds": []}
    continuity = {
        "histories": [],
        "arcs": [
            {
                "thread": 2,
                "setup": phase,
                "development": {
                    **phase,
                    "sceneIds": [2],
                    "status": "uncertain",
                    "text": "Кто помог?",
                },
                "outcome": {
                    **phase,
                    "sceneIds": [],
                    "segmentIds": ["s1"],
                    "status": "gap",
                    "text": "Кому помогают?",
                },
            }
        ],
    }
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _focus("addressee", "помогать"),
            _reply(
                status="confirmed",
                answer="Им — матери и новорождённому.",
                fact=correct,
                segmentIds=["s99"],
            ),
            _reply(
                status="confirmed",
                answer="Им — матери и новорождённому.",
                fact=correct,
                actor="Соседи",
                anchor="s2",
                action="помогать",
                addressee="Мать и новорождённый",
                segmentIds=["s1", "s2"],
            ),
            _reply(
                compare=True,
                status="conflict",
                claimKey="thread:2",
                distinct=["addressee"],
            ),
            _reply(parsed=True, action="помогать", addressee="Родители", anchor=wrong),
        ]
        result = generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кому помогают? Проверь вывод сюжетной линии."
            if long_context
            else "Кому помогают?",
            False,
            None,
            analysis,
            narrative,
            continuity,
            Event(),
            Mock(),
        )
        assert chat.call_count == 5
        system, user = chat.call_args_list[-2].args[0]["messages"]
        assert (
            len((system["content"] + user["content"]).encode()) + 512
            <= _Budget().available
        )
        data = json.loads(user["content"])
        assert (
            data["speech"] == "s1: Мать и новорождённый дома.\ns2: Им помогают соседи."
        )
        claims = data["claims"]
        thread = claims["thread:2"]
        assert "thread:1" not in claims and "Семья" in thread["label"]
        assert thread["text"].endswith(wrong)
        assert ("…" in thread["text"]) == long_context
        if long_context:
            assert list(claims) == ["thread:2"]
            assert (
                json.loads(chat.call_args_list[0].args[0]["messages"][1]["content"])[
                    "question"
                ]
                == "Кому помогают?"
            )
        else:
            assert claims["recap:1"]["text"] == correct
            assert claims["arc:2:development"]["text"] == "Кто помог?"
            assert claims["arc:2:outcome"]["text"] == "Кому помогают?"
            assert "arc:2:setup" not in claims
        assert "Сюжетная линия №2" in result["level"] and wrong in result["level"]
        assert result["correction"] == "Адресат: Мать и новорождённый"
        assert result["actor"] == "Соседи" and result["segmentIds"] == ["s1", "s2"]
        assert (result["startMs"], result["endMs"]) == (510, 900)


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("speaker", "addressee", "expected"),
    [("Сынок", "Мам", ("Сынок", "Мам", "Алла")), ("Сын", "Мать", ("", "", "Алла"))],
)
def test_same_primary_despite_contradictory_titles_and_recap(
    tmp_path: Path, speaker: str, addressee: str, expected: tuple[str, str, str]
) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    speech["segments"] = [
        Segment(segmentId="s1", startMs=0, endMs=400, text="Мам, кто тебе угрожал?"),
        Segment(segmentId="s2", startMs=450, endMs=950, text="Сынок, Алла грозилась."),
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e2",
                "text": "Сын спросил мать об угрозах.",
                "segmentIds": ["s1", "s2"],
            }
        ],
    )
    primary = _reply(
        status="confirmed",
        answer="В ответе на вопрос об угрозах названа Алла.",
        fact="Угрожала Алла.",
        speaker=speaker,
        addressee=addressee,
        actor="Алла",
        anchor="s2",
        action="угрожать",
        segmentIds=["s1", "s2"],
    )
    malformed = {"choices": [{"finish_reason": "stop", "message": {"content": "{"}}]}
    right, wrong = "Угрожала Алла.", "Угрожал отец Аллы."
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _focus("actor", "угрожать"),
            primary,
            _reply(compare=True, status="confirmed", claimKey="title:1"),
            _reply(parsed=True, action="угрожать", actor="Алла", anchor=right),
            _focus("actor", "угрожать"),
            malformed,
            primary,
            _reply(
                compare=True,
                status="conflict",
                claimKey="title:1",
                correction="Мать спрашивает сына об угрозах отца Аллы.",
            ),
            _reply(
                compare=True,
                status="conflict",
                claimKey="title:1",
                distinct=["actor"],
            ),
            _reply(parsed=True, action="угрожать", actor="Отец Аллы", anchor=wrong),
        ]
        answers = []
        for version in (right, wrong):
            scene = {
                "title": version,
                "summary": "Разговор",
                "blocks": [{"eventIds": ["e2"]}],
            }
            answers.append(
                generate_recheck(
                    project,
                    story,
                    speech,
                    "e2",
                    "Кто кого спрашивает и кто угрожал? Верен ли заголовок сцены?",
                    False,
                    None,
                    {"scenes": [scene]},
                    {"recap": [{"sceneIds": [1], "text": version}]},
                    None,
                    Event(),
                    Mock(),
                )
            )
        _, first, good, _, _, repeated, retry, reversed_roles, bad, _ = (
            chat.call_args_list
        )
        assert reversed_roles.args[0]["messages"][1] == bad.args[0]["messages"][1]
        assert "Ответ неверен" in bad.args[0]["messages"][0]["content"]
        assert first == repeated
        assert retry.args[0]["messages"][1] == first.args[0]["messages"][1]
        assert "отец Аллы" not in first.args[0]["messages"][1]["content"]
        a = json.loads(good.args[0]["messages"][1]["content"])
        b = json.loads(bad.args[0]["messages"][1]["content"])
        assert a["primary"] == b["primary"] and b["primary"]["actor"] == "Алла"
        assert list(a["claims"]) == list(b["claims"]) == ["title:1"]
        assert (
            a["claims"]["title:1"]["text"] == right
            and b["claims"]["title:1"]["text"] == wrong
        )
        assert "заголовок" not in first.args[0]["messages"][1]["content"]
        # Первый заголовок верно называет исполнителя, но не говорит, кто кого спросил.
        assert [r["status"] for r in answers] == ["uncertain", "conflict"]
        assert not answers[0]["correction"]
        assert answers[1]["level"] == f"Заголовок сцены №1: «{wrong}»"
        assert answers[1]["correction"] == "Исполнитель: Алла"
        for result in answers:
            assert (result["speaker"], result["addressee"], result["actor"]) == expected


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("check", "allowed", "rejected"),
    [
        ("Верно ли это в итоговом пересказе?", "recap:2", "event:e2"),
        ("Верно ли это в сюжетной линии?", "thread:1", "history:1:1"),
        ("Верно ли это в сюжетной линии №2?", "thread:2", "thread:1"),
        ("Верно ли это в сюжетной линии №2?", None, "thread:1"),
        ("Верно ли названа сцена?", "title:2", "event:e2"),
        ("Верен ли заголовок сцены №1?", "title:1", "title:2"),
        ("Верно ли названа сцена №9?", None, "title:2"),
        ("Верно ли описание сцены?", "summary:2", "summary:1"),
        ("Верно ли описание сцены №1?", "summary:1", "summary:2"),
        ("Верно ли описание сцены №9?", None, "summary:2"),
        ("Верно ли указано в событии?", "event:e2", "event:e1"),
        *[
            (
                "Не перепутаны ли роли в событии и пересказе?",
                ("event:e2", "recap:2"),
                key,
            )
            for key in ("event:e1", "title:2", "history:1:1", "thread:1")
        ],
        ("Сверь заголовок и описание сцены №1.", ("title:1", "summary:1"), "title:2"),
        (
            "Сверь заголовок сцены №1 и описание сцены №2.",
            ("title:1", "summary:2"),
            "summary:1",
        ),
        (
            "Сверь сюжетную линию №2 и заголовок сцены №1.",
            ("thread:2", "title:1"),
            "thread:1",
        ),
        (
            "Сверь сюжетную линию 2 и заголовок сцены 1",
            ("thread:2", "title:1"),
            "thread:1",
        ),
        ("Сверь заголовок сцены 1 и пересказ", ("recap:2", "title:1"), "title:2"),
        ("Проверь, в сюжетной линии 2 и более героев?", "thread:1", "thread:2"),
    ],
)
def test_explicit_level_excludes_competing_claims(
    tmp_path: Path, check: str, allowed: str | tuple[str, str] | None, rejected: str
) -> None:
    eligible = list(allowed) if isinstance(allowed, tuple) else [allowed]
    allowed = eligible[0]
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    speech["segments"] = [
        Segment(segmentId="s1", startMs=100, endMs=200, text="Письмо у меня."),
        Segment(segmentId="s2", startMs=300, endMs=400, text="Я отдам его завтра."),
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {"eventId": "e1", "text": "Получил письмо.", "segmentIds": ["s1"]},
            {
                "eventId": "e2",
                "text": "Отдал письмо."
                if allowed == "event:e2"
                else "Обещает отдать письмо.",
                "segmentIds": ["s2"],
            },
        ],
    )
    analysis = {
        "scenes": [
            {
                "title": "Письмо",
                "summary": "Письмо у героя.",
                "blocks": [{"eventIds": ["e1"]}],
            },
            {
                "title": "Письмо передано",
                "summary": "Передал письмо.",
                "blocks": [{"eventIds": ["e2"]}],
            },
        ]
    }
    narrative = {
        "recap": [
            {"sceneIds": [1], "text": "Письмо пришло."},
            {"sceneIds": [2], "text": "Письмо уже передано."},
        ],
        "threads": [{"sceneIds": [2], "title": "Письмо", "text": "Письмо передано."}],
    }
    if allowed == "thread:2":
        narrative["threads"].append(
            {"sceneIds": [2], "title": "Курьер", "text": "Доставил письмо."}
        )
    continuity = {
        "histories": [
            {
                "name": "Курьер",
                "warnings": [],
                "changes": [
                    {"scene": 2, "kind": "plan", "text": "Обещает передать письмо."}
                ],
            }
        ]
    }
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _focus("state"),
            _reply(
                status="confirmed",
                fact="Передача только обещана.",
                anchor="s2",
                action="передать",
                state="план",
                answer="Обещает отдать завтра.",
                priorEvidence=["s1"],
                segmentIds=["s2"],
            ),
            _reply(compare=True, status="confirmed", claimKey=rejected),
            _reply(
                compare=True, status="conflict", claimKey=allowed, distinct=["state"]
            ),
            _reply(
                parsed=True,
                action="передать",
                state="выполнено",
                anchor="письмо"
                if allowed in ("event:e2", "summary:2", "thread:2")
                else "Письмо",
            ),
        ]
        result = generate_recheck(
            project,
            story,
            speech,
            "e2",
            f"Что произошло в этом событии? {check}",
            False,
            None,
            analysis,
            narrative,
            continuity,
            Event(),
            Mock(),
        )
        initial = chat.call_args_list[1]
        assert (
            json.loads(initial.args[0]["messages"][1]["content"])["question"]
            == "Что произошло в этом событии?"
        )
        assert result["segmentIds"] == ["s1", "s2"]
        if allowed is None:
            assert chat.call_count == 2
            assert (
                result["status"] == "uncertain"
                and result["answer"] == "Обещает отдать завтра."
            )
            assert not result["level"] and not result["correction"]
            return
        match, retry = chat.call_args_list[2:4]
        for call in (match, retry):
            request = call.args[0]
            schema = request["response_format"]["json_schema"]["schema"]["properties"]
            assert schema["claimKey"]["enum"] == ["", *eligible]
            data = json.loads(request["messages"][1]["content"])
            assert list(data["claims"]) == eligible
            assert data["speech"] == "s1: Письмо у меня.\ns2: Я отдам его завтра."
        assert result["correction"] == "Состояние: план"
        assert data["claims"][allowed]["text"] in result["level"]


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("question", "key", "text"),
    [
        ("Верно ли описание сцены №5?", "summary:5", "Уже уехал."),
        ("Верен ли заголовок сцены №5?", "title:5", "Отъезд"),
        ("Верно ли это в сюжетной линии №2?", "thread:2", "Герой уехал."),
    ],
)
def test_numbered_source_outside_local_scenes(
    tmp_path: Path, question: str, key: str, text: str
) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    speech["segments"] = [
        Segment(
            segmentId=f"s{i}",
            startMs=i * 1000,
            endMs=i * 1000 + 500,
            text="Собираюсь уехать." if i == 2 else f"Фраза {i}.",
        )
        for i in range(1, 16)
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": f"e{i}",
                "text": f"Эпизод {i}.",
                "segmentIds": [f"s{i * 3}" if i > 2 else f"s{i}"],
            }
            for i in range(1, 6)
        ],
    )
    story["events"][-1]["frames"] = [{"frameId": "f375", "timeMs": 15000}]
    analysis = {
        "scenes": [
            {
                "title": "Отъезд" if i == 5 else f"Сцена {i}",
                "summary": "Уже уехал." if i == 5 else "Разговор.",
                "blocks": [{"eventIds": [f"e{i}"]}],
            }
            for i in range(1, 6)
        ]
    }
    narrative = {
        "recap": [],
        "threads": [
            {"title": "Планы", "text": "Обдумывает поездку.", "sceneIds": [2]},
            {"title": "Дорога", "text": "Герой уехал.", "sceneIds": [5]},
        ],
    }
    with (
        patch("backend.generation.recheck.connect") as connect,
        patch("backend.generation.recheck.extract") as extract,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _focus("state", "уехать"),
            _reply(
                status="confirmed",
                fact="Только планирует отъезд.",
                anchor="s2",
                action="уехать",
                state="план",
                answer="Пока только план.",
                segmentIds=["s2"],
            ),
            _reply(compare=True, status="conflict", claimKey=key, distinct=["state"]),
            _reply(parsed=True, action="уехать", state="выполнено", anchor=text),
        ]
        result = generate_recheck(
            project,
            story,
            speech,
            "e2",
            question,
            False,
            None,
            analysis,
            narrative,
            None,
            Event(),
            Mock(),
        )
        extract.assert_not_called()
        _, initial, match, _ = chat.call_args_list
        local = json.loads(initial.args[0]["messages"][1]["content"])
        data = json.loads(match.args[0]["messages"][1]["content"])
        assert data["sceneId"] == 2 and list(data["claims"]) == [key]
        assert data["claims"][key]["text"] == text
        assert data["speech"] == local["speech"] and "s15:" not in data["speech"]
        assert data["targetRange"] == {"first": "s2", "last": "s2"}
        assert result["sceneIds"] == [5] and result["eventIds"] == ["e2"]
        assert (result["startMs"], result["endMs"]) == (2000, 2500)
        assert result["status"] == "conflict" and text in result["level"]


# @verifies REQ-REV-002
def test_document_heading_resolution_at_64k(tmp_path: Path) -> None:
    film = tmp_path / "Бланк.mkv"
    page = np.full((720, 1280, 3), 255, dtype=np.uint8)
    cv2.putText(page, "REPORT", (560, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    ffmpeg(
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x720",
        "-framerate",
        "25",
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        str(film),
        data=page.tobytes() * 8,
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e2",
                "text": "Виден документ.",
                "segmentIds": [],
                "frames": [{"frameId": "f4", "timeMs": 160}],
            }
        ],
    )
    for context, side in ((32768, 512), (65536, 1024), (131072, 1024)):
        target = Target(
            baseUrl="http://127.0.0.1:8080/v1",
            model="test",
            context=context,
            reasoning="off",
        )
        with patch("backend.generation.recheck.connect") as connect:
            chat = connect.return_value.__enter__.return_value.chat
            chat.side_effect = [
                _focus(),
                _reply(frameIds=["f4"]),
                _reply(compare=True, segmentIds=[]),
            ]
            result = generate_recheck(
                project,
                story,
                _speech(),
                "e2",
                "Что за документ?",
                True,
                target,
                None,
                None,
                None,
                Event(),
                Mock(),
            )
            request = chat.call_args_list[1].args[0]
            system, user = request["messages"]
            assert "сначала прочти заголовок" in system["content"]
            assert "если их явно не спросили" in system["content"]
            assert "не читается" in system["content"]
            parts = user["content"]
            sources = json.loads(parts[0]["text"])
            index = next(
                i for i, f in enumerate(sources["frames"]) if f["frameId"] == "f4"
            )
            png = b64decode(parts[2 + 2 * index]["image_url"]["url"].split(",")[1])
            image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            assert image is not None and image.shape[1] == side
            # Проверяем растр заголовка в реальном PNG запроса, не результат OCR заглушки.
            ref = cv2.resize(page, (side, image.shape[0]), interpolation=cv2.INTER_AREA)
            crop = np.s_[
                image.shape[0] // 2 - 24 : image.shape[0] // 2 + 4,
                side // 2 - 80 : side // 2 + 80,
            ]
            assert image[crop].min() < 80
            assert (
                cv2.matchTemplate(image[crop], ref[crop], cv2.TM_CCOEFF_NORMED)[0, 0]
                > 0.95
            )
            assert result["status"] == "uncertain" and not result["correction"]
