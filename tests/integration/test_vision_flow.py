import base64
import json
import struct
import zlib
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from unittest.mock import Mock

import pytest

from backend.contracts import (
    AnalysisSettings,
    Candidate,
    Frames,
    Image,
    ModelVersion,
    PromptLine,
    QwenInput,
    Runtime,
    Selection,
    Sequence,
    Source,
    Weights,
)
from backend.inference import batches
from backend.inference.server import Cancelled, ContextOverflow, Server, ServerError
from backend.vision import SPEC, evaluate
from backend.vision.protocol import Json


def _png(color: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 512, 288, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + bytes([color]) * 512) * 288))
        + chunk(b"IEND", b"")
    )


PNG = {str(i): _png(i) for i in (0, 4, 9, 10, 19)}
MODEL = ModelVersion("synthetic", "1")
WEIGHTS = Weights("fake", 1, "a" * 64)


def _candidate(index: int, frames: list[int]) -> Candidate:
    return Candidate(
        f"c{index}",
        f"s{index}",
        Frames(index * 10, index * 10 + 10),
        tuple(Image(str(i), i, sha256(PNG[str(i)]).hexdigest()) for i in frames),
    )


QUERY = QwenInput(
    Source("film", 1, 1, 0, "h264", 512, 288, Fraction(1, 25), 0, 20, Fraction(25)),
    PromptLine("Анна оглянулась.", 300),
    PromptLine("Она входит.", 0),
    PromptLine("Темно.", 700),
    (_candidate(0, [0, 4, 9]), _candidate(1, [10, 19])),
    Runtime(MODEL, WEIGHTS, WEIGHTS, "test"),
    AnalysisSettings(MODEL, 512, "dense", 3, 12, 8192, 1536, 0.0, 1.0, 42),
    SPEC.batching_version,
    SPEC.batching_parameters,
    SPEC.instruction,
    SPEC.response_schema_json,
)


def _reply(text: str, reason: str = "stop") -> Json:
    return {"choices": [{"finish_reason": reason, "message": {"content": text}}]}


def _match(key: str, role: str = "reaction") -> Json:
    return _reply(
        json.dumps(
            {
                "matches": [
                    {
                        "id": key,
                        "role": role,
                        "identity": "uncertain",
                        "from": key + "_1",
                        "to": key + "_2",
                        "evidence": "Взгляд в сторону двери",
                    }
                ]
            }
        )
    )


def _order(*ids: str) -> Json:
    return _reply(
        json.dumps({"sequences": [{"ids": ids, "reason": "Причина реакции"}]})
    )


# @verifies REQ-SEL-002
# @verifies REQ-RUN-001
def test_local_images_and_empty_selection() -> None:
    server = Mock(spec=Server)
    server.chat.return_value = _reply('{"matches":[]}')
    assert evaluate(server, QUERY, PNG) == Selection((), ())
    server.chat.assert_called_once()
    body = server.chat.call_args.args[0]
    parts = body["messages"][0]["content"]
    assert parts[0]["text"] == batches.visual_prompt(QUERY)
    assert "target целиком" in parts[0]["text"]
    assert [part["text"] for part in parts[1::2]] == [
        f"\nПлан {cid}, кадр {cid}_{n}:\n"
        for cid, count in (("c0", 3), ("c1", 2))
        for n in range(1, count + 1)
    ]
    assert [part["image_url"]["url"] for part in parts[2::2]] == [
        "data:image/png;base64," + base64.b64encode(data).decode()
        for data in PNG.values()
    ]
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] and schema["schema"]["required"] == ["matches"]


# @verifies REQ-SEL-006
# @verifies REQ-SEL-007
def test_context_and_uncertain_identity() -> None:
    server = Mock(spec=Server)
    server.chat.return_value = _match("c0")
    result = evaluate(server, QUERY, PNG)
    text = server.chat.call_args.args[0]["messages"][0]["content"][0]["text"]
    assert json.loads(text.removeprefix(SPEC.instruction)) == {
        "previous": {"text": "Она входит.", "anchor_ms": 0},
        "target": {"text": "Анна оглянулась.", "anchor_ms": 300},
        "following": {"text": "Темно.", "anchor_ms": 700},
    }
    assert (
        "Предпочти supported" in text
        and "Исключи" in text
        and "заведомо другого героя" in text
    )
    assert result.matches[0].identity == "uncertain"


# @verifies REQ-SEL-005
# @verifies REQ-EDIT-009
def test_overlap_comparison_retries_only_repeated_shot() -> None:
    query = replace(QUERY, settings=replace(QUERY.settings, max_images_per_request=2))
    server = Mock(spec=Server)
    server.chat.side_effect = [
        _match("c0_p0"),
        _match("c0_p1"),
        _match("c1", "context"),
        _order("c0_p1", "c0_p0"),
        _order("c1", "c0_p0"),
    ]
    counter = Mock()
    result = evaluate(server, query, PNG, on_request=counter)
    assert counter.call_count == server.chat.call_count == 5
    assert [(m.role, m.core) for m in result.matches] == [
        ("reaction", Frames(0, 5)),
        ("reaction", Frames(4, 10)),
        ("context", Frames(10, 20)),
    ]
    assert result.sequences == (Sequence(("c1", "c0_p0"), "Причина реакции"),)
    first, retry = [c.args[0] for c in server.chat.call_args_list[-2:]]
    assert first["response_format"] == retry["response_format"]
    assert first["response_format"]["json_schema"]["schema"]["required"] == [
        "sequences"
    ]
    original = first["messages"][0]["content"]
    assert len(original) == 1
    assert "повторять план" in retry["messages"][0]["content"][0]["text"].removeprefix(
        original[0]["text"]
    )


# @verifies REQ-SEL-008
# @verifies REQ-SEL-003
def test_wrong_group_then_correction() -> None:
    server = Mock(spec=Server)
    server.chat.side_effect = [_match("c0"), _match("c0"), _reply('{"matches":[]}')]
    query = replace(QUERY, settings=replace(QUERY.settings, max_images_per_request=3))
    result = evaluate(server, query, PNG)
    assert [m.candidate_id for m in result.matches] == ["c0"]
    _, first, retry = [
        c.args[0]["messages"][0]["content"] for c in server.chat.call_args_list
    ]
    assert first[1:] == retry[1:]
    feedback = retry[0]["text"].removeprefix(first[0]["text"])
    assert "Неизвестный id" in feedback and "c1" in feedback
    assert len(feedback.encode()) <= batches.FEEDBACK_BYTES


# @verifies REQ-SEL-008
# @verifies REQ-RUN-003
def test_second_invalid_answer_is_error_not_empty() -> None:
    server = Mock(spec=Server)
    server.chat.side_effect = [_reply("{"), _match("other")]
    with pytest.raises(ServerError, match="Неизвестный id"):
        evaluate(server, QUERY, PNG)
    assert server.chat.call_count == 2
    assert (
        "корректный JSON"
        in server.chat.call_args.args[0]["messages"][0]["content"][0]["text"]
    )


# @verifies REQ-RUN-003
@pytest.mark.parametrize(
    "error", [Cancelled("stop"), ServerError("transport"), ContextOverflow("context")]
)
def test_no_retry_server_failure(error: ServerError) -> None:
    server = Mock(spec=Server)
    server.chat.side_effect = error
    counter = Mock()
    with pytest.raises(type(error)) as raised:
        evaluate(server, QUERY, PNG, on_request=counter)
    assert raised.value is error and counter.call_count == server.chat.call_count == 1


# @verifies REQ-RUN-003
def test_generation_limit_even_with_valid_json() -> None:
    server = Mock(spec=Server)
    server.chat.return_value = _reply('{"matches":[]}', "length")
    with pytest.raises(ContextOverflow, match="резерв"):
        evaluate(server, QUERY, PNG)
    server.chat.assert_called_once()
