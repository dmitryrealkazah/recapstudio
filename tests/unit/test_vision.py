import json
from unittest.mock import Mock

import pytest

from backend.contracts import Candidate, Frames, Image, Sequence
from backend.inference import batches
from backend.inference.server import Server
from backend.vision import SPEC, _request
from backend.vision.protocol import matches, sequence_schema, sequences

CANDIDATE = Candidate(
    "c0",
    "s0",
    Frames(10, 101),
    tuple(Image(str(i), i, "a" * 64) for i in range(10, 101, 10)),
)
MATCH = {
    "id": "c0",
    "from": "c0_2",
    "to": "c0_10",
    "role": "direct",
    "identity": "supported",
    "evidence": "Анна открывает дверь.",
}


# @verifies REQ-SEL-005
@pytest.mark.parametrize("role", ["reaction", "context"])
def test_independent_alternatives(role: str) -> None:
    text = json.dumps({"matches": [MATCH | {"role": role, "to": "c0_2"}]})
    result = matches(text, (CANDIDATE,))
    assert result.matches[0].role == role
    assert result.matches[0].core == Frames(20, 21)
    assert "только по месту или времени" in SPEC.instruction


# @verifies REQ-SEL-006
def test_identity_instruction_in_cache_key() -> None:
    assert "Соседи лишь поясняют имена и местоимения" in SPEC.instruction
    assert "личность подтверждена видимыми признаками" in SPEC.instruction
    assert "имя не доказательство" in SPEC.instruction
    assert SPEC.batching_version == batches.VERSION


# @verifies REQ-SEL-008
def test_comparison_unknown_id_feedback_within_budget() -> None:
    accepted = {f"c{i}": f"s{i}" for i in range(120)}
    server = Mock(spec=Server)
    server.chat.side_effect = [
        {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
        for text in (
            '{"sequences":[{"ids":["c0","other"],"reason":"смена действия"}]}',
            '{"sequences":[]}',
        )
    ]
    assert (
        _request(
            server,
            lambda: None,
            "Сравни",
            [],
            sequence_schema(list(accepted)),
            lambda text: sequences(text, accepted),
        )
        == ()
    )
    assert server.chat.call_count == 2
    text = server.chat.call_args.args[0]["messages"][0]["content"][0]["text"]
    assert "ids: допустимы только c0" in text
    assert len(text.removeprefix("Сравни").encode()) <= batches.FEEDBACK_BYTES


# @verifies REQ-SEL-003
def test_numeric_frame_order_and_inclusive_end() -> None:
    result = matches(json.dumps({"matches": [MATCH]}), (CANDIDATE,))
    assert result.matches[0].core == Frames(20, 101)


# @verifies REQ-SEL-003
@pytest.mark.parametrize(
    "text",
    [
        '{"matches":[],"matches":[]}',
        '{"matches":[],"sequences":[]}',
        '{"matches":null}',
        json.dumps({"matches": [MATCH, MATCH]}),
        *(
            json.dumps({"matches": [MATCH | invalid]})
            for invalid in (
                {"id": "other"},
                {"from": "c1_1"},
                {"to": "c0_1"},
                {"from": "c0_0"},
                {"role": "background"},
                {"identity": "wrong"},
                {"evidence": " "},
                {"evidence": "\ud800"},
                {"to": 100},
                {"score": 1},
            )
        ),
    ],
)
def test_invalid_match(text: str) -> None:
    with pytest.raises(ValueError):
        matches(text, (CANDIDATE,))


# @verifies REQ-EDIT-009
def test_sequence_order() -> None:
    text = '{"sequences":[{"ids":["b","a"],"reason":"сначала взгляд"}]}'
    assert sequences(text, {"a": "1", "b": "2"}) == (
        Sequence(("b", "a"), "сначала взгляд"),
    )


# @verifies REQ-SEL-003
@pytest.mark.parametrize(
    "ids", [["a"], ["a", "a"], ["a", "a2"], ["a", "x"], ["a", {}], "ab"]
)
def test_invalid_links(ids: object) -> None:
    text = json.dumps({"sequences": [{"ids": ids, "reason": "смена действия"}]})
    with pytest.raises(ValueError):
        sequences(text, {"a": "1", "a2": "1", "b": "2"})
