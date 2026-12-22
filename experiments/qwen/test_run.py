import base64
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from experiments.llama import probe
from experiments.qwen import protocol, run

MATCH = {
    "id": "A",
    "role": "reaction",
    "identity": "uncertain",
    "from": "A2",
    "to": "A3",
    "evidence": "Женщина оглянулась, виден только профиль.",
}
EMPTY = '{"matches":[]}'


def example() -> probe.Json:
    return {
        "id": "secret-case",
        "text": "Анна замечает слежку.",
        "before": "previous",
        "after": "next",
        "shots": [
            {"id": key, "frames": list(range(i, i + 3))}
            for key, i in zip("ABC", (0, 3, 6), strict=True)
        ],
    }


def response(text: str, reason: str = "stop") -> tuple[int, probe.Json]:
    return 200, {
        "choices": [{"message": {"content": text}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 600, "completion_tokens": 20},
    }


def lines(file: Path) -> list[probe.Json]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    "change",
    [
        {"id": "C"},
        {"from": "B1"},
        {"to": "A4"},
        {"to": "A1"},
        {"role": "background"},
        {"identity": "wrong"},
        {"evidence": " "},
        {"other": True},
    ],
)
def test_invalid_match(change: probe.Json) -> None:
    with pytest.raises(ValueError):
        protocol.parse(json.dumps({"matches": [MATCH | change]}), ["A", "B"])


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        '{"matches":[],"matches":[]}',
        '{"matches":[],"sequences":[]}',
        json.dumps({"matches": [MATCH, MATCH]}),
        '{"matches":[null]}',
    ],
)
def test_invalid_json_or_structure(text: str) -> None:
    with pytest.raises(ValueError):
        protocol.parse(text, ["A"])


def test_no_answer_key_or_ambiguous_frames(tmp_path: Path) -> None:
    file = tmp_path / "input.json"
    row = example()
    for bad in [
        row | {"answer": "A"},
        row | {"shots": [row["shots"][0] | {"gold": True}]},
        *[
            row | {"shots": [{"id": "A", "frames": f}]}
            for f in ([1, 2], [1, 1, 2], [2, 1, 3], [-1, 0, 1], [True, 2, 3])
        ],
    ]:
        file.write_text(json.dumps({"cases": [bad]}))
        with pytest.raises(ValueError):
            protocol.cases(file)


@pytest.fixture
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    rows = [example(), example() | {"id": "002", "shots": example()["shots"][:1]}]
    source = tmp_path / "input.json"
    source.write_text(json.dumps({"cases": rows}))
    (tmp_path / "gold.json").write_text("SECRET-ANSWER")
    for n in range(9):
        (tmp_path / f"{n}.png").write_bytes(
            base64.b64decode(probe.png(bytes([n, 0, 0])).split(",")[1])
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "4b",
            str(tmp_path),
            str(tmp_path / "out"),
            "--no-neighbors",
            "--batch",
            "6",
        ],
    )
    monkeypatch.setenv("RECAP_LLAMA_SERVER", str(source))
    bundle = probe.PAIRS["4b"]
    folder = tmp_path / bundle.model.revision
    paths = (folder / bundle.language.filename, folder / bundle.mmproj.filename)
    monkeypatch.setattr(run, "verified_paths", Mock(return_value=paths))
    monkeypatch.setattr(probe, "ready", Mock(return_value=123))
    send = Mock()
    monkeypatch.setattr(probe, "request", send)
    process = Mock(pid=42)
    process.poll.return_value = None
    process.wait.return_value = 1
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    return send, process


def test_context_and_reserve(tmp_path: Path, offline: tuple[Mock, Mock]) -> None:
    row = example()
    _, detail = protocol.packet(tmp_path, row, row["shots"], True, "")
    assert row["text"] in detail["prompt"].split("\nКонтекст:")[0]
    assert detail["prompt"].endswith('{"before": "previous", "after": "next"}')
    status, reply = response(EMPTY)
    stats = {"prompt_tokens": 0, "completion_tokens": 0}
    reply["usage"]["prompt_tokens"] = 8192 - 1536
    assert run.answer(status, reply, ["A"], stats) == []
    reply["usage"]["prompt_tokens"] += 1
    with pytest.raises(run.CaseError, match="контекст"):
        run.answer(status, reply, ["A"], stats)


def test_blind_groups_and_retry(tmp_path: Path, offline: tuple[Mock, Mock]) -> None:
    send, process = offline
    send.side_effect = [
        response(json.dumps({"matches": [MATCH]})),
        response("{"),
        response(EMPTY),
        response(EMPTY),
    ]
    with patch.object(subprocess, "Popen", return_value=process) as launch:
        run.main()
    command = launch.call_args.args[0]
    assert "--offline" in command and "CUDA0" in command and "127.0.0.1" in command
    assert command[-3:] == ["--no-cache-prompt", "--cache-ram", "0"]
    process.terminate.assert_called_once()
    out = tmp_path / "out"
    results = lines(out / "results.jsonl")
    assert [r["matches"] for r in results] == [[MATCH], []]
    trace = lines(out / "requests.jsonl")
    assert [r["shots"] for r in trace] == [["A", "B"], ["C"], ["C"], ["A"]]
    assert trace[1]["reply"]["choices"][0]["message"]["content"] == "{"
    assert trace[1]["error"] in trace[2]["prompt"]
    assert trace[1]["images"] == trace[2]["images"]
    assert "base64" not in json.dumps(trace)
    for call, record in zip(send.call_args_list, trace, strict=True):
        body = call.args[3]
        assert body["temperature"] == 0 and body["max_tokens"] == 1536
        assert not any(
            word in json.dumps(body)
            for word in ("SECRET-ANSWER", "secret-case", "previous", "next")
        )
        content = body["messages"][0]["content"]
        keys = list(record["images"])
        assert [x["text"].strip() for x in content[1::2]] == [
            f"План {k[0]}, кадр {k}:" for k in keys
        ]
        assert [x["image_url"]["url"] for x in content[2::2]] == [
            probe.png(bytes([v["frame"], 0, 0])) for v in record["images"].values()
        ]
        schema = body["response_format"]["json_schema"]["schema"]
        props = schema["properties"]["matches"]["items"]["properties"]
        assert props["id"]["enum"] == record["shots"] and props["to"]["enum"] == keys
    assert lines(out / "summary.json")[0]["prompt_tokens"] == 2400
    with pytest.raises(FileExistsError):
        run.main()


@pytest.mark.parametrize("key", ["id", "text", "before", "after"])
def test_invalid_input_unicode(tmp_path: Path, key: str) -> None:
    source = tmp_path / "input.json"
    source.write_text(json.dumps({"cases": [example() | {key: "\ud800"}]}))
    with pytest.raises(protocol.InvalidData, match=key):
        protocol.cases(source)


def test_invalid_unicode_retry_and_continue(
    tmp_path: Path, offline: tuple[Mock, Mock]
) -> None:
    send, _ = offline
    bad = {"matches": [MATCH | {"evidence": "\ud800"}]}
    texts = [json.dumps(bad), json.dumps(bad, ensure_ascii=False)]
    send.side_effect = [response(text) for text in [*texts, EMPTY]]
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 1
    first, second = lines(tmp_path / "out/results.jsonl")
    assert "evidence" in first["error"] and "matches" not in first
    assert second["id"] == "002" and second["matches"] == []
    trace = lines(tmp_path / "out/requests.jsonl")
    assert [r["attempt"] for r in trace] == [1, 2, 1]
    assert [r["reply"]["choices"][0]["message"]["content"] for r in trace] == [
        *texts,
        EMPTY,
    ]


@pytest.mark.parametrize(
    "errors",
    [
        [response(json.dumps({"matches": [MATCH]})), response("bad")],
        [response(EMPTY, "length")],
        [(400, {"error": {"type": "exceed_context_size_error"}})],
    ],
)
def test_partial_is_not_empty(
    tmp_path: Path, offline: tuple[Mock, Mock], errors: list[tuple[int, probe.Json]]
) -> None:
    send, _ = offline
    send.side_effect = [
        response(json.dumps({"matches": [MATCH]})),
        *errors,
        response(EMPTY),
    ]
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 1
    first, second = lines(tmp_path / "out/results.jsonl")
    assert "error" in first and "matches" not in first
    assert second["matches"] == []
    assert lines(tmp_path / "out/summary.json")[0]["failures"] == 1


@pytest.mark.parametrize(
    "failure", [TimeoutError(), KeyboardInterrupt(), (500, {"error": "CUDA"})]
)
def test_fatal_stops_server(
    tmp_path: Path, offline: tuple[Mock, Mock], failure: object
) -> None:
    send, process = offline
    send.side_effect = [failure]
    with pytest.raises((TimeoutError, KeyboardInterrupt, RuntimeError)):
        run.main()
    send.assert_called_once()
    process.terminate.assert_called_once()
    process.wait.assert_called_once()
    assert not lines(tmp_path / "out/results.jsonl")
    assert "fatal" in lines(tmp_path / "out/summary.json")[0]
