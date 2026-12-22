import base64
import json
import subprocess
import zlib
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from experiments.llama import probe


def reply(text: str, reason: str = "stop") -> probe.Json:
    return {
        "choices": [{"finish_reason": reason, "message": {"content": text}}],
        "usage": {"prompt_tokens": 330, "completion_tokens": 15},
    }


def test_swap_changes_pixels_not_labels_or_schema() -> None:
    original, expected = probe.vision(False)
    swapped, reversed_ids = probe.vision(True)
    assert expected == {"red": "K7", "blue": "M2"}
    assert reversed_ids == {"red": "M2", "blue": "K7"}
    for body, colors in [
        (original, ["ff0000", "0000ff"]),
        (swapped, ["0000ff", "ff0000"]),
    ]:
        content = body["messages"][0]["content"]
        assert [x["text"].strip() for x in content[1::2]] == ["ID: K7", "ID: M2"]
        for item, color in zip(content[2::2], colors, strict=True):
            png = base64.b64decode(item["image_url"]["url"].split(",")[1])
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
            raw = zlib.decompress(png[png.index(b"IDAT") + 4 :])
            assert raw == (b"\0" + bytes.fromhex(color) * 512) * 288
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["properties"] == {
            "red": {"type": "string"},
            "blue": {"type": "string"},
        }
        assert "K7" not in json.dumps(schema) and "M2" not in json.dumps(schema)
    correct = reply(json.dumps(expected))
    probe.check_reply(200, correct, expected)
    with pytest.raises(ValueError):
        probe.check_reply(200, correct, reversed_ids)


def test_schema_control_and_context_boundary() -> None:
    process = Mock()
    process.poll.return_value = None
    error = {
        "error": {
            "type": "exceed_context_size_error",
            "n_ctx": 8192,
            "n_prompt_tokens": 8193,
        }
    }
    with patch.object(probe, "request") as send:
        send.side_effect = [
            (200, reply("PLAIN")),
            (200, reply('{"marker":"S06"}')),
            (200, reply('{"red":"K7","blue":"M2"}')),
            (200, reply('{"red":"M2","blue":"K7"}')),
            (400, error),
        ]
        probe.probe(process, 1234, "test")
        plain, constrained, _, _, overflow = [
            call.args[3] for call in send.call_args_list
        ]
        assert "S06" not in json.dumps(plain)
        assert constrained.pop("response_format")["type"] == "json_schema"
        assert constrained == plain
        assert overflow["messages"][0]["content"] == " x" * 8193
    with pytest.raises(ValueError):
        probe.check_reply(200, reply("PLAIN"), {"marker": "S06"})
    with pytest.raises(ValueError):
        probe.check_reply(200, reply("PLAIN", "length"), "PLAIN")
    with pytest.raises(ValueError):
        probe.check_reply(
            200,
            {
                **reply("PLAIN"),
                "usage": {"prompt_tokens": 8192, "completion_tokens": 1},
            },
            "PLAIN",
        )
    for status, body in [
        (200, reply("truncated")),
        (400, {"error": {"type": "invalid_request_error"}}),
        (500, error),
    ]:
        with pytest.raises(ValueError):
            probe.check_overflow(status, body)


def test_pair_guard_and_local_flags() -> None:
    for pair, other in [("4b", "8b"), ("8b", "4b")]:
        bundle = probe.PAIRS[pair]
        assert pair.upper() in bundle.language.filename
        root = Path(bundle.model.revision)
        language = root / bundle.language.filename
        exe = Path("server.exe")
        with pytest.raises(ValueError, match="Несовместимая"):
            probe.command(
                exe, bundle, language, root / probe.PAIRS[other].mmproj.filename, "test"
            )
        args = probe.command(
            exe, bundle, language, root / bundle.mmproj.filename, "test"
        )
        assert args[args.index("--host") + 1] == "127.0.0.1"
        assert args[args.index("--port") + 1] == "0"
        assert {
            "--offline",
            "--no-ui",
            "--no-context-shift",
            "--mmproj-offload",
        } <= set(args)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_wrong_server_stops_before_chat(tmp_path: Path, host: str) -> None:
    log = tmp_path / "server.log"
    with (
        patch.object(subprocess, "Popen") as start,
        patch.object(probe, "request") as send,
    ):
        process = start.return_value
        process.poll.return_value = None
        process.pid = 42
        process.wait.side_effect = [subprocess.TimeoutExpired("server", 10), 1]

        def listen() -> None:
            log.write_text(f"listening on http://{host}:23456\n")

        process.poll.side_effect = listen
        send.side_effect = [(200, {"status": "ok"}), (200, {"data": [{"id": "other"}]})]
        with pytest.raises(RuntimeError, match="экземпляр"):
            probe.run(["server"], log, "own")
        assert [call.args[1:] for call in send.call_args_list] == [
            (23456, "/health"),
            (23456, "/v1/models"),
        ]
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        assert process.wait.call_count == 2
