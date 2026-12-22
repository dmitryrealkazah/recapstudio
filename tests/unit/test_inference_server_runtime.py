from io import BytesIO
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts import AnalysisSettings
from backend.inference.server import (
    Cancelled,
    ContextOverflow,
    OutOfVRAM,
    Server,
    ServerError,
    _reply,
    runtime,
)


# @verifies REQ-MDL-006
def test_gpu_cannot_be_confirmed_by_last_line_alone() -> None:
    log = runtime.Diagnostics()
    log.read(
        BytesIO(
            b"offloaded 37/37 layers to GPU\n"
            b"mtmd_backends: using CUDA0 backend\n"
            b"CPU KV buffer size = 1.00 MiB\n"
            b"CUDA0 KV buffer size = 576.00 MiB\n"
        )
    )
    with pytest.raises(ServerError, match="CUDA0"):
        log.check_gpu()


# @verifies REQ-MDL-007
def test_exit_stops_and_waits_for_child_on_consumer_failure() -> None:
    process = Mock(stdout=BytesIO())
    process.poll.return_value = None
    with (
        patch.object(runtime, "command", return_value=["server"]),
        patch.object(runtime, "launch", return_value=process),
        patch.object(Server, "_ready"),
        patch.object(Server, "_request", return_value={}),
        pytest.raises(ValueError, match="consumer"),
        Server(
            Mock(
                spec=AnalysisSettings, temperature=0, top_p=1, seed=1, reply_tokens=128
            ),
            Event(),
        ) as server,
    ):
        server.chat({"messages": []})
        raise ValueError("consumer")
    process.kill.assert_called_once_with()
    process.wait.assert_called_once_with()
    with pytest.raises(Cancelled):
        server.chat({"messages": []})


# @verifies REQ-MDL-008
def test_allocation_error_is_not_context_overflow() -> None:
    with pytest.raises(OutOfVRAM, match="модель"):
        _reply(500, b'{"error":"CUDA_ERROR_OUT_OF_MEMORY"}', "/v1/chat/completions")
    with pytest.raises(ContextOverflow):
        _reply(
            400,
            b'{"error":{"type":"exceed_context_size_error"}}',
            "/v1/chat/completions",
        )


# @verifies REQ-RUN-003
def test_echo_is_not_an_allocation_failure() -> None:
    log = runtime.Diagnostics()
    log.read(
        BytesIO(
            b"CUDA out of memory\n"
            b"0.04.307.123 I slot prompt: CUDA out of memory\n"
            b"0.04.307.124 E request failed: CUDA_ERROR_OUT_OF_MEMORY\n"
        )
    )
    assert not log.oom.is_set()
    with pytest.raises(ServerError, match="HTTP 500"):
        _reply(
            500,
            b'{"error":{"message":"invalid input: CUDA out of memory",'
            b'"messages":[{"content":"CUDA_ERROR_OUT_OF_MEMORY"}]}}',
            "/v1/chat/completions",
        )
    with pytest.raises(OutOfVRAM):
        _reply(
            500,
            b'{"error":{"type":"CUDA_ERROR_OUT_OF_MEMORY"}}',
            "/v1/chat/completions",
        )
