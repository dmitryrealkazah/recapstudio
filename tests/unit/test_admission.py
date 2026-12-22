import subprocess
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from backend.cache import cache_size
from backend.cache.files import Files
from backend.project import Draft, create_project
from backend.project.admission import admit


# @verifies REQ-RUN-005
@pytest.mark.parametrize("stage", ["first_metadata", "packets", "last_metadata"])
def test_stop_during_ffprobe(tmp_path: Path, stage: str) -> None:
    path = tmp_path / "test.mkv"
    path.touch()
    project = create_project(tmp_path, Draft("Тест", 2, path))
    stop = Event()
    metadata = (
        b'{"streams":[{"index":0,"time_base":"1/1000","start_pts":0,'
        b'"duration_ts":80,"avg_frame_rate":"25","r_frame_rate":"25",'
        b'"codec_name":"h264","pix_fmt":"yuv420p","width":64,"height":64}]}'
    )
    packets = b'{"packets":[{"pts":0},{"pts":40}],"streams":[{"nb_read_packets":2}]}'
    replies = {
        "first_metadata": [],
        "packets": [metadata],
        "last_metadata": [metadata, packets],
    }[stage]

    def timeout(*, timeout: float | None = None) -> tuple[bytes, bytes]:
        if timeout is None:
            return b"", b""
        if replies:
            return replies.pop(0), b""
        stop.set()
        raise subprocess.TimeoutExpired("ffprobe", timeout)

    with (
        patch.object(subprocess, "Popen") as start,
        patch.object(subprocess, "run", side_effect=AssertionError),
    ):
        proc = start.return_value.__enter__.return_value
        proc.returncode = 0
        proc.communicate.side_effect = timeout
        with pytest.raises(InterruptedError):
            admit(project, stop)
        assert ("-count_packets" in start.call_args.args[0]) == (stage == "packets")
        proc.kill.assert_called_once()
        proc.communicate.assert_called_with()
    assert cache_size(project).size_bytes == 0


# @verifies REQ-CACHE-007
def test_cancel_before_commit(tmp_path: Path) -> None:
    project = create_project(tmp_path, Draft("Тест", 2))
    files = Files(project)
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        files.put("pts-" + "0" * 64, b"[0,40]", stop=stop)
    assert not list(files.root.iterdir())
    with pytest.raises(InterruptedError):
        admit(project, stop)
    with pytest.raises(ValueError, match="MKV"):
        admit(project, Event())
