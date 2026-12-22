from collections.abc import Iterator
from tempfile import TemporaryFile
from typing import IO
from unittest.mock import Mock, patch

import pytest

from backend.contracts import Frames
from backend.project import AdmittedVideo
from backend.shots import _detect, _images


# @verifies REQ-RUN-005
@pytest.mark.parametrize("images", [False, True])
def test_stop_closes_decoder_with_retained_traceback(images: bool) -> None:
    video = Mock(spec=AdmittedVideo)
    video.pts = range(500)
    streams: list[IO[bytes]] = []
    consumed: list[int] = []

    def frames() -> Iterator[tuple[int, bytes]]:
        with TemporaryFile() as stream:
            streams.append(stream)
            for i in video.pts:
                consumed.append(i)
                yield i, b"\x00\x00\x00"

    stop = InterruptedError("Остановить")
    checkpoint = Mock(side_effect=[None, None, stop])
    with (
        patch("backend.shots.decode", return_value=frames()) as decode,
        pytest.raises(InterruptedError) as caught,
    ):
        if images:
            list(_images(video, list(video.pts), 64, checkpoint))
        else:
            _detect(video, Frames(0, 500), checkpoint)
    assert caught.value is stop and stop.__traceback__ is not None
    assert streams[0].closed
    assert consumed == [0, 1, 2]
    assert decode.call_args.kwargs["checkpoint"] is checkpoint
