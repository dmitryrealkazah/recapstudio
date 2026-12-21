import os
import sys
import wave
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from backend.audio import RecordingError, prepare_voice
from backend.contracts import Phrase, VoiceInterval


# @verifies REQ-AUD-003
# @verifies REQ-EDIT-001
def test_count_pcm_in_input_order(tmp_path: Path) -> None:
    phrases = [
        Phrase("B", 2, "Сначала", 3000, tmp_path / "B.wav"),
        Phrase("A", 3, "Затем", 100, tmp_path / "A.mp3"),
    ]
    chunks = [b"\x11\x00\x00\x00", b"\x22\x00" * 3]
    with patch("backend.audio._decode", side_effect=chunks) as decode:
        voice = prepare_voice(phrases, tmp_path / "result.wav")
    assert [call.args[0] for call in decode.call_args_list] == phrases
    assert voice.intervals == (VoiceInterval("B", 0, 2), VoiceInterval("A", 2, 5))
    with wave.open(str(voice.wav), "rb") as wav:
        assert wav.getnframes() == 5
        assert wav.readframes(5) == b"".join(chunks)


# @verifies REQ-AUD-001
def test_reject_other_format(tmp_path: Path) -> None:
    phrase = Phrase("01", 2, "Текст", 0, tmp_path / "01.flac")
    with pytest.raises(RecordingError, match="WAV.*MP3"):
        prepare_voice([phrase], tmp_path / "result.wav")


# @verifies REQ-AUD-002
@pytest.mark.parametrize(("code", "pcm"), [(1, bytes(8)), (0, b""), (0, bytes(3))])
def test_incomplete_decode(tmp_path: Path, code: int, pcm: bytes) -> None:
    phrase = Phrase("02", 2, "Текст", 0, tmp_path / "02.mp3")
    result = CompletedProcess(["ffmpeg"], code, pcm, b"")
    with (
        patch("backend.audio.subprocess.run", return_value=result),
        pytest.raises(RecordingError) as error,
    ):
        prepare_voice([phrase], tmp_path / "result.wav")
    assert error.value.phrase_id == "02"
    assert not list(tmp_path.iterdir())


def test_destination_taken_at_publication(tmp_path: Path) -> None:
    phrase = Phrase("01", 2, "Текст", 0, tmp_path / "01.wav")
    output = tmp_path / "result.wav"
    publish = os.rename if sys.platform == "win32" else os.link

    def race(source: str, destination: Path) -> None:
        destination.write_bytes(b"other")
        publish(source, destination)

    with (
        patch("backend.audio._decode", return_value=bytes(8)),
        patch.object(os, publish.__name__, side_effect=race),
        pytest.raises(FileExistsError),
    ):
        prepare_voice([phrase], output)
    assert list(tmp_path.iterdir()) == [output]
    assert output.read_bytes() == b"other"


def test_windows_rename_releases_temp_name(tmp_path: Path) -> None:
    phrase = Phrase("01", 2, "Текст", 0, tmp_path / "01.wav")
    output = tmp_path / "result.wav"
    rename = os.rename

    def reuse_name(source: str, destination: Path) -> None:
        rename(source, destination)
        Path(source).write_bytes(b"other")

    with (
        patch("backend.audio.platform", "win32"),
        patch("backend.audio._decode", return_value=bytes(8)),
        patch("backend.audio.os.rename", side_effect=reuse_name) as move,
    ):
        prepare_voice([phrase], output)
    move.assert_called_once()
    assert Path(move.call_args.args[0]).read_bytes() == b"other"
    with wave.open(str(output), "rb") as wav:
        assert wav.getnframes() == 4
