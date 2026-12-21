import shutil
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from backend.audio import RecordingError, prepare_voice
from backend.contracts import Phrase, VoiceInterval
from tests.fixtures.vertical import generate

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="Нужен FFmpeg в PATH"
)


# @verifies REQ-AUD-001
# @verifies REQ-EDIT-001
def test_vertical_voice(tmp_path: Path) -> None:
    example = generate(tmp_path)
    reference = example.expected.voice
    output = tmp_path / "общая дорожка.wav"
    actual = prepare_voice(example.phrases, output)
    assert actual == replace(reference, wav=output)
    assert output.read_bytes() == reference.wav.read_bytes()


def recording(path: Path, rate: int, pcm: bytes, channels: int = 1) -> Phrase:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return Phrase(path.stem, 2, "Текст", 0, path)


# @verifies REQ-AUD-003
def test_resample_and_keep_silence(tmp_path: Path) -> None:
    silence = recording(tmp_path / "99.WAV", 24_000, bytes(4 * 1201), channels=2)
    pcm = b"\x01\x10" * 250 + bytes(400) + b"\x02\x10" * 100
    speech = recording(tmp_path / "01.wav", 48_000, pcm)
    voice = prepare_voice([silence, speech], tmp_path / "voice.wav")
    assert voice.intervals == (
        VoiceInterval("99", 0, 2402),
        VoiceInterval("01", 2402, 2952),
    )
    with wave.open(str(voice.wav), "rb") as track:
        assert track.getparams()[:5] == (1, 2, 48_000, 2952, "NONE")
        assert track.readframes(2952) == bytes(2 * 2402) + pcm


# @verifies REQ-AUD-002
@pytest.mark.parametrize("data", [None, b"not an mp3"])
def test_bad_second_recording(tmp_path: Path, data: bytes | None) -> None:
    first = recording(tmp_path / "001.wav", 48_000, bytes(4096))
    path = tmp_path / "002.mp3"
    if data is not None:
        path.write_bytes(data)
    second = Phrase("002", 3, "Текст", 0, path)
    before = set(tmp_path.iterdir())
    with pytest.raises(RecordingError, match="002") as error:
        prepare_voice([first, second], tmp_path / "voice.wav")
    assert error.value.phrase_id == "002"
    assert set(tmp_path.iterdir()) == before


def test_no_overwrite(tmp_path: Path) -> None:
    first = recording(tmp_path / "001.wav", 48_000, bytes(4096))
    before = first.recording.read_bytes()
    with pytest.raises(FileExistsError):
        prepare_voice([first, first], first.recording)
    assert first.recording.read_bytes() == before
