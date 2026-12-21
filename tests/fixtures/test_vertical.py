import csv
import json
import shutil
import subprocess
import wave
from fractions import Fraction
from itertools import pairwise
from math import ceil
from pathlib import Path

import pytest

from backend.contracts import Frames, PhraseInterval
from backend.contracts.ipc import PROTOCOL_VERSION

from .vertical import (
    DIGITS,
    GAP,
    HEIGHT,
    PHRASE_INTERVALS,
    PLACEMENTS,
    WIDTH,
    Example,
    describe,
    ffmpeg,
    generate,
)


@pytest.fixture(scope="module")
def example(tmp_path_factory: pytest.TempPathFactory) -> Example:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Медиапример требует FFmpeg и FFprobe в PATH")
    return generate(tmp_path_factory.mktemp("проект с пробелами"))


def test_audio_clock(example: Example) -> None:
    project = example.project
    with project.csv.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src, delimiter=";"))
    assert len(rows) == 4
    voice = example.expected.voice
    pcm = bytearray()
    boundaries = [0]
    for row, phrase, span in zip(rows, example.phrases, voice.intervals, strict=True):
        assert row["id"] == phrase.phrase_id == span.phrase_id
        assert row["text"] == phrase.text
        assert row["time"] == f"00:00:{phrase.anchor_ms / 1000:06.3f}"
        assert phrase.recording.parent == project.voice_dir
        assert phrase.recording.stem == row["id"]
        assert span.start_sample == len(pcm) // 2
        pcm.extend(ffmpeg("-i", str(phrase.recording), "-f", "s16le", "pipe:1"))
        assert span.end_sample == len(pcm) // 2
        position = len(pcm) // 2 * example.expected.fps / voice.sample_rate_hz
        boundaries.append(ceil(position) if row is rows[-1] else round(position))
    with wave.open(str(voice.wav), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
            48000,
            1,
            2,
        )
        assert wav.readframes(wav.getnframes()) == pcm
    assert boundaries == [0, 25, 51, 76, 101]
    assert [(p.start_frame, p.end_frame) for p in PHRASE_INTERVALS] == list(
        pairwise(boundaries)
    )
    assert [p.timeline.start for p in PLACEMENTS] == boundaries[:-1]
    assert example.expected.issues == (GAP,)
    assert GAP.timeline == Frames(PLACEMENTS[2].timeline.end, boundaries[3])
    assert [p.timeline.end for p in PLACEMENTS] == [25, 51, 66, 101]


def test_numbered_video(example: Example) -> None:
    film = str(example.expected.video)
    (stream,) = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                film,
            ]
        )
    )["streams"]
    assert Fraction(stream["avg_frame_rate"]) == example.expected.fps
    gray = ffmpeg("-i", film, "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1")
    assert len(gray) == 125 * WIDTH * HEIGHT
    for index in range(125):
        decoded = ""
        for column in range(3):
            bits = "".join(
                "1"
                if gray[(index * HEIGHT + y) * WIDTH + x + column * 80] > 180
                else "0"
                for y in range(50, 150, 20)
                for x in range(60, 120, 20)
            )
            decoded += str(DIGITS.index(bits))
        assert int(decoded) == index


def test_placements(tmp_path: Path) -> None:
    example = describe(tmp_path)
    used: set[int] = set()
    for phrase, p in zip(example.phrases, PLACEMENTS, strict=True):
        (candidate,) = example.candidates[phrase.phrase_id]
        (match,) = example.selections[phrase.phrase_id].matches
        assert p.phrase_id == phrase.phrase_id
        assert match.candidate_id == candidate.candidate_id == p.candidate_id
        assert candidate.shot_id == p.shot_id
        assert candidate.available.start <= p.source.start <= match.core.start
        assert match.core.end <= p.source.end <= candidate.available.end
        assert match.core == Frames(
            candidate.images[0].frame, candidate.images[-1].frame + 1
        )
        center = Fraction(phrase.anchor_ms, 1000)
        radius = example.project.radius_seconds
        assert center - radius <= candidate.available.start / example.expected.fps
        assert candidate.available.end / example.expected.fps <= center + radius
        assert p.source.end - p.source.start == p.timeline.end - p.timeline.start
        frames = set(range(p.source.start, p.source.end))
        assert used.isdisjoint(frames)
        used.update(frames)
    assert (
        example.candidates["003"][0].available == example.candidates["004"][0].available
    )
    shared, before, after = example.expected.clips
    assert [clip.clip_id for clip in example.expected.clips] == ["c1", "c2", "c3"]
    intervals = {p.phrase_id: (p.start_frame, p.end_frame) for p in PHRASE_INTERVALS}
    assert [intervals[p.phrase_id] for p in shared.placements] == [
        (0, 25),
        (25, 51),
    ]
    assert intervals[before.placements[0].phrase_id] == (51, 76)
    assert shared.placements == PLACEMENTS[:2]
    assert shared.source == Frames(50, 101) and shared.timeline == Frames(0, 51)
    assert before.source.end == after.source.start
    assert before.timeline.end == GAP.timeline.start
    assert after.timeline.start == GAP.timeline.end


def test_short_phrase_keeps_its_id_without_shifting_the_next() -> None:
    boundary = round(Fraction(480 * 25, 48000))
    first = PhraseInterval("001", 0, boundary)
    following = PhraseInterval("002", first.end_frame, 25)
    assert (first.phrase_id, first.start_frame, first.end_frame) == ("001", 0, 0)
    assert following.start_frame == 0


@pytest.mark.parametrize("start,end", [(-1, 0), (1, 0)])
def test_invalid_phrase_boundaries(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        PhraseInterval("001", start, end)


def test_empty_interval_is_not_a_clip_or_gap() -> None:
    with pytest.raises(ValueError):
        Frames(66, 66)


def test_ipc_examples() -> None:
    lines = Path(__file__).with_name("ipc.jsonl").read_bytes().splitlines()
    messages = [json.loads(line) for line in lines]
    assert messages[0]["params"]["protocolVersion"] == PROTOCOL_VERSION
    assert messages[1]["result"]["protocolVersion"] == PROTOCOL_VERSION
    pending = {}
    active = set()
    outcomes = []
    for msg in messages:
        if msg["type"] == "command":
            pending[msg["requestId"]] = msg
        elif msg["type"] == "response":
            cmd = pending.pop(msg["requestId"])
            assert ("error" in msg) != ("result" in msg)
            if cmd["method"] == "build":
                active.add(msg["result"]["runId"])
            if cmd["method"] == "stop":
                assert cmd["params"]["runId"] in active
            if cmd["method"] == "preview":
                assert (
                    msg.get("result", msg.get("error"))["phraseId"]
                    == cmd["params"]["phraseId"]
                )
            if cmd["method"] == "report":
                assert cmd["params"]["buildId"] == msg["result"]["buildId"] == "b1"
                (issue,) = msg["result"]["issues"]
                assert Frames(issue["startFrame"], issue["endFrame"]) == GAP.timeline
        else:
            assert msg["type"] == "event" and msg["stage"]
            assert msg["runId"] in active
            assert ("buildId" in msg) == (msg["event"] == "completed")
            if msg["event"] != "progress":
                active.remove(msg["runId"])
                outcomes.append(msg["event"])
        if "error" in msg:
            assert {"code", "stage", "message"} <= msg["error"].keys()
    assert not pending and not active
    assert outcomes == ["completed", "stopped", "failed"]
    hello, response = [
        json.loads(line)
        for line in Path(__file__)
        .with_name("incompatible.jsonl")
        .read_bytes()
        .splitlines()
    ]
    assert hello["params"]["protocolVersion"] != PROTOCOL_VERSION
    assert response["requestId"] == hello["requestId"]
    assert response["error"]["code"] == "incompatibleProtocol"
