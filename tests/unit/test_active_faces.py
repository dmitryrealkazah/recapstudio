import wave
from fractions import Fraction
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.contracts.generation import Segment
from backend.generation import active_faces as active
from backend.generation.speakers_audio import Voice
from backend.project import AdmittedVideo

LEFT = {"id": "P001", "name": "", "box": [0.125, 0.25, 0.25, 0.5]}
RIGHT = dict(LEFT, box=[0.625, 0.25, 0.25, 0.5])
SEGMENT = Segment(segmentId="s1", startMs=200, endMs=800, text="Да")
VOICE = Voice("V1", frozenset(range(0, 600, 20)), "")


@pytest.fixture
def video() -> AdmittedVideo:
    source = Mock(time_base=Fraction(1, 1000), fps=Fraction(25))
    return AdmittedVideo(
        Mock(source=source), tuple(range(1500, 2500, 40)), Fraction(25)
    )


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(np.arange(16000, dtype="<i2").tobytes())
    return path


def _png(background: int = 100, lost: bool = False) -> bytes:
    image = np.full((100, 200), background, np.uint8)
    for x in [25] if lost else [25, 125]:
        image[25:75, x : x + 50] = 125
        image[34:44, x + 10 : x + 40] = 5
    return cv2.imencode(".png", image)[1].tobytes()


# @verifies REQ-FACT-012
@pytest.mark.parametrize("other", ["P001", "P002"])
def test_competing_boxes_before_merging_ids(
    video: AdmittedVideo, wav: Path, other: str
) -> None:
    score = Mock(return_value=np.full(25, 0.1, np.float32))
    frames = ((i, _png()) for i in range(25))
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video,
            wav,
            0,
            {12: [LEFT, dict(RIGHT, id=other)]},
            [SEGMENT],
            [VOICE],
            Event(),
            Mock(),
        )
    assert score.call_count == 2
    assert not item.moving and item.competing and item.partial == {"P001", other}


# @verifies REQ-FACT-012
def test_switch_between_boxes_with_one_id(video: AdmittedVideo, wav: Path) -> None:
    yes = np.ones(25, np.float32)
    yes[12:] = -1
    score = Mock(side_effect=[yes, -yes])
    frames = ((i, _png()) for i in range(25))
    advance = Mock()
    with (
        patch.object(active, "decode", return_value=frames) as decode,
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video,
            wav,
            0,
            {8: [LEFT, RIGHT], 16: [LEFT, RIGHT]},
            [SEGMENT],
            [VOICE],
            Event(),
            advance,
        )
    decode.assert_called_once()
    assert advance.call_count == 2 and score.call_count == 2
    assert item.frames == ["f8", "f16"] and item.competing and not item.moving


# @verifies REQ-FACT-012
def test_later_anchor_adds_competitor_on_earlier_speech(
    video: AdmittedVideo, wav: Path
) -> None:
    segment = Segment(segmentId="s1", startMs=240, endMs=440, text="Да")
    frames = ((i, _png()) for i in range(25))
    score = Mock(side_effect=lambda images, _: np.ones(len(images), np.float32))
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video,
            wav,
            0,
            {4: [LEFT], 20: [LEFT, dict(RIGHT, id="P002")]},
            [segment],
            [VOICE],
            Event(),
            Mock(),
        )
    assert score.call_count == 2
    assert item.frames == ["f4", "f20"]
    assert item.competing and not item.moving and item.partial == {"P001", "P002"}


# @verifies REQ-FACT-012
@pytest.mark.parametrize("switch", [True, False])
def test_compare_common_track_without_shared_anchor(
    video: AdmittedVideo, wav: Path, switch: bool
) -> None:
    long = AdmittedVideo(video.film, tuple(range(0, 2000, 40)), Fraction(25))
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(np.arange(32000, dtype="<i2").tobytes())
    segment = Segment(segmentId="s1", startMs=200, endMs=1800, text="Да")
    voice = Voice("V1", frozenset(range(0, 1600, 20)), "")
    left = np.ones(50, np.float32)
    if switch:
        left[23:] = -1
    score = Mock(side_effect=[left, -left])
    frames = ((i, _png()) for i in range(50))
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            long,
            wav,
            0,
            {8: [LEFT, RIGHT], 38: [LEFT, RIGHT]},
            [segment],
            [voice],
            Event(),
            Mock(),
        )
    assert score.call_count == 2
    assert item.competing == switch
    assert item.moving == ({} if switch else {"P001": ""})


# @verifies REQ-FACT-012
def test_only_sounding_part_votes(video: AdmittedVideo, wav: Path) -> None:
    logits = np.ones(25, np.float32)
    logits[8:13] = -1
    score = Mock(side_effect=[-logits, logits])
    voice = Voice("V1", frozenset(range(120, 320, 20)), "")
    frames = ((i, _png()) for i in range(25))
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video,
            wav,
            0,
            {10: [LEFT, dict(RIGHT, id="P002")]},
            [SEGMENT],
            [voice],
            Event(),
            Mock(),
        )
    assert item.moving == {"P001": ""} and not item.competing and not item.partial


# @verifies REQ-FACT-012
@pytest.mark.parametrize("cut", [True, False])
def test_no_bridge_after_cut_or_lost_competitor(
    video: AdmittedVideo, wav: Path, cut: bool
) -> None:
    frames = (
        (i, _png(225) if cut and i >= 13 else _png(lost=not cut and i == 13))
        for i in range(25)
    )
    score = Mock(side_effect=lambda images, _: np.ones(len(images), np.float32))
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video, wav, 0, {8: [LEFT, RIGHT]}, [SEGMENT], [VOICE], Event(), Mock()
        )
    assert score.call_count == 2
    assert score.call_args.args[0].shape == (13, 112, 112)
    assert item.competing and not item.moving
    assert item.unstable == (not cut)


# @verifies REQ-FACT-012
def test_asymmetric_cut_keeps_all_speech_in_second_shot(
    video: AdmittedVideo, wav: Path
) -> None:
    frames = ((i, _png(225 if i >= 5 else 100)) for i in range(25))
    segment = Segment(segmentId="s1", startMs=200, endMs=680, text="Да")
    logits = -np.ones(20, np.float32)
    logits[7:10] = 1  # 480, 520, 560 мс: три из двенадцати, не из пяти.
    score = Mock(return_value=logits)
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video, wav, 0, {0: [LEFT], 24: [LEFT]}, [segment], [VOICE], Event(), Mock()
        )
    score.assert_called_once()
    assert item.frames == ["f24"] and not item.unstable
    assert not item.moving and item.partial == {"P001"}


# @verifies REQ-FACT-012
@pytest.mark.parametrize("base", [0, 125])
@pytest.mark.parametrize("positive_frames", [3, 12])
def test_overlap_after_loss_beyond_anchor_radius(
    video: AdmittedVideo, wav: Path, base: int, positive_frames: int
) -> None:
    count = base + 40
    long = AdmittedVideo(video.film, tuple(range(0, count * 40, 40)), Fraction(25))
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(count * 640 * 2))
    segment = Segment(
        segmentId="s1", startMs=(base + 18) * 40, endMs=(base + 30) * 40, text="Да"
    )
    faces = {base: [RIGHT], base + 30: [RIGHT]}
    segments = [segment]
    logits = -np.ones(33, np.float32)  # Обратный трек: кадры 7–39.
    logits[23 - positive_frames : 23] = 1
    scores = [logits]
    if base:
        # Опора 0 заполняет первую пачку до 151, вторая начинается со 129.
        faces[0] = [LEFT]
        segments.insert(0, SEGMENT)
        scores.insert(0, -np.ones(27, np.float32))
    frames = [_png(lost=i == base + 6) for i in range(count)]
    score = Mock(side_effect=scores)
    with (
        patch.object(
            active,
            "decode",
            side_effect=lambda _, positions, *args, **kwargs: (
                (i, frames[i]) for i in positions
            ),
        ) as decode,
        patch.object(active, "_load", return_value=score),
    ):
        item = active.inspect(
            long, wav, 0, faces, segments, [VOICE] * len(segments), Event(), Mock()
        )[-1]
    assert decode.call_count == len(scores) == score.call_count
    assert item.frames == [f"f{base + 30}"]
    assert item.moving == ({"P001": ""} if positive_frames == 12 else {})
    assert not item.unstable


# @verifies REQ-FACT-012
def test_missing_competitor_cannot_shrink_checked_denominator(
    video: AdmittedVideo, wav: Path
) -> None:
    frames = ((i, _png(lost=i == 8)) for i in range(25))
    logits = -np.ones(25, np.float32)
    logits[5:8] = 1
    score = Mock(side_effect=[logits, -np.ones(8, np.float32)])
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video, wav, 0, {5: [LEFT, RIGHT]}, [SEGMENT], [VOICE], Event(), Mock()
        )
    assert not item.moving and item.unstable and item.partial == {"P001"}


# @verifies REQ-FACT-012
def test_same_id_without_continuity_is_not_one_track(
    video: AdmittedVideo, wav: Path
) -> None:
    frames = ((i, _png(225 if i >= 13 else 100)) for i in range(25))
    score = Mock(side_effect=lambda images, _: np.ones(len(images), np.float32))
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video, wav, 0, {8: [LEFT], 16: [LEFT]}, [SEGMENT], [VOICE], Event(), Mock()
        )
    assert score.call_count == 2
    assert item.competing and not item.moving


# @verifies REQ-FACT-012
def test_loss_at_edge_keeps_reliable_fragment(video: AdmittedVideo, wav: Path) -> None:
    frames = ((i, _png(lost=i == 18)) for i in range(25))
    score = Mock(side_effect=[np.ones(25, np.float32), -np.ones(18, np.float32)])
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video, wav, 0, {8: [LEFT, RIGHT]}, [SEGMENT], [VOICE], Event(), Mock()
        )
    assert item.moving == {"P001": ""} and not item.unstable


# @verifies REQ-FACT-012
@pytest.mark.parametrize("local_speech", [True, False])
def test_unlabelled_voice_requires_local_confirmation(
    video: AdmittedVideo, wav: Path, local_speech: bool
) -> None:
    voice = Voice(
        "",
        VOICE.active_ms,
        "Неоднозначное сходство голосов.",
        local_speech=local_speech,
    )
    score = Mock(return_value=np.ones(25, np.float32))
    frames = ((i, _png()) for i in range(25))
    with (
        patch.object(active, "decode", return_value=frames) as decode,
        patch.object(active, "_load", return_value=score) as load,
    ):
        (item,) = active.inspect(
            video, wav, 0, {10: [LEFT]}, [SEGMENT], [voice], Event(), Mock()
        )
    if local_speech:
        score.assert_called_once()
        assert item.frames == ["f10"] and item.moving == {"P001": ""}
    else:
        decode.assert_not_called()
        load.assert_not_called()
        assert not item.frames and not item.moving


# @verifies REQ-FACT-012
def test_silence_and_uncertain_voice_skip_model(
    video: AdmittedVideo, wav: Path
) -> None:
    advance = Mock()
    with (
        patch.object(active, "decode") as decode,
        patch.object(active, "_load") as load,
    ):
        for voice in (
            Voice("V1", frozenset(), ""),
            Voice("", VOICE.active_ms, "Наложение"),
        ):
            (item,) = active.inspect(
                video,
                wav,
                0,
                {5: [LEFT], 10: [LEFT]},
                [SEGMENT],
                [voice],
                Event(),
                advance,
            )
            assert not item.frames and not item.moving
    assert advance.call_count == 4
    load.assert_not_called()
    decode.assert_not_called()


# @verifies REQ-FACT-012
def test_weak_signal_and_pause_not_confirmation(
    video: AdmittedVideo, wav: Path
) -> None:
    logits = np.ones(25, np.float32)
    logits[7:20] = -1
    score = Mock(return_value=logits)
    frames = ((i, _png()) for i in range(25))
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
    ):
        (item,) = active.inspect(
            video, wav, 0, {10: [LEFT]}, [SEGMENT], [VOICE], Event(), Mock()
        )
    assert item.partial == {"P001"} and not item.moving


def test_cancel_before_second_face(video: AdmittedVideo, wav: Path) -> None:
    stop = Event()
    score = Mock(side_effect=lambda *_: stop.set())
    frames = ((i, _png()) for i in range(25))
    with (
        patch.object(active, "decode", return_value=frames),
        patch.object(active, "_load", return_value=score),
        pytest.raises(InterruptedError),
    ):
        active.inspect(
            video, wav, 0, {10: [LEFT, RIGHT]}, [SEGMENT], [VOICE], stop, Mock()
        )
    score.assert_called_once()


def test_batches_bounded_by_decoded_span(video: AdmittedVideo) -> None:
    long = AdmittedVideo(video.film, tuple(range(0, 40000, 40)), Fraction(25))
    faces = {i: [LEFT] for i in [20, 30, 80, 170, 920]}
    segment = Segment(segmentId="s1", startMs=0, endMs=40000, text="Да.")
    voice = Voice("V1", frozenset(range(0, 40000, 20)), "")
    batches = list(active._batches(long, faces, [segment], [voice], Mock(), Mock()))
    assert len(batches) == 3
    assert all(batch[-1].last - batch[0].first < 160 for batch in batches)


def test_interpolation_only_with_continuous_head_track() -> None:
    image = cv2.imdecode(np.frombuffer(_png(), np.uint8), cv2.IMREAD_GRAYSCALE)
    images = {i: np.asarray(image, dtype=np.uint8) for i in range(5)}
    times = {i: i * 40 for i in images}
    faces = {0: [LEFT], 4: [dict(LEFT, box=[0.145, 0.25, 0.25, 0.5])]}
    track = active._track(images, times, faces, 0, LEFT, 0, 4)
    assert track[2] == (27, 25, 50, 50)
    images[3] = np.zeros_like(images[3])
    track = active._track(images, times, faces, 0, LEFT, 0, 4)
    assert track[2] == (25, 25, 50, 50) and max(track) == 2
