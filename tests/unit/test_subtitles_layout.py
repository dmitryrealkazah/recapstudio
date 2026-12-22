import math
from fractions import Fraction

import pytest

from backend.script import TextPhrase
from backend.subtitles import layout


def _phrase(text: str) -> TextPhrase:
    return TextPhrase("1", 2, text, 0)


@pytest.mark.parametrize("speed", [0, -1, math.inf, -math.inf, math.nan, True])
def test_invalid_speed(speed: float) -> None:
    with pytest.raises(ValueError):
        layout([_phrase("Да.")], Fraction(25), speed, 42)


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_limit(limit: int) -> None:
    with pytest.raises(ValueError):
        layout([_phrase("Да.")], Fraction(25), 15, limit)


@pytest.mark.parametrize("coverage", [{}, {"1": -1}, {"1": 1.5}, {"2": 1}, {"1": True}])
def test_invalid_coverage(coverage: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        layout([_phrase("Да.")], Fraction(25), 15, 42, coverage)


@pytest.mark.parametrize("fps", [Fraction(0), Fraction(-25), math.inf, math.nan])
def test_invalid_rate(fps: Fraction) -> None:
    with pytest.raises(ValueError):
        layout([_phrase("Да.")], fps, 15, 42)


# @verifies REQ-SUB-002
# @verifies REQ-OUT-010
def test_shortening_in_fractional_seconds() -> None:
    fps = Fraction(24000, 1001)
    (result,) = layout([_phrase("Шестнадцать букв")], fps, 12.5, 42, {"1": 1})
    assert result.shortened and result.phrase_id == "1"
    assert result.target_seconds == Fraction(32, 25)
    assert result.actual_seconds == Fraction(1001, 24000)
    assert (result.start_frame, result.end_frame, result.target_frames) == (0, 1, 31)
    assert result.cues[0].text == "Шестнадцать букв"


# @verifies REQ-SUB-010
# @verifies REQ-SUB-008
def test_extension_preserves_fractional_targets() -> None:
    phrases = [_phrase("Да! Нет!"), TextPhrase("2", 3, "После.", 0)]
    fps = Fraction(49, 2)
    preview = layout(phrases, fps, 15, 42)
    first, second = layout(phrases, fps, 15, 42, {"1": 42, "2": 0})
    assert [p.end_frame for p in preview] == [25, 49]
    assert (first.target_frames, second.target_frames) == (25, 24)
    assert first.target_seconds == 1 and first.actual_seconds == Fraction(12, 7)
    assert not first.shortened
    assert [(c.start_frame, c.end_frame) for c in first.cues] == [(0, 18), (18, 42)]
    assert (second.start_frame, second.end_frame) == (42, 66)


# @verifies REQ-SUB-003
# @verifies REQ-SUB-006
def test_zero_coverage_preserves_normalized_reading_time() -> None:
    phrases = [_phrase("\tАнна\u00a0  \n ждёт.\r")]
    (result,) = layout(phrases, Fraction(25), 5, 42, {"1": 0})
    assert not result.shortened
    assert result.target_seconds == result.actual_seconds == 2
    assert result.cues[0].text == "Анна ждёт."
    assert result.cues[0].end_frame == result.end_frame == 50


# @verifies REQ-SUB-005
def test_half_up_and_minimum_for_tiny_parts() -> None:
    (result,) = layout([_phrase("Да! Нет! Да!")], Fraction(25), 15, 42, {"1": 5})
    assert [c.end_frame for c in result.cues] == [2, 4, 5]
    text = "Да! " + "о" * 100 + "! Да!"
    (result,) = layout([_phrase(text)], Fraction(25), 15, 42, {"1": 4})
    assert [(c.start_frame, c.end_frame) for c in result.cues] == [
        (0, 1),
        (1, 3),
        (3, 4),
    ]


# @verifies REQ-SUB-008
def test_fractional_boundaries() -> None:
    phrases = [TextPhrase(str(i), i + 2, "Хорошо.", 0) for i in range(1001)]
    result = layout(phrases, Fraction(24000, 1001), 15, 42)
    assert result[-1].end_frame == 24000
    assert result[21].end_frame == 527
    assert layout(phrases[:22], Fraction(24000, 1001), 15, 42)[-1].end_frame == 528
    assert layout(phrases[:2], Fraction(49, 2), 15, 42)[0].end_frame == 25


# @verifies REQ-OUT-013
@pytest.mark.parametrize(
    "fps,threshold", [(Fraction(25), 25), (Fraction(24000, 1001), 24)]
)
def test_short_threshold(fps: Fraction, threshold: int) -> None:
    phrases = [_phrase("Да.")]
    assert not layout(phrases, fps, 15, 42, {"1": threshold})[0].cues[0].warnings
    assert layout(phrases, fps, 15, 42, {"1": threshold - 1})[0].cues[0].warnings


# @verifies REQ-SUB-004
def test_sentence_boundaries() -> None:
    sentences = [
        "В г. Москве А. С. Пушкин прошёл 3.14 км.",
        "Он сказал: «Стой!»",
        "Где т. е. в каком месте?",
        "Там…",
    ]
    (result,) = layout([_phrase(" ".join(sentences))], Fraction(25), 15, 42)
    assert [c.text for c in result.cues] == sentences


# @verifies REQ-SUB-004
@pytest.mark.parametrize(
    "first,second",
    [
        ("Он прошёл 5 км.", "«Стой!»"),
        ("Шёл 2001 г.", "(Начало зимы.)"),
        ("Книги и т. д.", '"Что дальше?"'),
        ("Яблоки и др.", "[Список закрыт.]"),
    ],
)
def test_quoted_sentence_after_abbreviation(first: str, second: str) -> None:
    (result,) = layout([_phrase(f"{first} {second}")], Fraction(25), 15, 42)
    assert [c.text for c in result.cues] == [first, second]


@pytest.mark.parametrize("suffix", ["(пешком).", "«", "«налегке»."])
def test_no_capital_after_opening_mark(suffix: str) -> None:
    text = f"Он прошёл 5 км. {suffix}"
    (result,) = layout([_phrase(text)], Fraction(25), 15, 42)
    assert [c.text for c in result.cues] == [text]


# @verifies REQ-SUB-004
def test_cue_break_before_conjunction_over_preposition() -> None:
    text = "Анна звонит и предлагает вложить в дело деньги."
    (result,) = layout([_phrase(text)], Fraction(25), 15, 20)
    assert [c.text for c in result.cues] == [
        "Анна звонит",
        "и предлагает вложить\nв дело деньги.",
    ]


# @verifies REQ-SUB-004
# @verifies REQ-SUB-007
def test_fixed_expression_stays_together() -> None:
    phrase = _phrase("Он долго ждал так и не уснул.")
    (wide,) = layout([phrase], Fraction(25), 15, 18)
    assert [c.text for c in wide.cues] == ["Он долго ждал\nтак и не уснул."]
    (narrow,) = layout([phrase], Fraction(25), 15, 10)
    assert [c.text for c in narrow.cues] == ["Он долго\nждал", "так и не\nуснул."]


# @verifies REQ-SUB-007
def test_conjunction_stays_with_fixed_expression() -> None:
    phrase = _phrase("Он ждал и так и не уснул.")
    (result,) = layout([phrase], Fraction(25), 15, 18)
    assert [c.text for c in result.cues] == ["Он ждал\nи так и не уснул."]


# @verifies REQ-SUB-007
def test_long_sentence_and_word() -> None:
    word = "а" * 1000
    text = f"Они бежали по тропинке, пока не увидели {word} и не остановились у реки."
    (result,) = layout([_phrase(text)], Fraction(25), 15, 12)
    assert result.cues[0].text == "Они бежали\nпо тропинке,"
    assert " ".join(c.text.replace("\n", " ") for c in result.cues) == text
    for cue in result.cues:
        assert cue.text.count("\n") <= 1
        assert all(len(line) <= 12 or line == word for line in cue.text.splitlines())
        assert ("Превышен лимит знаков в строке" in cue.warnings) == (word in cue.text)


# @verifies REQ-SUB-009
def test_repeated_merge_first_tie() -> None:
    (result,) = layout(
        [_phrase("Раз. Два. Три. Тут. Где.")], Fraction(25), 15, 42, {"1": 2}
    )
    assert [c.text for c in result.cues] == ["Раз. Два.", "Три. Тут. Где."]
