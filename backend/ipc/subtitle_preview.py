"""Расчёт до проверки звука, допуска видео и подбора планов."""

from backend.project import Draft, inspect_film
from backend.script import load_subtitle_script
from backend.subtitles import layout


# @requirement REQ-PRJ-006
def subtitle_preview(draft: Draft, revision: str) -> dict[str, object]:
    if draft.mode != "subtitles":
        raise ValueError("Выберите режим «С субтитрами»")
    if draft.film is None or draft.csv is None:
        raise ValueError("Выберите MKV и CSV")

    # @requirement REQ-UI-006
    film = inspect_film(draft.film)
    fps = film.timeline_fps
    script = load_subtitle_script(draft.csv, film.duration_seconds)
    intervals = layout(script, fps, draft.reading_speed, draft.line_limit)
    # Все границы вложены в [0, последний конец]; JS должен точно читать их из JSON.
    if intervals[-1].end_frame > 2**53 - 1:
        raise ValueError(
            "Слишком много кадров для предпросмотра, увеличьте скорость чтения"
        )

    # @requirement REQ-TEXT-002
    # @requirement REQ-TEXT-003
    return {
        "inputRevision": revision,
        "fps": str(fps),
        "phrases": [
            {
                "phraseId": phrase.phrase_id,
                "anchorMs": phrase.anchor_ms,
                "text": phrase.text,
                "startFrame": interval.start_frame,
                "endFrame": interval.end_frame,
                "cues": [
                    {
                        "text": cue.text,
                        "startFrame": cue.start_frame,
                        "endFrame": cue.end_frame,
                        "warnings": list(cue.warnings),
                    }
                    for cue in interval.cues
                ],
            }
            for phrase, interval in zip(script, intervals, strict=True)
        ],
    }
