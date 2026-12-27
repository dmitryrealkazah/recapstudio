"""Прямое сопоставление по губам и отдельный перенос по голосу одной дорожки."""

from collections import defaultdict
from collections.abc import Callable

from backend.cast.store import Face
from backend.contracts.generation import Dialogue, Segment
from backend.generation.speakers import Json, _Evidence, _inspect, _summaries
from backend.generation.speakers_audio import Voice
from backend.project import AdmittedVideo


def _usable(voice: Voice) -> bool:
    # Шаг окон VAD — 20 мс. Активность бывает и при смене голоса.
    # Без метки принимаем только чистую короткую речь по оценке T96.
    return len(voice.active_ms) >= 8 and (bool(voice.label) or voice.short_speech)


# @requirement REQ-FACT-006
def inspect(
    video: AdmittedVideo,
    faces: dict[int, list[Face]],
    segments: list[Segment],
    groups: list[Voice],
    check: Callable[[], None],
    advance: Callable[[], None],
    *,
    story: Dialogue | None = None,
) -> list[_Evidence]:
    """Для проверки имён достаточно кадров полного каталога без хронологии."""
    return _inspect(
        video,
        faces,
        story,
        segments,
        groups,
        check,
        advance,
        profile_mask=[_usable(group) for group in groups],
    )


# @requirement REQ-FACT-010
def bindings(
    segments: list[Segment], groups: list[Voice], evidence: list[_Evidence]
) -> tuple[dict[int, str], dict[int, str]]:
    """Индексы фраз → ID лица: сначала прямые подтверждения, отдельно переносы."""
    observed: dict[str, set[str]] = defaultdict(set)
    direct: dict[int, str] = {}
    eligible: list[int] = []
    for i, (_, voice, item) in enumerate(zip(segments, groups, evidence, strict=True)):
        if not _usable(voice):
            continue
        if voice.label:
            observed[voice.label].update(item.moving)
        if item.competing or item.partial - item.moving.keys():
            continue
        # Неустойчивый соседний трек не отменяет две проверенные пары
        # на другой опоре. На каждой паре видны все лица этой опоры.
        if len(item.moving) == 1:
            direct[i] = next(iter(item.moving))
        elif not item.moving and voice.label:
            eligible.append(i)

    # Не выбираем большинство при противоречии. Пустая метка не связывает
    # короткие реплики между собой.
    direct = {
        i: face for i, face in direct.items() if len(observed[groups[i].label]) <= 1
    }
    sources: dict[str, list[int]] = defaultdict(list)
    for i in direct:
        if label := groups[i].label:
            sources[label].append(i)
    profiles: dict[str, str] = {}
    for label, indices in sources.items():
        # Две опоры одной фразы или два описания одного интервала — не
        # независимые подтверждения. Сами переносы сюда никогда не попадают.
        first = min(indices, key=lambda i: segments[i]["endMs"])
        if any(
            segments[i]["startMs"] >= segments[first]["endMs"]
            and segments[i]["segmentId"] != segments[first]["segmentId"]
            for i in indices
        ):
            profiles[label] = direct[first]
    return direct, {
        i: profiles[groups[i].label] for i in eligible if groups[i].label in profiles
    }


# @requirement REQ-FACT-006
# @requirement REQ-FACT-010
def summaries(
    segments: list[Segment], groups: list[Voice], evidence: list[_Evidence]
) -> list[Json]:
    usable = [_usable(group) for group in groups]
    rows = _summaries(segments, groups, evidence, profile_mask=usable)
    direct, inherited = bindings(segments, groups, evidence)
    names = {face: evidence[i].moving[face] for i, face in direct.items()}
    for i, row in enumerate(rows):
        if i in direct:
            name = names[direct[i]]
            reason = "Во время речи подтверждено движение губ относительно головы."
            if not groups[i].label:
                reason += " Устойчивой группы голоса нет."
        elif i in inherited:
            name = names[inherited[i]]
            reason = (
                f"По голосовому профилю {groups[i].label}: артикуляция одного героя "
                "подтверждена в разных фразах, но не в этой."
            )
        elif not usable[i]:
            row.update(
                status="unknown",
                name="",
                reason=groups[i].reason or "Недостаточно чистой речи.",
            )
            continue
        elif evidence[i].competing or len(evidence[i].moving) > 1:
            row.update(
                status="unknown",
                name="",
                reason="Во время речи меняется область рта у разных лиц.",
            )
            continue
        else:
            # Сохраняем прежние основания отказа и проверку рассказчика.
            continue
        row.update(
            name=name,
            status="candidate" if name else "unknown",
            reason=reason if name else reason + " Имя неизвестно.",
        )
    return rows
