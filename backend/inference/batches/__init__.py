"""План запросов одной реплики. Транспорт и проверка ответов модели — у T06."""

import json
import struct
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from itertools import pairwise

from backend.contracts import Candidate, Frames, Match, QwenInput, Selection, Sequence
from backend.project import validate_settings

VERSION = "qwen3-vl-overlap-v1"
FEEDBACK_BYTES = 384

# Верхняя оценка текста по байтам UTF-8. Отдельно оставляем место для
# шаблона чата и служебных разделителей vision_start/vision_end.
_CHAT = 128
_VISION = 4


@dataclass(frozen=True)
class BatchPlan:
    groups: tuple[QwenInput, ...]
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class Collected:
    matches: tuple[Match, ...]
    comparison: str | None
    shots: dict[str, str]
    sequences: tuple[Sequence, ...]


def _lines(query: QwenInput) -> str:
    lines = {
        "previous": query.previous,
        "target": query.target,
        "following": query.following,
    }
    return json.dumps(
        {key: asdict(line) if line else None for key, line in lines.items()},
        ensure_ascii=False,
    )


def visual_prompt(query: QwenInput) -> str:
    return f"{query.instruction}\n{_lines(query)}"


def label(candidate_id: str, number: int) -> str:
    return f"\nПлан {candidate_id}, кадр {candidate_id}_{number}:\n"


def _remaining(query: QwenInput, prompt: str) -> int:
    settings = query.settings
    return (
        settings.context_tokens
        - settings.reply_tokens
        - FEEDBACK_BYTES
        - _CHAT
        - len(prompt.encode())
    )


def _overflow(query: QwenInput, what: str) -> ValueError:
    s = query.settings
    return ValueError(
        f"Реплика {query.target.anchor_ms} мс: не помещается {what}; "
        f"context_tokens={s.context_tokens}, reply_tokens={s.reply_tokens}, "
        f"max_images_per_request={s.max_images_per_request}, "
        f"image_long_side_px={s.image_long_side_px}"
    )


def _visual_tokens(data: bytes, image_id: str, limit: int) -> int:
    if len(data) < 33 or not data.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"):
        raise ValueError(f"Отсутствует или повреждён заголовок PNG: {image_id}")
    width: int
    height: int
    width, height = struct.unpack_from(">II", data, 16)
    if not min(width, height) or max(width, height) > limit:
        raise ValueError(
            f"PNG {image_id}: {width}×{height}, image_long_side_px={limit}"
        )
    # S06, b13604: 512×288 → 144, 1024×576 → 576. Для неполных
    # блоков 16×2 округляем каждую сторону вверх.
    return ((width + 31) // 32) * ((height + 31) // 32)


def _fit(
    costs: list[int], start: int, cid: str, count: int, budget: int
) -> tuple[int, int]:
    stop = start
    while stop < min(len(costs), start + count):
        cost = costs[stop] + _VISION + len(label(cid, stop - start + 1).encode())
        if cost > budget:
            break
        budget -= cost
        stop += 1
    return stop, budget


# @requirement REQ-MDL-005
# @requirement REQ-MDL-009
def prepare(query: QwenInput, png: Mapping[str, bytes]) -> BatchPlan:
    s = query.settings
    validate_settings(s)
    if query.runtime.model != s.model:
        raise ValueError("Модель рантайма не совпадает с settings.model")
    if not query.candidates:
        raise ValueError("Нет кандидатов реплики")
    budget = _remaining(query, visual_prompt(query))
    if budget <= 0:
        raise _overflow(query, "текст запроса")
    limit = s.max_images_per_request
    groups: list[QwenInput] = []
    current: list[Candidate] = []
    left, space = limit, budget
    for candidate in query.candidates:
        images = candidate.images
        cid = candidate.candidate_id
        # @requirement REQ-SEL-001
        span = candidate.available
        if (
            not images
            or not span.start <= images[0].frame <= images[-1].frame < span.end
            or any(a.frame >= b.frame for a, b in pairwise(images))
        ):
            raise ValueError(f"{cid}: неверный порядок или границы кадров плана")
        costs = [
            _visual_tokens(png.get(i.image_id, b""), i.image_id, s.image_long_side_px)
            for i in images
        ]
        end, rest = _fit(costs, 0, cid, left, space)
        if current and end < len(images):
            groups.append(replace(query, candidates=tuple(current)))
            current = []
            left = limit
            end, rest = _fit(costs, 0, cid, limit, budget)
        if end == len(images):
            current.append(candidate)
            left, space = left - end, rest
            continue
        if not end:
            raise _overflow(query, f"первое изображение {cid}")

        start = part = 0
        while True:
            part_id = f"{cid}_p{part}"
            end, rest = _fit(costs, start, part_id, limit, budget)
            if end <= start + 1:
                raise _overflow(query, f"обязательный фрагмент {cid} с перекрытием")
            if end < len(images) and s.sampling == "dense":
                # По возможности оставляем серии целыми. Если серия влезает
                # только без общей точки, отдельная пара связывает две серии.
                size = s.images_per_shot
                boundary = end - end % size
                if boundary > start + 1:
                    end = boundary
                elif (start + 1) % size == 0:
                    end = start + 2
            fragment = replace(
                candidate, candidate_id=part_id, images=images[start:end]
            )
            if end == len(images):
                current.append(fragment)
                left, space = limit - (end - start), rest
                break
            groups.append(replace(query, candidates=(fragment,)))
            start = end - 1
            part += 1
    groups.append(replace(query, candidates=tuple(current)))
    candidates = tuple(c for group in groups for c in group.candidates)
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise ValueError("Повтор ID кандидата или части плана")
    return BatchPlan(tuple(groups), candidates)


def _comparison(
    query: QwenInput, matches: tuple[Match, ...], shots: dict[str, str]
) -> str:
    observations = [
        {
            "id": m.candidate_id,
            "shot": shots[m.candidate_id],
            "role": m.role,
            "identity": m.identity,
            "evidence": m.evidence,
        }
        for m in matches
    ]
    return (
        "Сопоставь наблюдения с целевой репликой target целиком. Соседние строки — "
        "только контекст. Верни только sequences: последовательности из двух или "
        "более известных id в порядке показа с причиной reason. В ids "
        "нельзя повторять план shot, даже с разными id. Не меняй одиночные "
        "варианты и ядра. Если связей нет, верни пустой список sequences.\n"
        + _lines(query)
        + "\n"
        + json.dumps(observations, ensure_ascii=False, separators=(",", ":"))
    )


# @requirement REQ-SEL-007
def _priority(match: Match) -> tuple[int, bool]:
    confidence = {"supported": 2, "irrelevant": 1, "uncertain": 0}
    return confidence[match.identity], match.role == "direct"


# @requirement REQ-SEL-002
# @requirement REQ-MDL-009
def collect(plan: BatchPlan, results: tuple[Selection, ...]) -> Collected:
    if not plan.groups or len(plan.groups) != len(results):
        raise ValueError("Нужен проверенный ответ каждой группы")
    accepted: dict[tuple[str, Frames], Match] = {}
    moments: dict[str, tuple[str, Frames]] = {}
    sequences: list[Sequence] = []
    for group, result in zip(plan.groups, results, strict=True):
        by_id = {c.candidate_id: c for c in group.candidates}
        group_ids: set[str] = set()
        for match in result.matches:
            cid = match.candidate_id
            if cid not in by_id or cid in group_ids:
                raise ValueError(f"Неизвестный или повторный ID группы: {cid}")
            candidate = by_id[cid]
            frames = {i.frame for i in candidate.images}
            if match.core.start not in frames or match.core.end - 1 not in frames:
                raise ValueError(f"Ядро вне опорных кадров группы: {cid}")
            group_ids.add(cid)
            moment = (candidate.shot_id, match.core)
            moments[cid] = moment
            if moment not in accepted or _priority(match) > _priority(accepted[moment]):
                accepted[moment] = match
        for sequence in result.sequences:
            if not group_ids >= set(sequence.candidate_ids):
                raise ValueError("Неизвестный ID последовательности группы")
            sequences.append(sequence)
    # Более сильное наблюдение может прийти в следующей группе.
    # Переносим ссылки на победителей только после обработки всех групп.
    aliases = {cid: accepted[key].candidate_id for cid, key in moments.items()}
    resolved = tuple(
        replace(seq, candidate_ids=tuple(aliases[k] for k in seq.candidate_ids))
        for seq in sequences
    )
    matches = tuple(accepted.values())
    shots = {match.candidate_id: shot for (shot, _), match in accepted.items()}
    comparison = None
    if len(set(shots.values())) >= 2:
        query = plan.groups[0]
        comparison = _comparison(query, matches, shots)
        if _remaining(query, comparison) < 0:
            raise _overflow(query, "сравнение планов")
    return Collected(matches, comparison, shots, resolved)


def finish(collected: Collected, sequences: tuple[Sequence, ...]) -> Selection:
    unique: dict[tuple[str, ...], Sequence] = {}
    for sequence in collected.sequences + sequences:
        ids = sequence.candidate_ids
        if (
            len(ids) < 2
            or not collected.shots.keys() >= set(ids)
            or len({collected.shots[k] for k in ids}) != len(ids)
        ):
            raise ValueError(
                f"Неверные ID или повтор плана в последовательности: {ids}"
            )
        unique.setdefault(ids, sequence)
    return Selection(collected.matches, tuple(unique.values()))
