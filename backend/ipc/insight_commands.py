"""Анализы хронологии и ссылки на их сохранённые результаты."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from threading import Event
from typing import TYPE_CHECKING, Any

from backend.cache.files import Files
from backend.inference.local_api import targets
from backend.ipc import narrative_commands, scene_commands

if TYPE_CHECKING:
    from backend.ipc.recheck_commands import Inputs, Selection


def text(fields: dict[str, object], name: str) -> str:
    value = fields.pop(name, None)
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"Укажите {name}")
    return value


@dataclass(frozen=True)
class Request:
    identity: str | None
    options: dict[str, Any]


def request(fields: dict[str, object], method: str) -> Request | None:
    if method == "insights":
        return Request(None, {})
    if method == "insight":
        return Request(text(fields, "insightId"), {})
    if method != "generateInsight":
        return None
    kind = text(fields, "kind")
    options: dict[str, Any] = {"kind": kind, "target": None}
    # @requirement REQ-FACT-006
    if "voiceModel" in fields:
        model = fields.pop("voiceModel")
        if kind != "speakers" or model not in (
            "wespeaker",
            "profiles",
            "tracks",
            "community",
        ):
            raise ValueError("Неверная модель для сопоставления голосов.")
        options["voiceModel"] = model
    if kind in ("facts", "review"):
        if "target" in fields:
            options["target"] = targets({"audit": fields.pop("target")}, {"audit"})[
                "audit"
            ]
        if kind == "facts" and "speakersId" in fields:
            options["speakersId"] = text(fields, "speakersId")
        if kind == "review" and "narrativeId" not in fields:
            raise ValueError("Для отчёта нужен пересказ.")
    elif kind == "draft":
        options["modelsForDraft"] = targets(
            fields.pop("modelsForDraft", {}),
            scene_commands.STAGES | narrative_commands.STAGES,
        )
    elif kind != "speakers":
        raise ValueError("Неизвестный вид анализа.")
    if kind in ("review", "draft"):
        options["memoryId"] = text(fields, "memoryId")
    return Request(None, options)


def question_options(fields: dict[str, object], visual: bool) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for key in ("memoryId", "speakersId"):
        if key in fields:
            options[key] = text(fields, key)
    for key in ("independent", "detail"):
        if key in fields:
            flag = fields.pop(key)
            if not isinstance(flag, bool):
                raise ValueError(f"Неверный флаг {key}")
            options["withDetail" if key == "detail" else key] = flag
    if options.get("withDetail") and not visual:
        raise ValueError("Для детали нужна проверка с кадрами.")
    if "region" in fields:
        region = fields.pop("region")
        if not options.get("withDetail"):
            raise ValueError("Для выбора области включите детализацию.")
        if region is None:
            return options
        if (
            not isinstance(region, dict)
            or region.keys() != {"x", "y", "width", "height"}
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in region.values())
            or not region["width"]
            or not region["height"]
            or region["x"] + region["width"] > 1
            or region["y"] + region["height"] > 1
        ):
            raise ValueError("Неверная область кадра.")
        options["region"] = region
    return options


# @requirement REQ-FACT-008
def prefix(choice: Selection, review: bool) -> str:
    source = choice.scenes.source
    versions = [choice.film, source.key, source.dialogue_id]
    if review:
        if not choice.narrative:
            raise ValueError("Нет пересказа для отчёта.")
        versions.extend([choice.narrative.key, choice.narrative_id])
    return "insight-" + sha256(json.dumps(versions).encode()).hexdigest()[:32]


def records(
    choice: Selection,
    identity: str | None,
    *,
    chronology_only: bool = False,
    inputs: Inputs | None = None,
) -> Iterator[dict[str, Any]]:
    files = Files(choice.project)
    files.index()
    prefixes = [prefix(choice, False)]
    if choice.narrative and not chronology_only:
        prefixes.append(prefix(choice, True))
    for key in sorted(files.keys("insight")):
        if not any(
            key == p + identity if identity else key.startswith(p) for p in prefixes
        ):
            continue
        data = files.get(key)
        if data is None:
            continue
        record = json.loads(data)
        summary = record["summary"]
        if key == prefix(choice, summary["kind"] == "review") + summary["insightId"]:
            if identity and summary["kind"] == "draft" and not chronology_only:
                from backend.generation.fact_draft import validate_draft
                from backend.generation.narrative import _links
                from backend.generation.scenes import validate_scenes

                inputs = inputs or choice.inputs()
                if inputs is None:
                    raise ValueError("Нет источников варианта.")
                answer = record["answer"]
                if "facts" not in answer and "memoryId" not in answer:
                    # Прежний формат не содержит ссылок на отдельные факты.
                    scenes = validate_scenes(answer["scenes"], inputs.story)
                    _links(answer["links"], len(scenes))
                else:
                    validate_draft(
                        answer,
                        summary["memoryId"],
                        dependencies(choice, summary)["memory"],
                        inputs.story,
                        inputs.speech,
                        Event(),
                    )
            yield record


# @requirement REQ-FACT-008
# @requirement REQ-REV-004
def dependencies(choice: Selection, options: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for field, kind, argument in (
        ("memoryId", "facts", "memory"),
        ("speakersId", "speakers", "speakers"),
    ):
        if field not in options:
            continue
        record = next(records(choice, options[field], chronology_only=True), None)
        if record is None or record["summary"]["kind"] != kind:
            raise ValueError("Анализ не соответствует выбранной хронологии или виду.")
        result[argument] = record["answer"]
        if options.get("kind") == "draft" and kind == "facts":
            result["memoryId"] = record["summary"]["insightId"]
        if options.get("kind") == "facts" and kind == "speakers":
            result["profiles"] = record["summary"].get("voiceModel") == "profiles"
    return result


def generate(
    choice: Selection,
    inputs: Inputs,
    options: dict[str, Any],
    saved: dict[str, Any],
    stop: Event,
    progress: Callable[[int, int], None],
) -> dict[str, Any]:
    story, speech = inputs.story, inputs.speech
    if options["kind"] == "speakers":
        # @requirement REQ-FACT-011
        if options.get("voiceModel") in ("tracks", "community"):
            from backend.generation import voice_map
            from backend.generation.recheck_frames import catalogue

            if story["transcriptId"] != speech["transcriptId"]:
                raise ValueError("Расшифровка не соответствует хронологии.")
            rows = voice_map.analyze(
                choice.project,
                speech,
                catalogue(choice.project, story),
                options["voiceModel"],
                stop,
                progress,
            )
            return {"speakers": rows}

        from backend.generation.speakers import generate_speakers

        return generate_speakers(
            choice.project,
            story,
            speech,
            stop,
            progress,
            wespeaker=options.get("voiceModel") == "wespeaker",
            profiles=options.get("voiceModel") == "profiles",
        )
    if options["kind"] == "facts":
        from backend.generation.facts import generate_facts

        # @requirement REQ-FACT-008
        # @requirement REQ-FACT-006
        speakers = saved.get("speakers")
        if "speakersId" in options and speakers is None:
            raise ValueError("Нет выбранного анализа голосов.")
        extra: dict[str, Any] = {}
        if story.get("mode") == "characters":
            from backend.cast import store

            if speakers is None:
                (version, faces), voices = store.story_sources(choice.project, speech)
            else:
                version, faces = store.annotations(choice.project)
                voices = None
            if version != story.get("castId"):
                raise ValueError("Каталог персонажей хронологии изменился.")
            extra["faces"] = faces
            if speakers is None:
                if "voiceModel" in story and (
                    not voices or voices.model != story["voiceModel"]
                ):
                    raise ValueError("Сопоставление голосов хронологии изменилось.")
                if voices:
                    speakers = {
                        "fromCast": True,
                        "speakers": list(voices.sources.values()),
                    }
        if any(e.get("frames") for e in story["events"]) or any(
            r.get("frameIds") for r in (speakers or {}).get("speakers", [])
        ):
            from backend.generation.fact_roles import FrameGrid
            from backend.generation.story_frames import _time_ms
            from backend.project.admission import admit

            video = admit(choice.project, stop)

            def frame_time(key: str) -> int:
                i = int(key[1:])
                if key != f"f{i}" or not 0 <= i < len(video.pts):
                    raise ValueError("Нет кадра в выбранном MKV.")
                return _time_ms(video, i)

            extra["frame_time"] = frame_time
            extra["grid"] = FrameGrid(
                len(video.pts),
                max(1, round(video.film.source.fps / 12)),
                saved.get("profiles", False),
            )
        return generate_facts(
            story,
            speech,
            options["target"],
            stop,
            progress,
            speakers=speakers,
            **extra,
        )
    if options["kind"] == "review":
        from backend.generation.fact_review import generate_review

        assert inputs.analysis is not None and inputs.narrative is not None
        return generate_review(
            story,
            speech,
            dict(inputs.analysis),
            inputs.narrative,
            saved["memory"],
            options["target"],
            stop,
            progress,
        )
    from backend.generation.fact_draft import generate_draft

    if not saved.get("memoryId") or saved["memoryId"] != options["memoryId"]:
        raise ValueError("Не совпадает версия памяти.")
    return generate_draft(
        story,
        speech,
        saved["memory"],
        options["modelsForDraft"],
        stop,
        progress,
        saved["memoryId"],
    )
