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

NARRATIVE_KINDS = ("review", "verification", "correction")
DRAFT_CHECKS = ("draftReview", "draftVerification")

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
        read: dict[str, Any] = {}
        if "claimFrame" in fields:
            frame = fields.pop("claimFrame")
            if (
                not isinstance(frame, dict)
                or set(frame) != {"paragraph", "claim", "sourceId", "frameId"}
                or any(
                    type(frame[k]) is not int or frame[k] < 1
                    for k in ("paragraph", "claim")
                )
            ):
                raise ValueError("Неверный адрес кадра утверждения.")
            for key in ("sourceId", "frameId"):
                text(dict(frame), key)
            read["claimFrame"] = frame
        return Request(text(fields, "insightId"), read)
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
    if kind in NARRATIVE_KINDS and "narrativeId" not in fields:
        raise ValueError("Для отчёта нужен пересказ.")
    if kind in DRAFT_CHECKS:
        if {"narrativeId", "continuityId"} & fields.keys():
            raise ValueError("Для проверки варианта укажите только его источники.")
        options["draftId"] = text(fields, "draftId")
    if kind in ("verification", "draftVerification", "correction"):
        options["reportId"] = text(fields, "reportId")
        options["claimId"] = text(fields, "claimId")
        if kind != "correction":
            visual = fields.pop("visual", None)
            if not isinstance(visual, bool):
                raise ValueError("Укажите способ проверки.")
            options["visual"] = visual
        else:
            options["verificationId"] = text(fields, "verificationId")
            if fields.pop("accept", None) is not True:
                raise ValueError("Подтвердите создание исправленного варианта.")
    if kind in ("facts", "review", "verification", *DRAFT_CHECKS):
        if "target" in fields:
            options["target"] = targets({"audit": fields.pop("target")}, {"audit"})[
                "audit"
            ]
        if kind == "facts" and "speakersId" in fields:
            options["speakersId"] = text(fields, "speakersId")
    elif kind == "draft":
        if "draftGoal" in fields:
            from backend.generation.draft_selection import options as draft_options

            options["draftGoal"] = draft_options(fields.pop("draftGoal"))
        options["modelsForDraft"] = targets(
            fields.pop("modelsForDraft", {}),
            scene_commands.STAGES | narrative_commands.STAGES,
        )
    elif kind not in ("speakers", "correction"):
        raise ValueError("Неизвестный вид анализа.")
    if kind in (*NARRATIVE_KINDS, "draft", *DRAFT_CHECKS):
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


def binding(inputs: Inputs, saved: dict[str, Any], record: dict[str, Any]) -> str:
    draft = record["summary"]["kind"] in DRAFT_CHECKS
    data = [
        inputs.story,
        inputs.speech,
        inputs.analysis
        if not draft or "draftAnalysisId" in record["summary"]
        else None,
        None if draft else inputs.narrative,
        saved,
        record["summary"],
        record["answer"],
    ]
    return sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


# @requirement REQ-FACT-008
def story_binding(
    choice: Selection, saved: dict[str, Any], record: dict[str, Any]
) -> str:
    # Сцены и обычный пересказ не входят в область версии хронологии.
    return sha256(
        json.dumps(
            [
                prefix(choice, False),
                record["summary"],
                record["answer"],
                saved.get("speakers"),
                saved.get("memory", {}).get("storyDigest"),
            ],
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()


def records(
    choice: Selection,
    identity: str | None,
    *,
    chronology_only: bool = False,
    inputs: Inputs | None = None,
    required_kind: str | None = None,
    reader_stop: Event | None = None,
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
        if (
            "draftAnalysisId" in summary
            and summary["draftAnalysisId"] != choice.scenes.analysis_id
        ):
            continue
        if required_kind and summary["kind"] != required_kind:
            continue
        if (
            key
            == prefix(choice, summary["kind"] in NARRATIVE_KINDS) + summary["insightId"]
        ):
            sources = None
            if (
                identity
                and summary["kind"] in ("facts", "draft")
                and (
                    "storyBinding" in record
                    or "story" in record["answer"]
                    or "storyDigest" in record["answer"]
                )
            ):
                from backend.generation.story_memory import checked

                inputs = inputs or choice.inputs()
                if inputs is None:
                    raise ValueError("Нет источников истории.")
                if summary["kind"] == "facts" and "memoryId" in summary:
                    raise ValueError("Память не может зависеть от другой памяти.")
                sources = dependencies(choice, summary, inputs)
                if record.get("storyBinding") != story_binding(choice, sources, record):
                    raise ValueError("Изменились версия или содержание истории.")
                if (
                    summary["kind"] == "facts"
                    and checked(record["answer"], identity, inputs.story, inputs.speech)
                    is None
                ):
                    raise ValueError("Нет истории выбранной памяти.")
            if (
                identity
                and summary["kind"] in (*NARRATIVE_KINDS, *DRAFT_CHECKS)
                and (
                    "binding" in record or summary["kind"] != "review" or required_kind
                )
            ):
                inputs = inputs or choice.inputs()
                if not inputs:
                    raise ValueError("Нет источников проверки.")
                saved = dependencies(choice, summary, inputs)
                if record.get("binding") != binding(inputs, saved, record):
                    raise ValueError("Изменились источники или содержание проверки.")
                if (
                    summary["kind"] == "verification"
                    and not required_kind
                    and record["answer"].get("proposal")
                ):
                    from backend.generation.recap_correction import usable

                    # Скрываем устаревшую замену при показе. Связь уже
                    # сохранённого варианта проверяется по исходной записи.
                    assert inputs.narrative is not None
                    answer = record["answer"]
                    if not usable(
                        inputs.narrative, answer, saved["rows"], inputs.speech
                    ):
                        record = {
                            **record,
                            "answer": {
                                **answer,
                                "proposal": None,
                                "judgement": {**answer["judgement"], "quoteId": ""},
                            },
                        }
            if identity and summary["kind"] == "draft" and not chronology_only:
                from backend.generation.fact_draft import validate_draft
                from backend.generation.narrative import _links
                from backend.generation.scenes import validate_scenes

                inputs = inputs or choice.inputs()
                if inputs is None:
                    raise ValueError("Нет источников варианта.")
                answer = record["answer"]
                linked = (
                    "claimsVersion" in summary
                    or "claimsVersion" in answer
                    or any("claims" in p for p in answer["recap"])
                )
                if linked and (
                    "selection" not in answer
                    or any(
                        type(row.get("claimsVersion")) is not int
                        or row["claimsVersion"] != 1
                        for row in (answer, summary)
                    )
                ):
                    raise ValueError("Неверная версия утверждений.")
                analysis = None
                if "draftAnalysisId" in summary:
                    _, current = choice.scenes.check(with_edits=True)
                    if not current:
                        raise ValueError("Нет выбранного разбора.")
                    analysis = dict(current)
                if "selection" in answer:
                    if (
                        type(summary.get("selectionVersion")) is not int
                        or summary["selectionVersion"] != 1
                        or not {"memoryId", "facts", "storyDigest"} <= answer.keys()
                    ):
                        raise ValueError("Неверная версия отбора.")
                elif {
                    "draftGoal",
                    "selectionVersion",
                    "draftAnalysisId",
                } & summary.keys():
                    raise ValueError("Нет версии отбора.")
                if "facts" not in answer and "memoryId" not in answer:
                    # Прежний формат не содержит ссылок на отдельные факты.
                    scenes = validate_scenes(answer["scenes"], inputs.story)
                    _links(answer["links"], len(scenes))
                else:
                    validate_draft(
                        answer,
                        summary["memoryId"],
                        (sources or dependencies(choice, summary, inputs))["memory"],
                        inputs.story,
                        inputs.speech,
                        reader_stop or Event(),
                        analysis,
                        summary.get("draftGoal", {}) if "selection" in answer else None,
                    )
            yield record


# @requirement REQ-FACT-008
# @requirement REQ-REV-004
def dependencies(
    choice: Selection, options: dict[str, Any], inputs: Inputs | None = None
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field, kind, argument in (
        ("memoryId", "facts", "memory"),
        ("speakersId", "speakers", "speakers"),
    ):
        if field not in options:
            continue
        record = next(
            records(
                choice,
                options[field],
                chronology_only=True,
                required_kind=kind,
                inputs=inputs,
            ),
            None,
        )
        if record is None or record["summary"]["kind"] != kind:
            raise ValueError("Анализ не соответствует выбранной хронологии или виду.")
        result[argument] = record["answer"]
        if options.get("kind") == "draft" and kind == "facts":
            result["memoryId"] = record["summary"]["insightId"]
        if options.get("kind") == "facts" and kind == "speakers":
            result["profiles"] = record["summary"].get("voiceModel") == "profiles"
    # @requirement REQ-FACT-008
    if options.get("kind") in DRAFT_CHECKS:
        draft = next(
            records(choice, options["draftId"], inputs=inputs, required_kind="draft"),
            None,
        )
        if (
            not draft
            or draft["summary"].get("memoryId") != options["memoryId"]
            or draft["summary"].get("claimsVersion") != 1
        ):
            raise ValueError("Нет варианта с утверждениями для выбранной памяти.")
        if "insightId" in options and options.get("draftAnalysisId") != draft[
            "summary"
        ].get("draftAnalysisId"):
            raise ValueError("Отчёт другого разбора.")
        result["draft"] = draft
    if options.get("kind") in ("verification", "draftVerification", "correction"):
        report = next(
            records(
                choice,
                options["reportId"],
                inputs=inputs,
                required_kind="draftReview" if "draft" in result else "review",
            ),
            None,
        )
        if (
            not report
            or report["summary"]["memoryId"] != options["memoryId"]
            or report["summary"].get("draftId") != options.get("draftId")
        ):
            raise ValueError("Отчёт другой версии или памяти.")
        rows = report["answer"]["rows"]
        matches = [r for r in rows if r.get("claimId") == options["claimId"]]
        if len(matches) != 1:
            raise ValueError("Нет такого утверждения в отчёте.")
        result.update(rows=rows, row=matches[0])
        if options["kind"] == "correction":
            check = next(
                records(
                    choice,
                    options["verificationId"],
                    inputs=inputs,
                    required_kind="verification",
                ),
                None,
            )
            if not check or any(
                check["summary"][k] != options[k]
                for k in ("claimId", "memoryId", "reportId")
            ):
                raise ValueError("Перепроверка другого утверждения.")
            result["verification"] = check["answer"]
    return result


def generate(
    choice: Selection,
    inputs: Inputs,
    options: dict[str, Any],
    saved: dict[str, Any],
    stop: Event,
    progress: Callable[[int, int], None],
    *,
    memory_id: str | None = None,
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
                choice.scenes.source.models.get("events")
                if options["voiceModel"] == "community"
                else None,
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
            memory_id=memory_id,
            **extra,
        )
    if options["kind"] == "draftReview":
        from backend.generation.draft_review import generate

        return generate(
            story,
            speech,
            saved["draft"]["answer"],
            saved["memory"],
            options["target"],
            stop,
            progress,
        )
    if options["kind"] in ("verification", "draftVerification"):
        from backend.generation.claim_recheck import verify

        analysis = inputs.analysis
        narrative = inputs.narrative
        if options["kind"] == "draftVerification":
            analysis = narrative = saved["draft"]["answer"]
        assert analysis is not None and narrative is not None
        return verify(
            choice.project,
            story,
            speech,
            dict(analysis),
            narrative,
            saved["memory"],
            saved["rows"],
            saved["row"],
            options["visual"],
            options["target"],
            stop,
            progress,
        )
    if options["kind"] == "correction":
        from backend.generation.recap_correction import corrected

        assert inputs.narrative is not None
        return corrected(
            inputs.narrative, saved["verification"], saved["rows"], inputs.speech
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
    draft_args: dict[str, Any] = {}
    if "draftGoal" in options:
        draft_args["goal"] = options["draftGoal"]
    if "story" in saved["memory"] and inputs.analysis:
        draft_args["analysis"] = dict(inputs.analysis)
    return generate_draft(
        story,
        speech,
        saved["memory"],
        options["modelsForDraft"],
        stop,
        progress,
        saved["memoryId"],
        **draft_args,
    )
