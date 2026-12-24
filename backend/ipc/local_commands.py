"""Назначения этапов и диагностика без открытого проекта."""

import json
from hashlib import sha256
from typing import TypedDict

from backend.inference import local_api

type Models = dict[str, local_api.Target]


class Options(TypedDict, total=False):
    models: Models


# @requirement REQ-LLM-002
def options(models: Models) -> Options:
    return {"models": models} if models else {}


# @requirement REQ-LLM-003
def variant_key(kind: str, identity: bytes, models: Models) -> str:
    if models:
        identity += b"\0" + json.dumps(models, sort_keys=True).encode()
    return kind + "-" + sha256(identity).hexdigest()


# @requirement REQ-LLM-001
def execute(method: str, params: dict[str, object]) -> dict[str, object]:
    if method == "localModels":
        url = params.get("baseUrl")
        if len(params) != 1 or not isinstance(url, str):
            raise ValueError("Укажите адрес локального сервера")
        return {"models": local_api.list_models(url)}
    vision = params.get("vision")
    if params.keys() != {"target", "vision"} or not isinstance(vision, bool):
        raise ValueError("Укажите модель и необходимость проверки изображений")
    target = local_api.targets({"target": params["target"]}, {"target"})["target"]
    local_api.probe(target, vision)
    return {"ok": True}
