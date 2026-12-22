"""Параметры проекта и идентичность рантайма без обращения к весам."""

from backend.contracts import AnalysisSettings, Runtime
from backend.models.catalog import QWEN_4B, QWEN_8B
from backend.project import validate_settings


# @requirement REQ-MDL-004
def default_settings() -> AnalysisSettings:
    return AnalysisSettings(
        model=QWEN_8B.model,
        image_long_side_px=512,
        sampling="dense",
        images_per_shot=3,
        max_images_per_request=12,
        context_tokens=8192,
        reply_tokens=1536,
        temperature=0,
        top_p=1,
        # S02 не задаёт seed: LLAMA_DEFAULT_SEED (не влияет при temperature=0).
        seed=0xFFFFFFFF,
    )


# @requirement REQ-MDL-002
# @requirement REQ-RUN-001
def runtime(settings: AnalysisSettings) -> Runtime:
    # @requirement REQ-MDL-005
    validate_settings(settings, for_search=True)
    for pair in (QWEN_4B, QWEN_8B):
        if settings.model == pair.model:
            return Runtime(pair.model, pair.language, pair.mmproj, "b13604-eab7ba7ff")
    raise ValueError(f"Модель или ревизия не проверена с b13604: {settings.model}")
