from dataclasses import replace
from unittest.mock import patch

import pytest

from backend.contracts import AnalysisSettings, Runtime
from backend.models.catalog import CANDIDATES
from backend.models.profiles import default_settings, runtime


# @verifies REQ-MDL-004
def test_first_build() -> None:
    assert default_settings() == AnalysisSettings(
        CANDIDATES[1].model, 512, "dense", 3, 12, 8192, 1536, 0, 1, 0xFFFFFFFF
    )


# @verifies REQ-MDL-002
# @verifies REQ-RUN-001
def test_exact_runtime_without_installation() -> None:
    with (
        patch("backend.models._directory") as storage,
        patch("backend.models.build_opener") as network,
    ):
        for pair in CANDIDATES:
            for sampling in ("fixed", "dense"):
                settings = replace(
                    default_settings(), model=pair.model, sampling=sampling
                )
                assert runtime(settings) == Runtime(
                    pair.model, pair.language, pair.mmproj, "b13604-eab7ba7ff"
                )
            other = replace(pair.model, revision="main")
            with pytest.raises(ValueError, match="main"):
                runtime(replace(default_settings(), model=other))
        storage.assert_not_called()
        network.assert_not_called()


# @verifies REQ-MDL-005
def test_invalid_profile() -> None:
    settings = default_settings()
    with pytest.raises(ValueError, match="uniform"):
        runtime(replace(settings, sampling="uniform"))
    with pytest.raises(ValueError, match="reply_tokens=8192"):
        runtime(replace(settings, reply_tokens=settings.context_tokens))
