"""Shared isolated test fixtures for gemini-offload-mcp."""
from __future__ import annotations

from pathlib import Path
import pytest

from gemini_offload.config import (
    DEFAULT_LITE_MODELS,
    DEFAULT_STRONG_MODELS,
    ApiKeyConfig,
    Settings,
)


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        cache_dir=tmp_path / ".cache",
        keys=(
            ApiKeyConfig("key1", "TEST_FAKE_KEY_ONE_0001", "...0001"),
            ApiKeyConfig("key2", "TEST_FAKE_KEY_TWO_0002", "...0002"),
        ),
        strong_models=DEFAULT_STRONG_MODELS,
        lite_models=DEFAULT_LITE_MODELS,
        strong_rpd=20,
        lite_rpd=500,
        min_interval_sec=0.0,
        max_retries=6,
    )
