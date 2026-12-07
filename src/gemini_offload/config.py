"""Environment, API key discovery, and model-pool configuration for gemini-offload-mcp."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

DEFAULT_STRONG_MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash")
DEFAULT_LITE_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")

_PLACEHOLDER_PREFIXES = (
    "your_",
    "insert_",
    "put_",
    "changeme",
    "placeholder",
    "<",
)


@dataclass(frozen=True)
class ApiKeyConfig:
    """Safe metadata for a configured Gemini API key (never exposes raw secret)."""

    key_id: str
    value: str
    fingerprint: str


@dataclass(frozen=True)
class Settings:
    """Resolved runtime configuration for gemini-offload-mcp."""

    cache_dir: Path
    keys: tuple[ApiKeyConfig, ...]
    env_file_path: Path | None = None
    use_vertexai: bool | None = None
    strong_models: tuple[str, ...] = DEFAULT_STRONG_MODELS
    lite_models: tuple[str, ...] = DEFAULT_LITE_MODELS
    strong_rpd: int = 20
    lite_rpd: int = 500
    min_interval_sec: float = 2.0
    max_retries: int = 6
    request_timeout_sec: float = 240.0
    quota_state_path: Path = field(init=False)
    files_cache_path: Path = field(init=False)
    log_path: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "quota_state_path", self.cache_dir / "quota_state.json")
        object.__setattr__(self, "files_cache_path", self.cache_dir / "files_cache.json")
        object.__setattr__(self, "log_path", self.cache_dir / "gemini-offload.log")

    def models_for_tier(self, tier: str) -> tuple[str, ...]:
        if tier == "strong":
            return self.strong_models
        if tier == "lite":
            return self.lite_models
        raise ValueError(f"Invalid tier: {tier!r} (expected 'strong' or 'lite')")

    def rpd_for_tier(self, tier: str) -> int:
        if tier == "strong":
            return self.strong_rpd
        if tier == "lite":
            return self.lite_rpd
        raise ValueError(f"Invalid tier: {tier!r}")

    @classmethod
    def from_env(
        cls,
        env_file: str | Path | None = None,
        cache_dir: str | Path | None = None,
        override_keys: Sequence[str] | None = None,
        override_env: bool = False,
    ) -> "Settings":
        loaded_env = load_env_files(explicit_env_file=env_file, override=override_env)

        raw_cache = os.environ.get("GEMINI_OFFLOAD_CACHE_DIR", "").strip()
        resolved_cache = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir
            else Path(raw_cache or (Path.home() / ".cache" / "gemini-offload")).expanduser().resolve()
        )

        raw_keys = list(override_keys) if override_keys is not None else collect_api_keys_from_environ()
        keys = tuple(_build_key_config(f"key{idx}", raw) for idx, raw in enumerate(raw_keys, start=1))

        strong_models = _parse_csv_env("GEMINI_OFFLOAD_STRONG_MODELS", DEFAULT_STRONG_MODELS)
        lite_models = _parse_csv_env("GEMINI_OFFLOAD_LITE_MODELS", DEFAULT_LITE_MODELS)

        return cls(
            cache_dir=resolved_cache,
            keys=keys,
            env_file_path=loaded_env,
            use_vertexai=_parse_optional_bool_env("GEMINI_OFFLOAD_USE_VERTEXAI"),
            strong_models=strong_models,
            lite_models=lite_models,
            strong_rpd=_parse_int_env("GEMINI_OFFLOAD_STRONG_RPD", 20, minimum=1),
            lite_rpd=_parse_int_env("GEMINI_OFFLOAD_LITE_RPD", 500, minimum=1),
            min_interval_sec=_parse_float_env("GEMINI_OFFLOAD_MIN_INTERVAL_SEC", 2.0, minimum=0.0),
            max_retries=_parse_int_env("GEMINI_OFFLOAD_MAX_RETRIES", 6, minimum=1),
            request_timeout_sec=_parse_float_env("GEMINI_OFFLOAD_REQUEST_TIMEOUT_SEC", 240.0, minimum=5.0),
        )


def resolve_candidate_env_paths(explicit_env_file: str | Path | None = None) -> list[Path]:
    """Return candidate .env paths in precedence order."""
    candidates: list[Path] = []
    if explicit_env_file:
        candidates.append(Path(explicit_env_file).expanduser())
    env_override = os.environ.get("GEMINI_OFFLOAD_ENV_FILE", "").strip()
    if env_override:
        candidates.append(Path(env_override).expanduser())
    candidates.append(Path.cwd() / ".env")
    candidates.append(Path.home() / ".config" / "gemini-offload" / ".env")
    return candidates


def load_env_files(
    explicit_env_file: str | Path | None = None,
    override: bool = False,
) -> Path | None:
    """Load the first existing .env file from candidate locations."""
    for candidate in resolve_candidate_env_paths(explicit_env_file):
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=override)
            return candidate.resolve()
    return None


def is_vertex_key(api_key: str, override: bool | None = None) -> bool:
    """Return True only when Vertex AI mode is explicitly enabled via GEMINI_OFFLOAD_USE_VERTEXAI=true."""
    if override is not None:
        return override
    return False


def _is_valid_key(raw: str) -> bool:
    cleaned = raw.strip().strip('"').strip("'")
    if not cleaned:
        return False
    lower = cleaned.lower()
    if any(lower.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return False
    if lower in {"none", "null", "empty", "todo", "xxx"}:
        return False
    return True


def collect_api_keys_from_environ() -> list[str]:
    """Collect deduplicated Gemini keys from GEMINI_API_KEYS, GEMINI_API_KEY_1..N, and GEMINI_API_KEY."""
    found: list[str] = []

    csv_keys = os.environ.get("GEMINI_API_KEYS", "")
    if csv_keys.strip():
        for part in csv_keys.split(","):
            val = part.strip()
            if _is_valid_key(val) and val not in found:
                found.append(val)

    numbered: list[tuple[int, str]] = []
    for name, val in os.environ.items():
        m = re.fullmatch(r"GEMINI_API_KEY_(\d+)", name)
        if m and _is_valid_key(val):
            numbered.append((int(m.group(1)), val.strip()))
    for _, val in sorted(numbered, key=lambda item: item[0]):
        if val not in found:
            found.append(val)

    single = os.environ.get("GEMINI_API_KEY", "").strip()
    if _is_valid_key(single) and single not in found:
        found.append(single)

    return found


def _build_key_config(key_id: str, value: str) -> ApiKeyConfig:
    fp = f"...{value[-4:]}" if len(value) >= 8 else "***"
    return ApiKeyConfig(key_id=key_id, value=value, fingerprint=fp)


def _parse_csv_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    items = tuple(p.strip() for p in raw.split(",") if p.strip())
    return items or default


def _parse_int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _parse_float_env(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _parse_optional_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes"}:
        return True
    if raw in {"0", "false", "no"}:
        return False
    return None
