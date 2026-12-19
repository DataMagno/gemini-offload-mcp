"""Environment, API key discovery, and model-pool configuration for gemini-offload-mcp."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Sequence

from dotenv import dotenv_values

DEFAULT_STRONG_MODELS = ("gemini-helium", "gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash")
DEFAULT_LITE_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")

_PLACEHOLDER_PREFIXES = (
    "your_",
    "insert_",
    "put_",
    "changeme",
    "placeholder",
    "<",
)
_EXCLUDED_NAMED_KEY_SUFFIXES = frozenset({"ORDER", "ROTATION", "MODE", "FILE", "PATH"})
_LIST_KEY_VARS = ("GEMINI_API_KEYS", "GEMINI_OFFLOAD_API_KEYS")

_DOTENV_LOCK = threading.Lock()
_DOTENV_MANAGED: dict[str, str | None] = {}


@dataclass(frozen=True)
class ApiKeyConfig:
    """Safe metadata for a configured Gemini API key (never exposes raw secret)."""

    key_id: str
    value: str
    fingerprint: str
    source: str = ""
    key_hash: str = ""

    def __post_init__(self) -> None:
        if not self.key_hash:
            digest = hashlib.sha256(self.value.encode("utf-8")).hexdigest()[:12]
            object.__setattr__(self, "key_hash", digest)


@dataclass(frozen=True)
class ImageSettings:
    """Configuration for the draft -> pick -> render image pipeline."""

    image_dir: Path | None = None
    agy_bin: str = "agy"
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = field(default="", repr=False)
    flux_model: str = "@cf/black-forest-labs/flux-1-schnell"
    flux_steps: int = 4
    draft_count: int = 20
    block_fraction: float = 0.05
    min_remaining: float = 0.02
    bucket_id: str = "gemini-weekly"
    timeout_sec: float = 300.0
    review: bool = True
    notify_cmd: str = ""
    max_retries: int = 1

    @property
    def flux_enabled(self) -> bool:
        """Drafting needs both Cloudflare credentials; without them only agy is usable."""
        return bool(self.cloudflare_account_id and self.cloudflare_api_token)


@dataclass(frozen=True)
class Settings:
    """Resolved runtime configuration for gemini-offload-mcp."""

    cache_dir: Path
    keys: tuple[ApiKeyConfig, ...]
    env_file_path: Path | None = None
    use_vertexai: bool | None = None
    key_order: Literal["newest_first", "oldest_first"] = "newest_first"
    strong_models: tuple[str, ...] = DEFAULT_STRONG_MODELS
    lite_models: tuple[str, ...] = DEFAULT_LITE_MODELS
    strong_rpd: int = 20
    lite_rpd: int = 500
    min_interval_sec: float = 2.0
    max_retries: int = 6
    request_timeout_sec: float = 240.0
    image: ImageSettings = field(default_factory=ImageSettings)
    quota_state_path: Path = field(init=False)
    files_cache_path: Path = field(init=False)
    log_path: Path = field(init=False)
    image_budget_path: Path = field(init=False)
    image_ledger_path: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "quota_state_path", self.cache_dir / "quota_state.json")
        object.__setattr__(self, "files_cache_path", self.cache_dir / "files_cache.json")
        object.__setattr__(self, "log_path", self.cache_dir / "gemini-offload.log")
        image = self.image
        if image.image_dir is None:
            image = replace(image, image_dir=self.cache_dir / "images")
        object.__setattr__(self, "image", image)
        object.__setattr__(self, "image_budget_path", self.cache_dir / "image_budget.json")
        object.__setattr__(self, "image_ledger_path", image.image_dir / "ledger.jsonl")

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
        loaded_env, env_var_order = load_env_files_with_order(
            explicit_env_file=env_file,
            override=override_env,
        )

        raw_cache = os.environ.get("GEMINI_OFFLOAD_CACHE_DIR", "").strip()
        resolved_cache = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir
            else Path(raw_cache or (Path.home() / ".cache" / "gemini-offload")).expanduser().resolve()
        )

        if override_keys is not None:
            keys = tuple(
                _build_key_config(f"key{idx}", _clean_key(raw), source=f"override[{idx}]")
                for idx, raw in enumerate(override_keys, start=1)
                if _is_valid_key(raw)
            )
        else:
            keys = tuple(collect_api_key_configs_from_environ(env_var_order=env_var_order))

        strong_models = _parse_csv_env("GEMINI_OFFLOAD_STRONG_MODELS", DEFAULT_STRONG_MODELS)
        lite_models = _parse_csv_env("GEMINI_OFFLOAD_LITE_MODELS", DEFAULT_LITE_MODELS)
        key_order = _parse_key_order_env("GEMINI_OFFLOAD_KEY_ORDER")
        raw_max_retries = os.environ.get("GEMINI_OFFLOAD_MAX_RETRIES", "").strip()
        default_retries = max(6, len(keys) * 2)

        return cls(
            cache_dir=resolved_cache,
            keys=keys,
            env_file_path=loaded_env,
            use_vertexai=_parse_optional_bool_env("GEMINI_OFFLOAD_USE_VERTEXAI"),
            key_order=key_order,
            strong_models=strong_models,
            lite_models=lite_models,
            strong_rpd=_parse_int_env("GEMINI_OFFLOAD_STRONG_RPD", 20, minimum=1),
            lite_rpd=_parse_int_env("GEMINI_OFFLOAD_LITE_RPD", 500, minimum=1),
            min_interval_sec=_parse_float_env("GEMINI_OFFLOAD_MIN_INTERVAL_SEC", 2.0, minimum=0.0),
            max_retries=(
                _parse_int_env("GEMINI_OFFLOAD_MAX_RETRIES", default_retries, minimum=1)
                if raw_max_retries
                else default_retries
            ),
            request_timeout_sec=_parse_float_env("GEMINI_OFFLOAD_REQUEST_TIMEOUT_SEC", 240.0, minimum=5.0),
            image=_parse_image_settings(resolved_cache),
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


def load_env_files_with_order(
    explicit_env_file: str | Path | None = None,
    override: bool = False,
) -> tuple[Path | None, list[str]]:
    """Load the first existing .env file, reconcile removed keys when overriding, and preserve line order."""
    chosen: Path | None = None
    for candidate in resolve_candidate_env_paths(explicit_env_file):
        if candidate.is_file():
            chosen = candidate.resolve()
            break

    with _DOTENV_LOCK:
        if chosen is None:
            if override:
                for old_k in list(_DOTENV_MANAGED):
                    orig = _DOTENV_MANAGED.pop(old_k)
                    if orig is None:
                        os.environ.pop(old_k, None)
                    else:
                        os.environ[old_k] = orig
            return None, []

        raw_values = dotenv_values(chosen)
        parsed = {k: v for k, v in raw_values.items() if v is not None}

        if override:
            for old_k in list(_DOTENV_MANAGED):
                if old_k not in parsed:
                    orig = _DOTENV_MANAGED.pop(old_k)
                    if orig is None:
                        os.environ.pop(old_k, None)
                    else:
                        os.environ[old_k] = orig
            for k, v in parsed.items():
                if k not in _DOTENV_MANAGED:
                    _DOTENV_MANAGED[k] = os.environ.get(k)
                os.environ[k] = v
        else:
            for k, v in parsed.items():
                if k not in os.environ:
                    _DOTENV_MANAGED.setdefault(k, None)
                    os.environ[k] = v

        return chosen, list(parsed.keys())


def load_env_files(
    explicit_env_file: str | Path | None = None,
    override: bool = False,
) -> Path | None:
    """Load the first existing .env file from candidate locations."""
    chosen, _ = load_env_files_with_order(explicit_env_file=explicit_env_file, override=override)
    return chosen


def is_vertex_key(api_key: str, override: bool | None = None) -> bool:
    """Return True only when Vertex AI mode is explicitly enabled via GEMINI_OFFLOAD_USE_VERTEXAI=true."""
    if override is not None:
        return override
    return False


def _clean_key(raw: str) -> str:
    return raw.strip().strip('"').strip("'")


def _is_valid_key(raw: str) -> bool:
    cleaned = _clean_key(raw)
    if not cleaned:
        return False
    lower = cleaned.lower()
    if any(lower.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return False
    if lower in {"none", "null", "empty", "todo", "xxx"}:
        return False
    return True


def _split_key_list(raw: str) -> list[str]:
    return [_clean_key(part) for part in re.split(r"[,;\r\n]+", raw) if part.strip()]


def collect_api_key_configs_from_environ(
    env_var_order: Sequence[str] | None = None,
) -> list[ApiKeyConfig]:
    """Collect deduplicated Gemini keys preserving .env declaration order across any N keys."""
    ordered_vars: list[str] = []
    seen_vars: set[str] = set()
    for name in env_var_order or ():
        if name not in seen_vars:
            seen_vars.add(name)
            ordered_vars.append(name)

    extra_numbered: list[tuple[int, str]] = []
    extra_named: list[str] = []
    if "GEMINI_API_KEY" in os.environ and "GEMINI_API_KEY" not in seen_vars:
        seen_vars.add("GEMINI_API_KEY")
        ordered_vars.append("GEMINI_API_KEY")

    for name in os.environ:
        if name in seen_vars or name in _LIST_KEY_VARS:
            continue
        m_num = re.fullmatch(r"GEMINI_API_KEY_(\d+)", name)
        if m_num:
            extra_numbered.append((int(m_num.group(1)), name))
            continue
        m_named = re.fullmatch(r"GEMINI_API_KEY_([A-Za-z][A-Za-z0-9_]*)", name)
        if m_named and m_named.group(1).upper() not in _EXCLUDED_NAMED_KEY_SUFFIXES:
            extra_named.append(name)

    for _, name in sorted(extra_numbered, key=lambda item: item[0]):
        seen_vars.add(name)
        ordered_vars.append(name)
    for name in sorted(extra_named):
        seen_vars.add(name)
        ordered_vars.append(name)
    for list_var in _LIST_KEY_VARS:
        if list_var in os.environ and list_var not in seen_vars:
            seen_vars.add(list_var)
            ordered_vars.append(list_var)

    found: list[ApiKeyConfig] = []
    seen_values: set[str] = set()
    used_ids: set[str] = set()

    def _next_key_id() -> str:
        n = 1
        while f"key{n}" in used_ids:
            n += 1
        return f"key{n}"

    def _append_key(preferred_id: str | None, cleaned: str, source: str) -> None:
        if not _is_valid_key(cleaned) or cleaned in seen_values:
            return
        seen_values.add(cleaned)
        kid = preferred_id if (preferred_id and preferred_id not in used_ids) else _next_key_id()
        used_ids.add(kid)
        found.append(_build_key_config(kid, cleaned, source=source))

    for var_name in ordered_vars:
        raw_val = os.environ.get(var_name, "")
        if not raw_val:
            continue
        if var_name in _LIST_KEY_VARS:
            for idx, item in enumerate(_split_key_list(raw_val), start=1):
                _append_key(None, item, source=f"{var_name}[{idx}]")
            continue
        m_num = re.fullmatch(r"GEMINI_API_KEY_(\d+)", var_name)
        if m_num:
            _append_key(f"key{int(m_num.group(1))}", _clean_key(raw_val), source=var_name)
            continue
        m_named = re.fullmatch(r"GEMINI_API_KEY_([A-Za-z][A-Za-z0-9_]*)", var_name)
        if m_named:
            suffix = m_named.group(1).upper()
            if suffix not in _EXCLUDED_NAMED_KEY_SUFFIXES:
                _append_key(f"key_{suffix.lower()}", _clean_key(raw_val), source=var_name)
            continue
        if var_name == "GEMINI_API_KEY":
            _append_key(None, _clean_key(raw_val), source=var_name)

    return found


def collect_api_keys_from_environ() -> list[str]:
    """Collect deduplicated Gemini key strings from environment variables."""
    return [cfg.value for cfg in collect_api_key_configs_from_environ()]


def _build_key_config(key_id: str, value: str, source: str = "") -> ApiKeyConfig:
    fp = f"...{value[-4:]}" if len(value) >= 8 else "***"
    return ApiKeyConfig(key_id=key_id, value=value, fingerprint=fp, source=source)


def resolve_executable(value: str) -> str:
    """Resolve a command name, falling back to ``~/.local/bin`` (common on headless hosts).

    MCP servers and systemd units usually start with a minimal ``PATH``, so a bare
    ``agy`` is not found even though the binary is installed for the user.
    """
    if not value:
        return value
    expanded = os.path.expanduser(value)
    if os.sep in expanded:
        return expanded
    found = shutil.which(expanded)
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / expanded
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    return expanded


def _parse_image_settings(cache_dir: Path) -> ImageSettings:
    """Parse the optional image pipeline env vars; every one has a working default."""
    raw_dir = os.environ.get("GEMINI_OFFLOAD_IMAGE_DIR", "").strip()
    image_dir = Path(raw_dir).expanduser().resolve() if raw_dir else (cache_dir / "images")
    review = _parse_optional_bool_env("GEMINI_OFFLOAD_IMAGE_REVIEW")
    return ImageSettings(
        image_dir=image_dir,
        agy_bin=os.environ.get("GEMINI_OFFLOAD_AGY_BIN", "").strip() or "agy",
        cloudflare_account_id=os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip(),
        cloudflare_api_token=os.environ.get("CLOUDFLARE_API_TOKEN", "").strip(),
        flux_model=(
            os.environ.get("GEMINI_OFFLOAD_FLUX_MODEL", "").strip()
            or "@cf/black-forest-labs/flux-1-schnell"
        ),
        flux_steps=min(8, _parse_int_env("GEMINI_OFFLOAD_FLUX_STEPS", 4, minimum=1)),
        draft_count=min(24, _parse_int_env("GEMINI_OFFLOAD_IMAGE_DRAFT_COUNT", 20, minimum=6)),
        block_fraction=_parse_float_env("GEMINI_OFFLOAD_IMAGE_BLOCK_FRACTION", 0.05, minimum=0.01),
        min_remaining=_parse_float_env("GEMINI_OFFLOAD_IMAGE_MIN_REMAINING", 0.02, minimum=0.0),
        bucket_id=os.environ.get("GEMINI_OFFLOAD_IMAGE_BUCKET", "").strip() or "gemini-weekly",
        timeout_sec=_parse_float_env("GEMINI_OFFLOAD_IMAGE_TIMEOUT_SEC", 300.0, minimum=30.0),
        review=True if review is None else review,
        notify_cmd=os.environ.get("GEMINI_OFFLOAD_IMAGE_NOTIFY_CMD", "").strip(),
        max_retries=min(3, _parse_int_env("GEMINI_OFFLOAD_IMAGE_MAX_RETRIES", 1, minimum=0)),
    )


def _parse_key_order_env(name: str) -> Literal["newest_first", "oldest_first"]:
    raw = os.environ.get(name, "").strip().lower()
    if raw in {"oldest_first", "oldest", "fifo", "balanced"}:
        return "oldest_first"
    return "newest_first"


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
