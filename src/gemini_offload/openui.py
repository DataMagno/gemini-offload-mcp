"""Multi-key OpenUI (Thesys) API client with daily rotation and cooldown state.

Used by the local OpenAI-compatible gateway so OpenCode can use Gemini Neon
with several OpenUI keys rotating the same way gemini-offload rotates Gemini
keys. Keys are discovered from ``OPENUI_API_KEY_1..N``, ``OPENUI_API_KEY_<NAME>``
or ``OPENUI_API_KEYS`` in the same .env file used by gemini-offload.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping

from dotenv import dotenv_values

from ._fs import atomic_write_json, file_lock
from .config import resolve_candidate_env_paths

logger = logging.getLogger("gemini_offload.openui")

PT_TZ = None
try:  # pragma: no cover - always available on Linux/macOS
    from zoneinfo import ZoneInfo

    PT_TZ = ZoneInfo("America/Los_Angeles")
except Exception:  # pragma: no cover
    PT_TZ = None

DEFAULT_BASE_URL = "https://api.thesys.dev/v1"
DEFAULT_ROUTER_UA = "opencode"  # Thesys WAF rejects versioned opencode/latest/X/cli UAs with 403
DEFAULT_NEON_MODEL = "google/gemini-4-neon-free"
DEFAULT_CARBON_MODEL = "google/gemini-4-carbon-free"

_PLACEHOLDER_PREFIXES = ("your_", "insert_", "put_", "changeme", "placeholder", "<")
_EXCLUDED_KEY_SUFFIXES = frozenset(
    {
        "ORDER",
        "ROTATION",
        "MODE",
        "FILE",
        "PATH",
        "BASE_URL",
        "MODEL",
        "ROUTER_PORT",
        "ROUTER_HOST",
        "ROUTER_ORDER",
        "ROUTER_STATE",
    }
)
_LIST_KEY_VARS = ("OPENUI_API_KEYS",)
_KEY_PREFIX = "OPENUI_API_KEY_"


def _is_valid_key(raw: str | None) -> bool:
    if not raw:
        return False
    cleaned = raw.strip()
    if len(cleaned) < 8:
        return False
    low = cleaned.lower()
    return not any(low.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def _hash_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class OpenUIKey:
    """Safe metadata for a configured OpenUI API key (never exposes raw secret in repr)."""

    key_id: str
    value: str = field(repr=False)
    key_hash: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if not self.key_hash:
            object.__setattr__(self, "key_hash", _hash_key(self.value))


@dataclass(frozen=True)
class OpenUISettings:
    keys: tuple[OpenUIKey, ...]
    cache_dir: Path
    env_file_path: Path | None = None
    base_url: str = DEFAULT_BASE_URL
    key_order: Literal["balanced", "newest_first", "oldest_first"] = "balanced"
    cooldown_sec: float = 60.0
    request_timeout_sec: float = 300.0
    neon_model: str = DEFAULT_NEON_MODEL
    carbon_model: str = DEFAULT_CARBON_MODEL
    state_path: Path = field(init=False)
    lock_path: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "state_path", self.cache_dir / "openui_state.json")
        object.__setattr__(self, "lock_path", self.cache_dir / "openui_state.lock")


def _parse_float(mapping: Mapping[str, str], name: str, default: float, minimum: float = 0.0) -> float:
    raw = mapping.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value >= minimum else default


def _parse_order(mapping: Mapping[str, str]) -> Literal["balanced", "newest_first", "oldest_first"]:
    raw = mapping.get("OPENUI_ROUTER_ORDER", "").strip().lower()
    if raw in ("newest_first", "oldest_first", "balanced"):
        return raw  # type: ignore[return-value]
    return "balanced"


def _collect_key_entries(mapping: Mapping[str, str | None]) -> list[tuple[str, str, str]]:
    """Extract OpenUI keys in declaration order from an env mapping.

    Supports numbered (``OPENUI_API_KEY_1``), named (``OPENUI_API_KEY_WORK``)
    and comma-separated list (``OPENUI_API_KEYS``) variables.
    """
    entries: list[tuple[str, str, str]] = []

    def add(key_id: str, raw: str | None, source: str) -> None:
        if not _is_valid_key(raw):
            return
        cleaned = raw.strip()  # type: ignore[union-attr]
        entries.append((key_id, cleaned, source))

    for name, raw in mapping.items():
        if raw is None:
            continue
        if name in _LIST_KEY_VARS:
            for idx, part in enumerate(re.split(r"[,\n;]+", raw), start=1):
                add(f"list{idx}", part, name)
            continue
        if not name.startswith(_KEY_PREFIX):
            continue
        suffix = name[len(_KEY_PREFIX) :].strip()
        if not suffix or suffix.upper() in _EXCLUDED_KEY_SUFFIXES:
            continue
        key_id = f"key{suffix}" if suffix.isdigit() else f"key_{suffix.lower()}"
        add(key_id, raw, name)

    # Deduplicate by key value, preserving first occurrence.
    seen: set[str] = set()
    unique: list[tuple[str, str, str]] = []
    for key_id, value, source in entries:
        digest = _hash_key(value)
        if digest in seen:
            continue
        seen.add(digest)
        unique.append((key_id, value, source))
    return unique


def _chosen_env_file(env_file: str | Path | None = None) -> Path | None:
    if env_file:
        candidate = Path(env_file).expanduser()
        if candidate.is_file():
            return candidate.resolve()

    env_override = os.environ.get("GEMINI_OFFLOAD_ENV_FILE", "").strip()
    if env_override:
        candidate = Path(env_override).expanduser()
        if candidate.is_file():
            return candidate.resolve()

    # Process env can also point at a direct env file.
    for candidate in resolve_candidate_env_paths():
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_openui_settings(
    env_file: str | Path | None = None,
    cache_dir: str | Path | None = None,
    now_pt: datetime | None = None,
) -> OpenUISettings:
    chosen = _chosen_env_file(env_file)
    file_values: dict[str, str | None] = {}
    if chosen is not None:
        try:
            file_values = {k: v for k, v in dotenv_values(chosen).items() if v is not None}
        except OSError:
            file_values = {}

    # Process env overrides the file for OPENUI_* variables (lets ops inject keys).
    merged: dict[str, str | None] = dict(file_values)
    for k, v in os.environ.items():
        if k.startswith("OPENUI_"):
            merged[k] = v

    keys = tuple(
        OpenUIKey(key_id=key_id, value=value, source=source)
        for key_id, value, source in _collect_key_entries(merged)
    )

    raw_cache = os.environ.get("GEMINI_OFFLOAD_CACHE_DIR", "").strip()
    resolved_cache = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir
        else Path(raw_cache or (Path.home() / ".cache" / "gemini-offload")).expanduser().resolve()
    )

    base_url = (
        merged.get("OPENUI_ROUTER_BASE_URL", "").strip() or DEFAULT_BASE_URL  # type: ignore[union-attr]
    )
    neon_model = (
        merged.get("OPENUI_ROUTER_NEON_MODEL", "").strip() or DEFAULT_NEON_MODEL  # type: ignore[union-attr]
    )
    carbon_model = (
        merged.get("OPENUI_ROUTER_CARBON_MODEL", "").strip() or DEFAULT_CARBON_MODEL  # type: ignore[union-attr]
    )

    return OpenUISettings(
        keys=keys,
        cache_dir=resolved_cache,
        env_file_path=chosen,
        base_url=base_url.rstrip("/"),
        key_order=_parse_order(merged),  # type: ignore[arg-type]
        cooldown_sec=_parse_float(merged, "OPENUI_ROUTER_COOLDOWN_SEC", 60.0, minimum=1.0),  # type: ignore[arg-type]
        request_timeout_sec=_parse_float(merged, "OPENUI_ROUTER_TIMEOUT_SEC", 300.0, minimum=5.0),  # type: ignore[arg-type]
        neon_model=neon_model,
        carbon_model=carbon_model,
    )


class OpenUIError(RuntimeError):
    """Raised when an OpenUI request fails (after exhausting rotation when possible)."""

    def __init__(self, message: str, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class OpenUIQuotaError(OpenUIError):
    """Raised when every configured OpenUI key is cooling down or disabled."""


class OpenUIRouter:
    """Rotate OpenUI API keys, persist daily usage, and cooldown keys on errors."""

    def __init__(
        self,
        settings: OpenUISettings,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        self._now_fn = now_fn or time.time
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)

    def _now(self) -> float:
        return float(self._now_fn())

    def _date_pt(self, now: float) -> str:
        if PT_TZ is None:  # pragma: no cover
            return datetime.fromtimestamp(now).strftime("%Y-%m-%d")
        return datetime.fromtimestamp(now, PT_TZ).strftime("%Y-%m-%d")

    def _end_of_day_pt(self, now: float) -> float:
        if PT_TZ is None:  # pragma: no cover
            dt = datetime.fromtimestamp(now)
            end = datetime.combine(dt.date() + timedelta(days=1), dt_time.min)
            return end.timestamp()
        dt = datetime.fromtimestamp(now, PT_TZ)
        end = datetime.combine(dt.date() + timedelta(days=1), dt_time.min, tzinfo=PT_TZ)
        return end.timestamp()

    def _load_state_locked(self, now: float) -> dict[str, Any]:
        path = self.settings.state_path
        state: dict[str, Any] = {}
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state = loaded
            except (OSError, json.JSONDecodeError):
                logger.warning("Corrupted OpenUI state; reinitializing.")
                state = {}

        today_pt = self._date_pt(now)
        if state.get("date_pt") != today_pt:
            state = {
                "date_pt": today_pt,
                "next_added_seq": state.get("next_added_seq", 1),
                "keys": {
                    h: {
                        **rec,
                        "used_today": 0,
                        "errors_today": 0,
                        "disabled_until": 0.0,
                    }
                    for h, rec in (state.get("keys") if isinstance(state.get("keys"), dict) else {}).items()
                    if isinstance(rec, dict)
                },
            }

        keys_state = state.setdefault("keys", {})
        if not isinstance(keys_state, dict):
            keys_state = {}
            state["keys"] = keys_state
        try:
            next_seq = max(1, int(state.get("next_added_seq", 1) or 1))
        except (TypeError, ValueError):
            next_seq = 1

        for key in self.settings.keys:
            rec = keys_state.get(key.key_hash)
            if not isinstance(rec, dict):
                rec = {
                    "key_id": key.key_id,
                    "added_seq": next_seq,
                    "used_today": 0,
                    "errors_today": 0,
                    "cooldown_until": 0.0,
                    "disabled_until": 0.0,
                    "last_used_ts": 0.0,
                }
                keys_state[key.key_hash] = rec
                next_seq += 1
            else:
                rec.setdefault("key_id", key.key_id)
                rec.setdefault("used_today", 0)
                rec.setdefault("errors_today", 0)
                rec.setdefault("cooldown_until", 0.0)
                rec.setdefault("disabled_until", 0.0)
                rec.setdefault("last_used_ts", 0.0)
                rec.setdefault("added_seq", next_seq)
                if rec["added_seq"] == next_seq:
                    next_seq += 1
        state["next_added_seq"] = next_seq
        return state

    @contextmanager
    def _locked(self, now: float) -> Iterator[dict[str, Any]]:
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.settings.lock_path):
            state = self._load_state_locked(now)
            yield state
            atomic_write_json(self.settings.state_path, state)

    def _select_locked(
        self,
        state: dict[str, Any],
        now: float,
        tried: set[str],
    ) -> OpenUIKey | None:
        keys_state = state.get("keys", {})
        candidates: list[tuple[OpenUIKey, dict[str, Any]]] = []
        for key in self.settings.keys:
            if key.key_hash in tried:
                continue
            rec = keys_state.get(key.key_hash)
            if not isinstance(rec, dict):
                continue
            if float(rec.get("disabled_until", 0.0) or 0.0) > now:
                continue
            if float(rec.get("cooldown_until", 0.0) or 0.0) > now:
                continue
            candidates.append((key, rec))
        if not candidates:
            return None

        order = self.settings.key_order
        if order == "newest_first":
            candidates.sort(key=lambda item: (-int(item[1].get("added_seq", 0)), int(item[1].get("used_today", 0))))
        elif order == "oldest_first":
            candidates.sort(key=lambda item: (int(item[1].get("added_seq", 0)), int(item[1].get("used_today", 0))))
        else:  # balanced
            candidates.sort(key=lambda item: (int(item[1].get("used_today", 0)), -int(item[1].get("added_seq", 0))))

        key, rec = candidates[0]
        rec["used_today"] = int(rec.get("used_today", 0)) + 1
        rec["last_used_ts"] = now
        return key

    def select_key(self, tried: set[str] | None = None) -> OpenUIKey:
        now = self._now()
        with self._locked(now) as state:
            key = self._select_locked(state, now, tried or set())
            if key is None:
                raise OpenUIQuotaError(self._quota_error_message(state, now))
            return key

    def _quota_error_message(self, state: dict[str, Any], now: float) -> str:
        if not self.settings.keys:
            return (
                "No OpenUI API keys configured. Add OPENUI_API_KEY_1..N or OPENUI_API_KEYS to "
                "~/.config/gemini-offload/.env or ~/.config/opencode/.env."
            )
        waits: list[float] = []
        for key in self.settings.keys:
            rec = state.get("keys", {}).get(key.key_hash) or {}
            if float(rec.get("disabled_until", 0.0) or 0.0) > now:
                waits.append(float(rec["disabled_until"]) - now)
            elif float(rec.get("cooldown_until", 0.0) or 0.0) > now:
                waits.append(float(rec["cooldown_until"]) - now)
        suffix = f" earliest retry in {min(waits):.0f}s" if waits else ""
        return f"All {len(self.settings.keys)} OpenUI key(s) are cooling down or disabled.{suffix}"

    def record_success(self, key: OpenUIKey) -> None:
        # Selection already incremented used_today; nothing else to persist.
        return None

    def record_rate_limit(self, key: OpenUIKey, retry_after: float | None = None) -> None:
        now = self._now()
        wait = retry_after if retry_after and retry_after > 0 else self.settings.cooldown_sec
        wait = min(max(wait, 1.0), 3600.0)
        with self._locked(now) as state:
            rec = state.get("keys", {}).get(key.key_hash)
            if isinstance(rec, dict):
                rec["errors_today"] = int(rec.get("errors_today", 0)) + 1
                rec["cooldown_until"] = max(float(rec.get("cooldown_until", 0.0) or 0.0), now + wait)
        logger.warning("OpenUI key %s rate-limited; cooldown %.0fs.", key.key_id, wait)

    def record_invalid_key(self, key: OpenUIKey, reason: str = "") -> None:
        now = self._now()
        with self._locked(now) as state:
            rec = state.get("keys", {}).get(key.key_hash)
            if isinstance(rec, dict):
                rec["errors_today"] = int(rec.get("errors_today", 0)) + 1
                rec["disabled_until"] = self._end_of_day_pt(now)
        logger.error("OpenUI key %s rejected; disabled until next Pacific day (%s).", key.key_id, reason[:160])

    def record_transient(self, key: OpenUIKey, cooldown_sec: float = 10.0) -> None:
        now = self._now()
        with self._locked(now) as state:
            rec = state.get("keys", {}).get(key.key_hash)
            if isinstance(rec, dict):
                rec["errors_today"] = int(rec.get("errors_today", 0)) + 1
                rec["cooldown_until"] = max(
                    float(rec.get("cooldown_until", 0.0) or 0.0), now + max(1.0, cooldown_sec)
                )

    def status(self) -> dict[str, Any]:
        now = self._now()
        with self._locked(now) as state:
            items: list[dict[str, Any]] = []
            for key in self.settings.keys:
                rec = state.get("keys", {}).get(key.key_hash) or {}
                cooldown_left = max(0.0, float(rec.get("cooldown_until", 0.0) or 0.0) - now)
                disabled_left = max(0.0, float(rec.get("disabled_until", 0.0) or 0.0) - now)
                items.append(
                    {
                        "key_id": key.key_id,
                        "fingerprint": key.key_hash,
                        "added_seq": int(rec.get("added_seq", 0)),
                        "used_today": int(rec.get("used_today", 0)),
                        "errors_today": int(rec.get("errors_today", 0)),
                        "cooldown_left_sec": round(cooldown_left, 1),
                        "disabled": disabled_left > 0,
                        "available": disabled_left <= 0 and cooldown_left <= 0,
                    }
                )
            return {
                "keys_configured": len(self.settings.keys),
                "key_order": self.settings.key_order,
                "date_pt": state.get("date_pt"),
                "neon_model": self.settings.neon_model,
                "carbon_model": self.settings.carbon_model,
                "keys": items,
            }

    # ---- HTTP -------------------------------------------------------------

    def _endpoint(self) -> str:
        return f"{self.settings.base_url.rstrip('/')}/chat/completions"

    def _open_request(self, key: OpenUIKey, payload: dict[str, Any], stream: bool) -> Any:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint(),
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {key.value}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if stream else "application/json",
                "User-Agent": DEFAULT_ROUTER_UA,
            },
        )
        return urllib.request.urlopen(req, timeout=self.settings.request_timeout_sec)

    @staticmethod
    def _read_error_body(exc: urllib.error.HTTPError) -> str:
        try:
            raw = exc.read()
            return raw.decode("utf-8", "replace") if raw else ""
        except Exception:
            return ""

    @staticmethod
    def _retry_after(exc: urllib.error.HTTPError) -> float | None:
        try:
            header = exc.headers.get("Retry-After") if exc.headers else None
            if header:
                return float(header)
        except (TypeError, ValueError, AttributeError):
            pass
        return None

    def chat_completions(self, payload: dict[str, Any], stream: bool = False) -> tuple[Any, OpenUIKey]:
        """POST /chat/completions rotating keys on rate limits, auth failures and transient errors."""
        if not self.settings.keys:
            raise OpenUIError(
                "No OpenUI API keys configured. Add OPENUI_API_KEY_1..N or OPENUI_API_KEYS to "
                "~/.config/gemini-offload/.env."
            )

        tried: set[str] = set()
        last_error: OpenUIError | None = None

        while True:
            now = self._now()
            with self._locked(now) as state:
                key = self._select_locked(state, now, tried)
                quota_msg = None if key is not None else self._quota_error_message(state, now)
            if key is None:
                if last_error is not None:
                    raise last_error
                raise OpenUIQuotaError(quota_msg or "All OpenUI keys unavailable.")

            tried.add(key.key_hash)
            try:
                resp = self._open_request(key, payload, stream)
                self.record_success(key)
                return resp, key
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                body = self._read_error_body(exc)
                detail = body[:400] if body else str(exc)
                low = body.lower()

                invalid = status == 401 or (
                    status == 403 and ("invalid_api_key" in low or "incorrect api key" in low)
                ) or "incorrect api key" in low
                if invalid:
                    self.record_invalid_key(key, detail)
                    last_error = OpenUIError(f"OpenUI key {key.key_id} rejected (HTTP {status}): {detail}", status, body)
                    continue

                if status == 429:
                    retry_after = self._retry_after(exc)
                    self.record_rate_limit(key, retry_after)
                    last_error = OpenUIError(f"OpenUI rate limit/credits on {key.key_id} (HTTP 429): {detail}", status, body)
                    continue

                if status in (403, 408, 425, 500, 502, 503, 504):
                    self.record_transient(key)
                    last_error = OpenUIError(f"OpenUI transient error on {key.key_id} (HTTP {status}): {detail}", status, body)
                    continue

                raise OpenUIError(f"OpenUI error (HTTP {status}) on {key.key_id}: {detail}", status, body)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self.record_transient(key)
                last_error = OpenUIError(f"OpenUI network error on {key.key_id}: {exc}")
                continue

    def chat_json(self, payload: dict[str, Any]) -> tuple[dict[str, Any], OpenUIKey]:
        resp, key = self.chat_completions(payload, stream=False)
        try:
            raw = resp.read()
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()
        text = raw.decode("utf-8", "replace")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OpenUIError(f"OpenUI returned invalid JSON: {text[:200]}", getattr(resp, "status", None), text) from exc
        if not isinstance(parsed, dict):
            raise OpenUIError(f"OpenUI returned unexpected payload: {text[:200]}", getattr(resp, "status", None), text)
        return parsed, key
