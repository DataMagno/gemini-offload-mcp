"""Resilient Gemini API router with key rotation, schema sanitization, and failover."""
from __future__ import annotations

import copy
import json
import logging
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Type, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from .config import Settings, is_vertex_key
from .files_cache import FilesCache
from .quota import QuotaManager, SlotSelection

_net_excs: list[type[BaseException]] = [TimeoutError, ConnectionError, OSError]
try:
    import httpx

    _net_excs.append(httpx.HTTPError)
except ImportError:
    pass
_NETWORK_EXC: tuple[type[BaseException], ...] = tuple(_net_excs)

logger = logging.getLogger("gemini_offload.client")

TModel = TypeVar("TModel", bound=BaseModel)

_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minProperties",
        "maxProperties",
        "pattern",
        "uniqueItems",
        "additionalProperties",
        "$schema",
        "default",
        "examples",
        "$comment",
        "readOnly",
        "writeOnly",
    }
)


def sanitize_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip Gemini-unsupported schema constraints while preserving user property names."""
    if not isinstance(schema, dict):
        raise ValueError("json_schema must be a JSON object (dict).")
    return _sanitize_schema_node(schema)


def _sanitize_schema_node(node: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    has_enum = "enum" in node

    for key, val in node.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "const":
            if not has_enum and "enum" not in out:
                out["enum"] = [copy.deepcopy(val)]
            continue
        if key == "type" and isinstance(val, list):
            types_clean = [t for t in val if isinstance(t, str) and t]
            if len(types_clean) == 1:
                out["type"] = types_clean[0]
            elif len(types_clean) > 1 and "anyOf" not in node and "anyOf" not in out:
                out["anyOf"] = [{"type": t} for t in types_clean]
            continue
        if key == "properties" and isinstance(val, dict):
            # Preserve user field names even when named 'default', 'pattern', 'minimum', etc.
            out["properties"] = {
                prop_name: _sanitize_schema_node(prop_schema)
                if isinstance(prop_schema, dict)
                else copy.deepcopy(prop_schema)
                for prop_name, prop_schema in val.items()
            }
            continue
        if key in ("$defs", "definitions") and isinstance(val, dict):
            out[key] = {
                def_name: _sanitize_schema_node(def_schema)
                if isinstance(def_schema, dict)
                else copy.deepcopy(def_schema)
                for def_name, def_schema in val.items()
            }
            continue
        if key == "items":
            if isinstance(val, dict):
                out["items"] = _sanitize_schema_node(val)
            elif isinstance(val, list):
                out["items"] = [
                    _sanitize_schema_node(item) if isinstance(item, dict) else copy.deepcopy(item)
                    for item in val
                ]
            else:
                out["items"] = copy.deepcopy(val)
            continue
        if key in ("prefixItems", "anyOf", "oneOf", "allOf") and isinstance(val, list):
            out[key] = [
                _sanitize_schema_node(item) if isinstance(item, dict) else copy.deepcopy(item)
                for item in val
            ]
            continue
        if isinstance(val, dict):
            out[key] = _sanitize_schema_node(val)
        elif isinstance(val, list):
            out[key] = [
                _sanitize_schema_node(item) if isinstance(item, dict) else copy.deepcopy(item)
                for item in val
            ]
        else:
            out[key] = val

    return out


class ConfigurationError(RuntimeError):
    """Missing or invalid API key configuration."""


class QuotaExhaustedError(RuntimeError):
    """All eligible slots in the requested tier are exhausted or cooling down."""


class GeminiCallError(RuntimeError):
    """Unrecoverable Gemini API failure."""


class SearchGroundingUnavailableError(GeminiCallError):
    """Native Google Search grounding is unavailable or has zero Free Tier quota."""


@dataclass
class RouterResponse:
    text: str
    parsed: Any
    model: str
    key_id: str
    tier: Literal["strong", "lite"]
    tokens_in: int
    tokens_out: int
    attempts: int
    grounding: dict[str, Any] | None = None


def _extract_retry_after(message: str) -> float | None:
    m = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", message, re.I)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _is_daily_rate_limit(message: str) -> bool:
    low = message.lower()
    markers = (
        "perday",
        "per_day",
        "requestsperday",
        "generaterequestsperday",
        "daily",
        '"limit": 0',
        "limit: 0",
    )
    return any(marker in low for marker in markers)


def _is_file_error(code: int | None, message: str) -> bool:
    if code not in (403, 404):
        return False
    low = message.lower()
    if any(
        non_file in low
        for non_file in ("service_disabled", "api key", "api_key", "publisher model", "models/")
    ):
        return False
    return any(tok in low for tok in ("files/", "file ", "file_uri", "uploaded file", "expired"))


def _is_invalid_key_error(code: int | None, message: str) -> bool:
    low = message.lower()
    if code == 400:
        return any(tok in low for tok in ("api_key_invalid", "api key not valid", "invalid api key", "api key expired"))
    if code not in (401, 403):
        return False
    return any(tok in low for tok in ("api key", "api_key_invalid", "invalid authentication", "unauthenticated"))


class GeminiRouter:
    """Execute Gemini API requests while rotating keys and models by tier."""

    def __init__(
        self,
        settings: Settings | None = None,
        quota: QuotaManager | None = None,
        files_cache: FilesCache | None = None,
        client_factory: Callable[[str], Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.quota = quota or QuotaManager(self.settings, sleep_fn=sleep_fn)
        self.files_cache = files_cache or FilesCache(self.settings.files_cache_path, sleep_fn=sleep_fn)
        self._sleep_fn = sleep_fn or time.sleep
        self._client_factory = client_factory or self._default_client_factory
        self._clients: dict[str, Any] = {}
        self._clients_lock = threading.Lock()

    def _default_client_factory(self, api_key: str) -> Any:
        timeout_ms = int(self.settings.request_timeout_sec * 1000)
        if is_vertex_key(api_key, self.settings.use_vertexai):
            return genai.Client(
                vertexai=True,
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def _get_client(self, key_id: str) -> Any:
        with self._clients_lock:
            if key_id not in self._clients:
                key_cfg = next((k for k in self.settings.keys if k.key_id == key_id), None)
                if key_cfg is None:
                    raise ConfigurationError(f"Unknown key_id: {key_id}")
                self._clients[key_id] = self._client_factory(key_cfg.value)
            return self._clients[key_id]

    def generate(
        self,
        tier: Literal["strong", "lite"],
        contents_builder: Callable[[Any, str], Any],
        system_instruction: str | None = None,
        response_schema: Type[TModel] | None = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
        exclude_model: str | None = None,
        preferred_model: str | None = None,
        allow_lite_fallback: bool = False,
        response_json_schema: dict[str, Any] | None = None,
        response_mime_type: str | None = None,
        enable_url_context: bool = False,
        enable_google_search: bool = False,
    ) -> RouterResponse:
        if not self.settings.keys:
            raise ConfigurationError(
                "No Gemini API keys configured. Set GEMINI_API_KEY_1..N, GEMINI_API_KEY_<NAME>, or GEMINI_API_KEYS in .env or ~/.config/gemini-offload/.env."
            )

        active_tier: Literal["strong", "lite"] = tier
        active_exclude = exclude_model
        active_preferred = preferred_model
        tried_slots: set[str] = set()
        refreshed_file_keys: set[str] = set()
        max_attempts = max(1, self.settings.max_retries)
        last_error: BaseException | None = None
        attempt = 0

        while attempt < max_attempts:
            slot: SlotSelection | None = self.quota.select_slot(
                tier=active_tier,
                exclude_model=active_exclude,
                preferred_model=active_preferred,
                tried_slots=tried_slots,
            )

            if slot is None:
                wait_sec = self.quota.earliest_cooldown_wait(
                    tier=active_tier,
                    exclude_model=active_exclude,
                    tried_slots=tried_slots,
                )
                if wait_sec is not None and wait_sec <= 60.0:
                    logger.info("Waiting %.1fs for cooldown expiry in tier %s", wait_sec, active_tier)
                    self._sleep_fn(wait_sec + 0.5)
                    continue

                if active_tier == "strong" and allow_lite_fallback:
                    logger.warning("Tier 'strong' unavailable; falling back to 'lite'.")
                    active_tier = "lite"
                    active_exclude = None
                    active_preferred = None
                    tried_slots.clear()
                    continue

                status = self.quota.get_status()
                raise QuotaExhaustedError(
                    f"No slots available in tier '{active_tier}'. "
                    f"Strong remaining: {status['strong']['remaining']}/{status['strong']['limit']} | "
                    f"Lite remaining: {status['lite']['remaining']}/{status['lite']['limit']}. "
                    f"Last error: {last_error}"
                )

            attempt += 1
            self.quota.wait_for_pacing(slot)
            client = self._get_client(slot.key_id)

            try:
                contents = contents_builder(client, slot.key_id)
                config_kwargs: dict[str, Any] = {"temperature": temperature}
                if system_instruction:
                    config_kwargs["system_instruction"] = system_instruction
                if max_output_tokens:
                    config_kwargs["max_output_tokens"] = max_output_tokens
                if response_schema is not None:
                    config_kwargs["response_mime_type"] = "application/json"
                    config_kwargs["response_schema"] = response_schema
                elif response_json_schema is not None:
                    config_kwargs["response_mime_type"] = "application/json"
                    config_kwargs["response_json_schema"] = sanitize_json_schema(response_json_schema)
                elif response_mime_type:
                    config_kwargs["response_mime_type"] = response_mime_type

                tools_cfg: list[types.Tool] = []
                if enable_url_context:
                    tools_cfg.append(types.Tool(url_context=types.UrlContext()))
                if enable_google_search:
                    tools_cfg.append(types.Tool(google_search=types.GoogleSearch()))
                if tools_cfg:
                    config_kwargs["tools"] = tools_cfg

                config = types.GenerateContentConfig(**config_kwargs)
                logger.info(
                    "Calling Gemini (%s, %s [%s], attempt %d/%d)",
                    slot.model,
                    slot.key_id,
                    slot.key_fingerprint,
                    attempt,
                    max_attempts,
                )
                response = client.models.generate_content(
                    model=slot.model,
                    contents=contents,
                    config=config,
                )

                raw_text = getattr(response, "text", None) or ""
                parsed_obj: Any = None
                if response_schema is not None:
                    parsed_obj = _parse_structured_response(response, raw_text, response_schema)
                elif response_json_schema is not None or response_mime_type == "application/json":
                    parsed_obj = _parse_json_text(raw_text, getattr(response, "parsed", None))

                usage = getattr(response, "usage_metadata", None)
                tokens_in = int(getattr(usage, "prompt_token_count", 0) or 0)
                tokens_out = int(getattr(usage, "candidates_token_count", 0) or 0)
                self.quota.record_success(
                    slot.key_id,
                    slot.model,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                )
                return RouterResponse(
                    text=raw_text,
                    parsed=parsed_obj,
                    model=slot.model,
                    key_id=slot.key_id,
                    tier=active_tier,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    attempts=attempt,
                    grounding=_extract_grounding_metadata(response),
                )

            except errors.APIError as exc:
                last_error = exc
                code = getattr(exc, "code", None)
                details = str(getattr(exc, "details", "") or "")
                msg = f"{getattr(exc, 'message', '') or str(exc)} {details}".strip()

                if _is_invalid_key_error(code, msg):
                    logger.error("Key %s rejected (%s); disabling for today.", slot.key_id, code)
                    self.quota.invalidate_key_for_today(slot.key_id, msg)
                    tried_slots.add(slot.slot_id)
                    continue

                if _is_file_error(code, msg) and slot.key_id not in refreshed_file_keys:
                    logger.warning("File error (%s) on %s; evicting per-key cache and retrying.", code, slot.key_id)
                    self.files_cache.evict_key(slot.key_id)
                    refreshed_file_keys.add(slot.key_id)
                    continue

                if code == 400:
                    raise GeminiCallError(f"HTTP 400 (invalid request) on {slot.model}: {msg}") from exc

                if code == 429:
                    if enable_google_search:
                        raise SearchGroundingUnavailableError(
                            f"google_search grounding unavailable / quota exhausted (429 on {slot.slot_id}): {msg[:240]}"
                        ) from exc
                    is_daily = _is_daily_rate_limit(msg)
                    retry_after = _extract_retry_after(msg)
                    cd = self.quota.record_rate_limit(
                        slot.key_id, slot.model, is_daily=is_daily, retry_after=retry_after
                    )
                    tried_slots.add(slot.slot_id)
                    logger.warning(
                        "429 on %s (%s, daily=%s, cooldown=%.1fs): %s",
                        slot.slot_id,
                        slot.key_fingerprint,
                        is_daily,
                        cd,
                        msg[:180],
                    )
                    has_other = (
                        self.quota.select_slot(
                            tier=active_tier,
                            exclude_model=active_exclude,
                            preferred_model=None,
                            tried_slots=tried_slots,
                        )
                        is not None
                    )
                    delay = (
                        random.uniform(0.2, 0.7)
                        if has_other
                        else min(30.0, 2.0**attempt) + random.uniform(0.2, 1.0)
                    )
                    self._sleep_fn(delay)
                    continue

                if code in (500, 502, 503, 504):
                    self.quota.record_transient_error(slot.key_id, slot.model, int(code))
                    tried_slots.add(slot.slot_id)
                    delay = min(30.0, 2.0**attempt) + random.uniform(0.2, 1.0)
                    logger.warning("Transient HTTP %s on %s; sleeping %.1fs and rotating.", code, slot.slot_id, delay)
                    self._sleep_fn(delay)
                    continue

                if code == 404:
                    logger.warning("Model/resource not found (404) on %s (%s); rotating.", slot.slot_id, msg[:160])
                    self.quota.record_transient_error(slot.key_id, slot.model, 404)
                    tried_slots.add(slot.slot_id)
                    continue

                raise GeminiCallError(f"API error {code} on {slot.slot_id}: {msg}") from exc

            except _NETWORK_EXC as exc:
                last_error = exc
                self.quota.record_transient_error(slot.key_id, slot.model, 0)
                tried_slots.add(slot.slot_id)
                delay = min(30.0, 2.0**attempt) + random.uniform(0.2, 1.0)
                logger.warning("Network error on %s (%s); sleeping %.1fs.", slot.slot_id, exc, delay)
                self._sleep_fn(delay)
                continue

            except (ValidationError, ValueError) as exc:
                last_error = exc
                self.quota.record_transient_error(slot.key_id, slot.model, 0)
                tried_slots.add(slot.slot_id)
                logger.warning("Malformed response on %s (%s); rotating slot.", slot.slot_id, exc)
                self._sleep_fn(0.5)
                continue

        raise GeminiCallError(
            f"All {max_attempts} attempts failed in tier '{active_tier}'. Last error: {last_error}"
        )

    def list_models(self) -> dict[str, Any]:
        """List active Gemini API models on the first valid key and cross-check configured pools."""
        if not self.settings.keys:
            raise ConfigurationError(
                "No Gemini API keys configured. Set GEMINI_API_KEY_1..N, GEMINI_API_KEY_<NAME>, or GEMINI_API_KEYS in .env."
            )
        last_exc: Exception | None = None
        available: list[str] = []
        used_key: str | None = None
        used_backend: str | None = None

        keys_to_try = (
            list(reversed(self.settings.keys))
            if self.settings.key_order == "newest_first"
            else list(self.settings.keys)
        )

        for key_cfg in keys_to_try:
            backend = (
                "vertex_express"
                if is_vertex_key(key_cfg.value, self.settings.use_vertexai)
                else "gemini_developer"
            )
            try:
                client = self._get_client(key_cfg.key_id)
                for m in client.models.list():
                    name = str(getattr(m, "name", "") or "")
                    short = (
                        name.rsplit("/", 1)[-1]
                        if ("/models/" in name or name.startswith("models/"))
                        else name
                    )
                    if short:
                        available.append(short)
                used_key = key_cfg.key_id
                used_backend = backend
                break
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                if backend == "vertex_express" and code in (401, 403, 404):
                    return {
                        "ok": False,
                        "checked_with_key": key_cfg.key_id,
                        "backend": backend,
                        "note": "models.list disabled for this Vertex Express key; use smoke-test instead",
                        "error": getattr(exc, "message", None) or str(exc),
                        "strong_configured": [
                            {"model": m, "available": None} for m in self.settings.strong_models
                        ],
                        "lite_configured": [
                            {"model": m, "available": None} for m in self.settings.lite_models
                        ],
                    }
                last_exc = exc
                continue
            except Exception as exc:  # pragma: no cover - live network fallback
                last_exc = exc
                continue

        if used_key is None:
            raise GeminiCallError(f"Failed to list models across all keys: {last_exc}")

        avail_set = set(available)
        return {
            "ok": True,
            "checked_with_key": used_key,
            "backend": used_backend,
            "strong_configured": [
                {"model": m, "available": m in avail_set} for m in self.settings.strong_models
            ],
            "lite_configured": [
                {"model": m, "available": m in avail_set} for m in self.settings.lite_models
            ],
            "total_api_models": len(available),
            "gemini_models_sample": sorted(m for m in avail_set if "gemini" in m)[:40],
        }


def _extract_grounding_metadata(response: Any) -> dict[str, Any] | None:
    """Extract compact web grounding and url_context metadata if returned."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None
    cand = candidates[0]
    info: dict[str, Any] = {}

    gm = getattr(cand, "grounding_metadata", None)
    if gm is not None:
        queries = [str(q) for q in (getattr(gm, "web_search_queries", None) or []) if q]
        if queries:
            info["web_search_queries"] = queries
        chunks_out: list[dict[str, str]] = []
        for ch in getattr(gm, "grounding_chunks", None) or []:
            web = getattr(ch, "web", None)
            title = getattr(web, "title", None) if web is not None else getattr(ch, "title", None)
            uri = getattr(web, "uri", None) if web is not None else getattr(ch, "uri", None)
            if uri or title:
                chunks_out.append({"title": str(title or ""), "uri": str(uri or "")})
        if chunks_out:
            info["grounding_chunks"] = chunks_out

    ucm = getattr(cand, "url_context_metadata", None)
    if ucm is not None:
        urls_out: list[dict[str, str]] = []
        for entry in getattr(ucm, "url_metadata", None) or []:
            u = str(getattr(entry, "retrieved_url", None) or "")
            raw_status = getattr(entry, "url_retrieval_status", None)
            st = str(
                getattr(raw_status, "value", None)
                or getattr(raw_status, "name", None)
                or raw_status
                or ""
            )
            if u or st:
                urls_out.append({"url": u, "status": st})
        if urls_out:
            info["urls"] = urls_out

    return info or None


def _parse_structured_response(response: Any, raw_text: str, schema: Type[TModel]) -> TModel:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    if isinstance(parsed, BaseModel):
        return schema.model_validate(parsed.model_dump())
    if isinstance(parsed, dict):
        return schema.model_validate(parsed)
    cleaned = _strip_json_fences(raw_text)
    return schema.model_validate_json(cleaned)


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
    return cleaned


def _parse_json_text(raw_text: str, parsed: Any = None) -> Any:
    if isinstance(parsed, (dict, list)):
        return parsed
    if isinstance(parsed, BaseModel):
        return parsed.model_dump()
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        raise ValueError("Empty JSON response from Gemini API.")
    return json.loads(cleaned)
