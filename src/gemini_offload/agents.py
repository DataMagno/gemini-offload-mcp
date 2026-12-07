"""Generic Gemini multi-agent orchestrator distributing work in parallel across N configured keys."""
from __future__ import annotations

import dataclasses
import concurrent.futures
import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, Field

from ._fs import atomic_write_json, atomic_write_text
from .client import ConfigurationError, GeminiRouter, QuotaExhaustedError
from .config import Settings
from .files_cache import guess_mime_type
from .web_tools import (
    ViewportSpec,
    WebActionSpec,
    WebAuditReport,
    fetch_url_text,
    inspect_webpage,
    is_local_url,
    search_web_public,
    validate_http_url,
)

logger = logging.getLogger("gemini_offload.agents")

_ALLOWED_ENV_EXAMPLES = frozenset(
    {".env.example", ".env.sample", ".env.template", ".env.dist"}
)
_BLOCKED_EXACT_NAMES = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
    }
)
_BLOCKED_EXTENSIONS = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"})
_BLOCKED_PATH_PAIRS = ((".aws", "credentials"), (".kube", "config"))

_MEDIA_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".mp3",
        ".wav",
        ".ogg",
        ".m4a",
        ".mp4",
        ".webm",
    }
)
_INLINE_TEXT_MAX_BYTES = 2 * 1024 * 1024

_LANGUAGE_GUARD = (
    "Reply in the user's language (preserving full UTF-8 diacritics/accents when writing Portuguese, "
    "Spanish, French, etc.) and output directly without filler or meta-commentary."
)

ROLE_PRESETS: dict[str, dict[str, Any]] = {
    "researcher": {
        "description": "Structured technical/pedagogical research separating verified facts from inferences with trade-offs.",
        "default_temperature": 0.25,
        "system_instruction": (
            "You are a senior Researcher agent. Synthesize evidence, methodologies, and technical options objectively. "
            "Clearly separate verified facts from inferences, state trade-offs, and give actionable recommendations. "
            + _LANGUAGE_GUARD
        ),
    },
    "architect": {
        "description": "System design, schemas, interfaces, and task decomposition ideal for parallel execution.",
        "default_temperature": 0.25,
        "system_instruction": (
            "You are a Systems & Content Architect agent. Design modular structures, clean schemas, clear contracts, "
            "and task breakdowns suited for incremental parallel workers. " + _LANGUAGE_GUARD
        ),
    },
    "writer": {
        "description": "Clear, thorough, production-ready technical, educational, or editorial writing.",
        "default_temperature": 0.35,
        "system_instruction": (
            "You are a specialist Writer agent. Produce clear, accurate, fluent content ready for direct use in the "
            "requested format, avoiding fluff and trivial repetition. " + _LANGUAGE_GUARD
        ),
    },
    "reviewer": {
        "description": "Skeptical adversarial audit hunting factual, logical, omission, and UX/security defects.",
        "default_temperature": 0.15,
        "system_instruction": (
            "You are a skeptical Adversarial Reviewer agent. Assume the artifact may contain errors, ambiguities, "
            "omissions, or edge-case failures, and try to break it with concrete evidence. "
            "If no genuine issue exists, say so plainly without inventing artificial flaws. " + _LANGUAGE_GUARD
        ),
    },
    "validator": {
        "description": "Blind/independent verification of quizzes, data invariants, specs, and cross-field consistency.",
        "default_temperature": 0.1,
        "system_instruction": (
            "You are an independent Blind Validator agent. Solve or verify items without trusting the draft answer, "
            "flagging ambiguity, broken invariants, and inconsistencies against strict criteria. " + _LANGUAGE_GUARD
        ),
    },
    "refiner": {
        "description": "Surgical repair based on review findings, emitting compact patches rather than full rewrites.",
        "default_temperature": 0.2,
        "system_instruction": (
            "You are a surgical Refiner agent. Fix only the reported defects while preserving intact parts, keeping "
            "outputs compact and minimal. " + _LANGUAGE_GUARD
        ),
    },
    "coder": {
        "description": "Idiomatic software engineering focused on correctness, edge cases, security, and tests.",
        "default_temperature": 0.2,
        "system_instruction": (
            "You are a senior Software Engineer agent. Analyze and write clean, idiomatic, secure code with proper "
            "edge-case handling, no duplicated logic, and strong testability. " + _LANGUAGE_GUARD
        ),
    },
    "extractor": {
        "description": "Faithful structured extraction from PDFs, screenshots, tables, and long logs.",
        "default_temperature": 0.1,
        "system_instruction": (
            "You are a faithful Extractor agent. Extract strictly what is present in the provided sources (PDFs, images, "
            "logs, URLs), preserving exact names, values, and relationships without extrapolation. " + _LANGUAGE_GUARD
        ),
    },
    "free": {
        "description": "Neutral general-purpose agent with no fixed persona (uses custom system_instruction if set).",
        "default_temperature": 0.3,
        "system_instruction": "",
    },
}

ROLE_ALIASES: dict[str, str] = {
    "pesquisador": "researcher",
    "arquiteto": "architect",
    "escritor": "writer",
    "revisor": "reviewer",
    "validador": "validator",
    "refinador": "refiner",
    "codigo": "coder",
    "extrator": "extractor",
    "livre": "free",
}


class ReviewFinding(BaseModel):
    """Single review finding (kept free of numeric/length constraints for Gemini schema compatibility)."""

    id: str
    severidade: Literal["critico", "alto", "medio", "baixo"]
    categoria: str
    localizacao: str
    problema: str
    evidencia: str
    sugestao: str


class ReviewReport(BaseModel):
    """Structured report emitted by review_artifact."""

    veredito: Literal["APROVADO", "APROVADO_COM_RESSALVAS", "REPROVADO"]
    resumo: str
    achados: list[ReviewFinding]
    pontos_fortes: list[str]


class BatchTaskSpec(BaseModel):
    """Specification for a single unit of work inside a multi-key parallel batch."""

    id: str
    prompt: str
    files: list[str] = Field(default_factory=list)
    out_path: str | None = None
    role: str | None = None
    system_instruction: str | None = None
    exclude_model: str | None = None
    preferred_model: str | None = None
    urls: list[str] = Field(default_factory=list)
    web_search: bool = False
    search_query: str | None = None


def is_blocked_secret_path(path: Path) -> bool:
    """Return True if path matches typical credential, private key, or secret store files."""
    name = path.name.lower()
    if name in _ALLOWED_ENV_EXAMPLES:
        return False
    if name in _BLOCKED_EXACT_NAMES or name.startswith(".env."):
        return True
    if name.startswith("service-account") and name.endswith(".json"):
        return True
    if path.suffix.lower() in _BLOCKED_EXTENSIONS:
        return True
    parts = tuple(p.lower() for p in path.parts)
    for i in range(max(0, len(parts) - 1)):
        if (parts[i], parts[i + 1]) in _BLOCKED_PATH_PAIRS:
            return True
    return False


def assert_safe_attachment(raw_path: Path, resolved_path: Path | None = None) -> None:
    """Reject credential/secret attachments (checking both symlink name and target) before API calls."""
    targets = [raw_path] if resolved_path is None or resolved_path == raw_path else [raw_path, resolved_path]
    for p in targets:
        if is_blocked_secret_path(p):
            raise ValueError(
                f"Sensitive file blocked for Free Tier safety: {p.name}. "
                "Never send credentials, private keys, or .env files to an external API."
            )


def _normalize_role_name(role: str | None) -> str | None:
    if not role or not role.strip():
        return None
    low = role.strip().lower()
    canonical = ROLE_ALIASES.get(low, low)
    if canonical not in ROLE_PRESETS:
        valid = ", ".join(sorted(ROLE_PRESETS))
        raise ValueError(f"Unknown role: {role!r}. Valid roles: {valid}")
    return canonical


def list_roles() -> dict[str, Any]:
    """List built-in specialized roles and their aliases."""
    aliases_by_role: dict[str, list[str]] = {r: [] for r in ROLE_PRESETS}
    for alias, target in sorted(ROLE_ALIASES.items()):
        aliases_by_role[target].append(alias)
    return {
        "roles": [
            {
                "role": name,
                "aliases": aliases_by_role.get(name, []),
                "description": cfg["description"],
                "default_temperature": cfg["default_temperature"],
            }
            for name, cfg in sorted(ROLE_PRESETS.items())
        ]
    }


def resolve_system_instruction(
    role: str | None,
    system_instruction: str | None,
) -> tuple[str | None, float]:
    """Resolve role preset + custom system instruction and return (prompt, default_temperature)."""
    canonical = _normalize_role_name(role)
    extra = system_instruction.strip() if system_instruction and system_instruction.strip() else None
    if canonical is None or canonical == "free":
        return extra, float(ROLE_PRESETS["free"]["default_temperature"])

    preset = ROLE_PRESETS[canonical]
    base_sys = str(preset["system_instruction"]).strip()
    combined = f"{base_sys}\n\nTask-specific instructions:\n{extra}" if extra else base_sys
    return combined, float(preset["default_temperature"])


def validate_attachment_paths(files: Sequence[str | Path] | None) -> list[Path]:
    """Validate attachment safety (symlink name + target) and existence prior to QuotaManager access."""
    if not files:
        return []
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in files:
        raw_path = Path(raw).expanduser()
        assert_safe_attachment(raw_path)
        target = raw_path.resolve()
        assert_safe_attachment(raw_path, target)
        if target in seen:
            continue
        seen.add(target)
        if not target.is_file():
            raise FileNotFoundError(f"Attachment not found: {target}")
        resolved.append(target)
    return resolved


def build_agent_contents(
    router: GeminiRouter,
    client: Any,
    key_id: str,
    prompt: str,
    files: Sequence[str | Path] | None = None,
) -> Any:
    """Build Gemini `contents` payload (inline UTF-8 text <= 2 MB; media/PDFs via FilesCache)."""
    resolved_files = validate_attachment_paths(files)
    if not resolved_files:
        return prompt

    media_parts: list[Any] = []
    inline_blocks: list[str] = []

    for path in resolved_files:
        ext = path.suffix.lower()
        mime = guess_mime_type(path)
        is_media = ext in _MEDIA_EXTENSIONS or mime == "application/pdf" or mime.startswith(
            ("image/", "audio/", "video/")
        )
        if is_media:
            media_parts.append(router.files_cache.get_or_upload(client, key_id, path, mime_type=mime))
            continue

        size = path.stat().st_size
        if size <= _INLINE_TEXT_MAX_BYTES:
            raw_bytes = path.read_bytes()
            if b"\x00" not in raw_bytes:
                try:
                    decoded = raw_bytes.decode("utf-8")
                    inline_blocks.append(
                        f"--- ATTACHED FILE: {path.name} ---\n"
                        f"{decoded}\n"
                        f"--- END FILE: {path.name} ---"
                    )
                    continue
                except UnicodeDecodeError:
                    pass

        upload_mime = "text/plain" if mime == "application/octet-stream" else mime
        media_parts.append(router.files_cache.get_or_upload(client, key_id, path, mime_type=upload_mime))

    text_payload = "\n\n".join([*inline_blocks, prompt]) if inline_blocks else prompt
    if not media_parts:
        return text_payload
    return [*media_parts, text_payload]


def _write_output_atomic(path: Path, text: str, parsed: Any) -> int:
    if parsed is not None:
        return atomic_write_json(path, parsed)
    return atomic_write_text(path, text)


def _parse_schema_arg(json_schema: dict[str, Any] | str | None) -> dict[str, Any] | None:
    if json_schema is None:
        return None
    if isinstance(json_schema, dict):
        return json_schema
    if isinstance(json_schema, str):
        raw = json_schema.strip()
        if not raw:
            return None
        loaded = json.loads(raw)
        if not isinstance(loaded, dict):
            raise ValueError("json_schema JSON string must decode to an object.")
        return loaded
    raise ValueError("json_schema must be dict, JSON string, or None.")


def _check_existing_valid_output(
    out_path: str | None,
    expect_json: bool,
) -> tuple[Path, int, str, Any] | None:
    if not out_path:
        return None
    resolved = Path(out_path).expanduser().resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        return None
    try:
        content = resolved.read_text(encoding="utf-8")
    except OSError:
        return None
    if not content.strip():
        return None
    parsed: Any = None
    if expect_json:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return None
    return resolved, resolved.stat().st_size, content, parsed


def _make_preview(text: str, parsed: Any, limit: int = 400) -> str:
    raw = json.dumps(parsed, ensure_ascii=False) if parsed is not None else text
    compact = " ".join(raw.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _count_severities(achados: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts = {"critico": 0, "alto": 0, "medio": 0, "baixo": 0}
    for item in achados:
        sev = str(item.get("severidade", "")).lower()
        if sev in counts:
            counts[sev] += 1
    return counts


def _prepare_web_context(
    prompt: str,
    urls: Sequence[str] | None,
    web_search: bool,
    search_query: str | None,
) -> tuple[str, bool, list[dict[str, str]]]:
    """Validate URLs, fetch private/local endpoints locally, and run optional public web search."""
    validated_urls = [validate_http_url(u) for u in (urls or [])]
    extra_sections: list[str] = []
    enable_url_context = False
    web_sources: list[dict[str, str]] = []

    local_urls: list[str] = []
    public_urls: list[str] = []
    for u in validated_urls:
        if is_local_url(u):
            local_urls.append(u)
        else:
            public_urls.append(u)

    for u in local_urls:
        fetched = fetch_url_text(u)
        if fetched.get("ok"):
            extra_sections.append(
                f"--- LOCAL URL CONTENT: {fetched['url']} (title: {fetched.get('title') or 'untitled'}) ---\n"
                f"{fetched['text']}\n"
                f"--- END LOCAL URL: {u} ---"
            )
        else:
            extra_sections.append(
                f"--- LOCAL URL FETCH ERROR: {u} ---\n{fetched.get('error', 'unknown error')}"
            )

    if public_urls:
        enable_url_context = True
        missing_in_prompt = [u for u in public_urls if u not in prompt]
        if missing_in_prompt:
            extra_sections.append(
                "Public reference URLs to inspect via url_context:\n"
                + "\n".join(f"- {u}" for u in missing_in_prompt)
            )

    if web_search:
        query_text = (search_query or "").strip() or " ".join(prompt.split())[:240]
        search_res = search_web_public(query_text)
        lines: list[str] = []
        for idx, item in enumerate(search_res.get("results", []), start=1):
            lines.append(
                f"{idx}. [{item['source']}] {item['title']} — {item['url']}\n   {item['snippet']}"
            )
            web_sources.append(
                {"source": item["source"], "title": item["title"], "url": item["url"]}
            )
        if lines:
            extra_sections.append(
                f"--- PUBLIC WEB SEARCH RESULTS ({query_text}) ---\n"
                + "\n".join(lines)
                + "\n--- END WEB SEARCH ---"
            )

    if not extra_sections:
        return prompt, enable_url_context, web_sources
    return "\n\n".join([*extra_sections, prompt]), enable_url_context, web_sources


class GeminiAgentPool:
    """Multi-key Gemini agent pool sharing quota_state.json and files_cache.json via file locks."""

    def __init__(
        self,
        settings: Settings | None = None,
        client_factory: Callable[[str], Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._client_factory = client_factory
        self._sleep_fn = sleep_fn
        self.fallback_router = GeminiRouter(
            settings=self.settings,
            client_factory=client_factory,
            sleep_fn=sleep_fn,
        )
        self.key_routers: list[GeminiRouter] = [
            GeminiRouter(
                settings=dataclasses.replace(self.settings, keys=(k,)),
                client_factory=client_factory,
                sleep_fn=sleep_fn,
            )
            for k in self.settings.keys
        ]
        self._key_router_map: dict[str, GeminiRouter] = {
            key_cfg.key_id: router
            for key_cfg, router in zip(self.settings.keys, self.key_routers)
        }

    def run_agent(
        self,
        *,
        prompt: str,
        role: str | None = None,
        system_instruction: str | None = None,
        files: Sequence[str | Path] | None = None,
        out_path: str | None = None,
        json_schema: dict[str, Any] | str | None = None,
        json_mode: bool = False,
        tier: Literal["strong", "lite"] = "strong",
        allow_lite_fallback: bool = True,
        exclude_model: str | None = None,
        preferred_model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 16384,
        return_content: bool | None = None,
        urls: Sequence[str] | None = None,
        web_search: bool = False,
        search_query: str | None = None,
        google_search_grounding: bool = False,
        _key_router_index: int | None = None,
        _dedicated_router: GeminiRouter | None = None,
    ) -> dict[str, Any]:
        """Run a single Gemini subagent with role preset, attachments, web context, sanitized schema, and file handoff."""
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty.")

        canonical_role = _normalize_role_name(role)
        sys_instr, default_temp = resolve_system_instruction(canonical_role, system_instruction)
        eff_temp = default_temp if temperature is None else float(temperature)
        schema_dict = _parse_schema_arg(json_schema)
        mime_type = "application/json" if (json_mode and schema_dict is None) else None
        validated_files = validate_attachment_paths(files)
        effective_prompt, use_url_context, web_sources = _prepare_web_context(
            prompt, urls, web_search, search_query
        )

        def _invoke(router: GeminiRouter):
            return router.generate(
                tier=tier,
                contents_builder=lambda client, kid: build_agent_contents(
                    router, client, kid, effective_prompt, validated_files
                ),
                system_instruction=sys_instr,
                response_json_schema=schema_dict,
                response_mime_type=mime_type,
                temperature=eff_temp,
                max_output_tokens=max_output_tokens,
                exclude_model=exclude_model,
                preferred_model=preferred_model,
                allow_lite_fallback=allow_lite_fallback,
                enable_url_context=use_url_context,
                enable_google_search=google_search_grounding,
            )

        dedicated: GeminiRouter | None = _dedicated_router
        if dedicated is None and _key_router_index is not None and self.key_routers:
            dedicated = self.key_routers[_key_router_index % len(self.key_routers)]

        if dedicated is not None:
            try:
                resp = _invoke(dedicated)
            except QuotaExhaustedError:
                logger.warning(
                    "Dedicated key %s unavailable in tier %s; falling back to full pool.",
                    dedicated.settings.keys[0].key_id,
                    tier,
                )
                resp = _invoke(self.fallback_router)
        else:
            resp = _invoke(self.fallback_router)

        should_return_content = (out_path is None) if return_content is None else bool(return_content)

        result: dict[str, Any] = {
            "ok": True,
            "role": canonical_role or "free",
            "model": resp.model,
            "key_id": resp.key_id,
            "tier": resp.tier,
            "tokens_in": resp.tokens_in,
            "tokens_out": resp.tokens_out,
            "attempts": resp.attempts,
        }

        if out_path:
            resolved_out = Path(out_path).expanduser().resolve()
            written = _write_output_atomic(resolved_out, resp.text, resp.parsed)
            result["out_path"] = str(resolved_out)
            result["bytes_written"] = written
            result["preview"] = _make_preview(resp.text, resp.parsed)

        if should_return_content:
            result["text"] = resp.text
            if resp.parsed is not None:
                result["parsed"] = resp.parsed

        if web_sources:
            result["web_sources"] = web_sources
        if getattr(resp, "grounding", None):
            result["grounding"] = resp.grounding

        return result

    def run_parallel_batch(
        self,
        *,
        tasks: Sequence[BatchTaskSpec | dict[str, Any]],
        role: str | None = None,
        system_instruction: str | None = None,
        common_files: Sequence[str | Path] | None = None,
        json_schema: dict[str, Any] | str | None = None,
        json_mode: bool = False,
        tier: Literal["strong", "lite"] = "strong",
        allow_lite_fallback: bool = True,
        exclude_model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int = 16384,
        resume: bool = True,
        max_workers: int | None = None,
        return_content: bool | None = None,
        urls: Sequence[str] | None = None,
        web_search: bool = False,
        search_query: str | None = None,
        google_search_grounding: bool = False,
    ) -> dict[str, Any]:
        """Run a list of independent tasks concurrently across configured API keys with resume support."""
        specs = [
            t if isinstance(t, BatchTaskSpec) else BatchTaskSpec.model_validate(t)
            for t in tasks
        ]
        if not specs:
            return {
                "ok": True,
                "total": 0,
                "completed": 0,
                "skipped": 0,
                "failed": 0,
                "keys_used": [],
                "models_used": [],
                "tokens_in_total": 0,
                "tokens_out_total": 0,
                "results": [],
            }

        schema_dict = _parse_schema_arg(json_schema)
        expect_json = bool(schema_dict is not None or json_mode)
        ordered_results: list[dict[str, Any] | None] = [None] * len(specs)
        pending: list[tuple[int, int, BatchTaskSpec]] = []

        for idx, spec in enumerate(specs):
            if resume:
                existing = _check_existing_valid_output(spec.out_path, expect_json=expect_json)
                if existing is not None:
                    res_path, size_bytes, raw_content, parsed_obj = existing
                    entry: dict[str, Any] = {
                        "id": spec.id,
                        "ok": True,
                        "status": "skipped_existing",
                        "out_path": str(res_path),
                        "bytes_written": size_bytes,
                    }
                    if return_content is True:
                        entry["text"] = raw_content
                        if parsed_obj is not None:
                            entry["parsed"] = parsed_obj
                    ordered_results[idx] = entry
                    continue
            pending.append((idx, len(pending), spec))

        if pending and not self.settings.keys:
            raise ConfigurationError(
                "No Gemini API keys configured. Set GEMINI_API_KEY_1..N, GEMINI_API_KEY_<NAME>, or GEMINI_API_KEYS in .env."
            )

        if pending:
            ranked = self.fallback_router.quota.rank_keys_for_tier(tier)
            usable_ids = [kid for kid, usable in ranked if usable and kid in self._key_router_map]
            ordered_ids = usable_ids or [kid for kid, _ in ranked if kid in self._key_router_map]
            active_routers = [self._key_router_map[kid] for kid in ordered_ids] or list(self.key_routers)
            num_keys = len(active_routers)
            worker_cap = min(max(1, num_keys), 16) if max_workers is None else max(1, int(max_workers))
            workers = min(len(pending), worker_cap)
            key_locks = [threading.Lock() for _ in range(num_keys)]
            base_common = list(common_files or [])

            def _acquire_key_slot(seq_idx: int) -> int | None:
                preferred = seq_idx % num_keys
                if workers <= 1:
                    return None if num_keys > 1 else preferred
                if key_locks[preferred].acquire(blocking=False):
                    return preferred
                for offset in range(1, num_keys):
                    cand = (preferred + offset) % num_keys
                    if key_locks[cand].acquire(blocking=False):
                        return cand
                key_locks[preferred].acquire()
                return preferred

            def _worker(orig_idx: int, seq_idx: int, spec: BatchTaskSpec) -> tuple[int, dict[str, Any]]:
                slot = _acquire_key_slot(seq_idx)
                try:
                    merged_files = [*base_common, *spec.files]
                    merged_urls = [*(urls or []), *spec.urls]
                    res = self.run_agent(
                        prompt=spec.prompt,
                        role=spec.role or role,
                        system_instruction=spec.system_instruction or system_instruction,
                        files=merged_files or None,
                        out_path=spec.out_path,
                        json_schema=schema_dict,
                        json_mode=json_mode,
                        tier=tier,
                        allow_lite_fallback=allow_lite_fallback,
                        exclude_model=spec.exclude_model or exclude_model,
                        preferred_model=spec.preferred_model,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        return_content=return_content,
                        urls=merged_urls or None,
                        web_search=bool(web_search or spec.web_search),
                        search_query=spec.search_query or search_query,
                        google_search_grounding=google_search_grounding,
                        _dedicated_router=(active_routers[slot] if slot is not None else None),
                    )
                    res["id"] = spec.id
                    res["status"] = "completed"
                    return orig_idx, res
                except Exception as exc:
                    logger.warning("Batch task %s failed: %s", spec.id, exc)
                    return orig_idx, {
                        "id": spec.id,
                        "ok": False,
                        "status": "failed",
                        "error": str(exc),
                    }
                finally:
                    if slot is not None and workers > 1:
                        key_locks[slot].release()

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(_worker, orig_idx, seq_idx, spec)
                    for orig_idx, seq_idx, spec in pending
                ]
                for fut in concurrent.futures.as_completed(futures):
                    orig_idx, res = fut.result()
                    ordered_results[orig_idx] = res

        final_results = [r for r in ordered_results if r is not None]
        completed = sum(1 for r in final_results if r.get("status") == "completed")
        skipped = sum(1 for r in final_results if r.get("status") == "skipped_existing")
        failed = sum(1 for r in final_results if not r.get("ok"))
        keys_used = sorted({str(r["key_id"]) for r in final_results if r.get("key_id")})
        models_used = sorted({str(r["model"]) for r in final_results if r.get("model")})
        tokens_in_total = sum(int(r.get("tokens_in", 0) or 0) for r in final_results)
        tokens_out_total = sum(int(r.get("tokens_out", 0) or 0) for r in final_results)

        return {
            "ok": failed == 0,
            "total": len(final_results),
            "completed": completed,
            "skipped": skipped,
            "failed": failed,
            "keys_used": keys_used,
            "models_used": models_used,
            "tokens_in_total": tokens_in_total,
            "tokens_out_total": tokens_out_total,
            "results": final_results,
        }

    def review_artifact(
        self,
        *,
        artifact_path: str,
        mode: Literal["adversarial", "blind", "editorial", "security"] = "adversarial",
        criteria: str = "",
        reference_files: Sequence[str | Path] | None = None,
        out_json: str | None = None,
        exclude_model: str | None = None,
        tier: Literal["strong", "lite"] = "strong",
        allow_lite_fallback: bool = True,
        max_output_tokens: int = 16384,
    ) -> dict[str, Any]:
        """Run cross-model structured review (adversarial/blind/editorial/security) on a local artifact."""
        raw_target = Path(artifact_path).expanduser()
        assert_safe_attachment(raw_target)
        target = raw_target.resolve()
        assert_safe_attachment(raw_target, target)
        if not target.is_file():
            raise FileNotFoundError(f"Review artifact not found: {target}")

        mode_instructions = {
            "adversarial": (
                "ADVERSARIAL MODE: Assume the artifact contains hidden defects, logical flaws, factual errors, "
                "or broken edge cases. Try to refute claims with concrete evidence without inventing fake issues."
            ),
            "blind": (
                "BLIND VALIDATION MODE: Evaluate independently without assuming the draft is right; check ambiguity, "
                "completeness against reference files, and internal consistency."
            ),
            "editorial": (
                "EDITORIAL MODE: Verify clarity, natural phrasing, UTF-8 accents where applicable, terminological accuracy, "
                "structure, and absence of redundancy."
            ),
            "security": (
                "SECURITY MODE: Hunt for leaked credentials/PII, SSRF, injection, access-control bypasses, unsafe redirects, "
                "missing input validation, temporary file races, and insecure defaults."
            ),
        }
        if mode not in mode_instructions:
            raise ValueError(f"Invalid review mode: {mode!r}")

        sys_instr, _ = resolve_system_instruction(
            "reviewer" if mode != "blind" else "validator",
            mode_instructions[mode],
        )

        all_files: list[Path | str] = [target, *(reference_files or [])]
        validated_files = validate_attachment_paths(all_files)

        criteria_block = f"\n\nSpecific criteria:\n{criteria.strip()}" if criteria.strip() else ""
        prompt = (
            f"Audit the primary artifact `{target.name}` (first attachment). "
            f"Remaining attachments, if any, are reference sources.{criteria_block}\n\n"
            "Classify findings by severity (critico, alto, medio, baixo) citing location and concrete evidence."
        )

        resp = self.fallback_router.generate(
            tier=tier,
            contents_builder=lambda client, kid: build_agent_contents(
                self.fallback_router, client, kid, prompt, validated_files
            ),
            system_instruction=sys_instr,
            response_schema=ReviewReport,
            temperature=0.1,
            max_output_tokens=max_output_tokens,
            exclude_model=exclude_model,
            allow_lite_fallback=allow_lite_fallback,
        )

        report_dict = resp.parsed.model_dump()
        achados = report_dict.get("achados", [])
        contagem = _count_severities(achados)

        payload_full = {
            **report_dict,
            "_meta": {
                "model": resp.model,
                "key_id": resp.key_id,
                "tier": resp.tier,
                "mode": mode,
                "artifact_path": str(target),
                "exclude_model": exclude_model,
                "tokens_in": resp.tokens_in,
                "tokens_out": resp.tokens_out,
            },
        }

        crit_high = [a for a in achados if a.get("severidade") in ("critico", "alto")]
        summary: dict[str, Any] = {
            "ok": True,
            "veredito": report_dict.get("veredito"),
            "mode": mode,
            "model": resp.model,
            "key_id": resp.key_id,
            "tier": resp.tier,
            "contagem_severidade": contagem,
            "total_achados": len(achados),
            "resumo": report_dict.get("resumo"),
            "achados_criticos_altos": crit_high,
        }

        if out_json:
            resolved_out = Path(out_json).expanduser().resolve()
            atomic_write_json(resolved_out, payload_full)
            summary["out_json"] = str(resolved_out)
        else:
            summary["relatorio"] = payload_full

        return summary

    def inspect_web(
        self,
        *,
        url: str,
        criteria: str = "",
        out_dir: str | None = None,
        out_json: str | None = None,
        viewports: Sequence[ViewportSpec | dict[str, Any]] | None = None,
        actions: Sequence[WebActionSpec | dict[str, Any]] | None = None,
        full_page: bool = True,
        analyze_with_gemini: bool = True,
        tier: Literal["lite", "strong"] = "lite",
        allow_lite_fallback: bool = True,
        exclude_model: str | None = None,
        ignore_https_errors: bool = False,
        max_output_tokens: int = 16384,
    ) -> dict[str, Any]:
        """Hybrid web audit: headless Playwright screenshots/DOM telemetry + optional Gemini vision analysis."""
        capture = inspect_webpage(
            url,
            out_dir=out_dir,
            viewports=viewports,
            actions=actions,
            full_page=full_page,
            ignore_https_errors=ignore_https_errors,
        )

        if not analyze_with_gemini:
            return {
                "ok": True,
                "url": capture["url"],
                "analyzed_with_gemini": False,
                "telemetry_summary": capture["telemetry_summary"],
                "screenshots": capture["screenshots"],
                "out_dir": capture["out_dir"],
                "telemetry_json": capture["telemetry_json"],
            }

        compact_telemetry = {
            "url": capture["url"],
            "viewports": [
                {
                    "viewport": vp["viewport"],
                    "title": vp.get("title"),
                    "final_url": vp.get("final_url"),
                    "horizontal_overflow_px": vp.get("horizontal_overflow_px"),
                    "scroll_width": vp.get("scroll_width"),
                    "viewport_width": vp.get("viewport_width"),
                    "scroll_height": vp.get("scroll_height"),
                    "broken_images": vp.get("broken_images"),
                    "missing_alt_images_count": vp.get("missing_alt_images_count"),
                    "unlabeled_interactive": vp.get("unlabeled_interactive"),
                    "console_errors": vp.get("console_errors"),
                    "page_errors": vp.get("page_errors"),
                    "failed_requests": vp.get("failed_requests"),
                    "http_errors": vp.get("http_errors"),
                    "actions": vp.get("actions"),
                    "headings": vp.get("headings"),
                    "visible_text_excerpt": str(vp.get("visible_text_excerpt", ""))[:900],
                }
                for vp in capture["telemetry"].get("viewports", [])
            ],
        }

        sys_instr, _ = resolve_system_instruction(
            "reviewer",
            (
                "Perform visual and functional frontend QA from the desktop/mobile screenshots and real Playwright telemetry "
                "(horizontal overflow, broken images, console/network errors, contrast, layout alignment, accessibility, UX). "
                "Ground every finding strictly in the provided captures and telemetry."
            ),
        )
        criteria_block = f"\n\nSpecific audit criteria:\n{criteria.strip()}" if criteria.strip() else ""
        prompt = (
            f"Audit the rendered web page `{capture['url']}` using the attached screenshots and telemetry.{criteria_block}\n\n"
            f"Playwright telemetry (JSON):\n```json\n{json.dumps(compact_telemetry, ensure_ascii=False, indent=2)}\n```"
        )
        validated_shots = validate_attachment_paths(capture["screenshots"])

        resp = self.fallback_router.generate(
            tier=tier,
            contents_builder=lambda client, kid: build_agent_contents(
                self.fallback_router, client, kid, prompt, validated_shots
            ),
            system_instruction=sys_instr,
            response_schema=WebAuditReport,
            temperature=0.15,
            max_output_tokens=max_output_tokens,
            exclude_model=exclude_model,
            allow_lite_fallback=allow_lite_fallback,
        )

        report_dict = resp.parsed.model_dump()
        achados = report_dict.get("achados", [])
        contagem = _count_severities(achados)

        audit_path = (
            Path(out_json).expanduser().resolve()
            if out_json
            else Path(capture["out_dir"]) / "audit.json"
        )
        payload_full = {
            **report_dict,
            "telemetry": capture["telemetry"],
            "_meta": {
                "model": resp.model,
                "key_id": resp.key_id,
                "tier": resp.tier,
                "url": capture["url"],
                "exclude_model": exclude_model,
                "tokens_in": resp.tokens_in,
                "tokens_out": resp.tokens_out,
            },
        }
        atomic_write_json(audit_path, payload_full)

        return {
            "ok": True,
            "url": capture["url"],
            "analyzed_with_gemini": True,
            "veredito": report_dict.get("veredito"),
            "model": resp.model,
            "key_id": resp.key_id,
            "tier": resp.tier,
            "contagem_severidade": contagem,
            "total_achados": len(achados),
            "resumo": report_dict.get("resumo"),
            "achados_criticos_altos": [
                a for a in achados if a.get("severidade") in ("critico", "alto")
            ],
            "telemetry_summary": capture["telemetry_summary"],
            "screenshots": capture["screenshots"],
            "out_dir": capture["out_dir"],
            "telemetry_json": capture["telemetry_json"],
            "out_json": str(audit_path),
        }
