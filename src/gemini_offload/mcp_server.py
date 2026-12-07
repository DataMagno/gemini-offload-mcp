"""Stdio MCP server exposing gemini-offload-mcp multi-key Gemini subagent tools."""
from __future__ import annotations

import json
import logging
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from .agents import BatchTaskSpec, GeminiAgentPool, list_roles
from .config import Settings, resolve_candidate_env_paths
from .web_tools import ViewportSpec, WebActionSpec, search_web_public


def _configure_logging(settings: Settings) -> None:
    """Keep stdout clean for JSON-RPC stdio; route all logs to stderr + rotating log file."""
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger("gemini_offload")
    root_logger.setLevel(logging.INFO)
    if root_logger.handlers:
        return

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(fmt)

    file_handler = RotatingFileHandler(
        settings.log_path, maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)

    root_logger.addHandler(stderr_handler)
    root_logger.addHandler(file_handler)


def _resolve_watched_env_path(settings: Settings) -> Path | None:
    if settings.env_file_path and settings.env_file_path.is_file():
        return settings.env_file_path
    for candidate in resolve_candidate_env_paths():
        if candidate.is_file():
            return candidate.resolve()
    return None


def _get_env_signature(path: Path | None) -> tuple[str, int, int] | None:
    if path is None or not path.is_file():
        return None
    try:
        st = path.stat()
        return (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


_POOL_LOCK = threading.Lock()
_SETTINGS = Settings.from_env()
_configure_logging(_SETTINGS)
_POOL = GeminiAgentPool(settings=_SETTINGS)
_ENV_SIG: tuple[str, int, int] | None = _get_env_signature(_resolve_watched_env_path(_SETTINGS))


def _get_pool() -> GeminiAgentPool:
    """Return the active pool, auto-reloading .env when edited, populated, or trimmed at runtime."""
    global _SETTINGS, _POOL, _ENV_SIG
    with _POOL_LOCK:
        watched = _resolve_watched_env_path(_SETTINGS)
        current_sig = _get_env_signature(watched)
        needs_reload = (
            current_sig != _ENV_SIG
            or (not _SETTINGS.keys and watched is not None)
        )
        if needs_reload:
            _SETTINGS = Settings.from_env(override_env=True)
            _configure_logging(_SETTINGS)
            _POOL = GeminiAgentPool(settings=_SETTINGS)
            _ENV_SIG = _get_env_signature(_resolve_watched_env_path(_SETTINGS))
            logging.getLogger("gemini_offload.mcp").info(
                "Reloaded configuration (%d key(s) configured).",
                len(_SETTINGS.keys),
            )
        return _POOL


mcp = MCPServer("gemini-offload")


def _dump(data: object) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.tool()
def gemini_offload_quota_status(include_slots: bool = False) -> str:
    """Return daily quota usage/balance (America/Los_Angeles); hides per-slot details by default to save tokens."""
    status = _get_pool().fallback_router.quota.get_status()
    if not include_slots:
        slots = status.pop("slots", [])
        status["slots_count"] = len(slots)
    num_keys = len(status.get("keys_configured", []))
    status["free_tier_guidance"] = {
        "keys_count": num_keys,
        "key_order": status.get("key_order", _get_pool().settings.key_order),
        "strong_real_rpd_approx": 45 * num_keys,
        "lite_rpd_approx": 1000 * num_keys,
        "note": (
            f"Empirically, Free Tier 'strong' averages ~45 calls/day per project key (~{45 * num_keys} combined "
            f"across {num_keys} key(s)) and 'lite' provides ~1000/day per key (~{1000 * num_keys} total); keys added "
            "to .env hot-reload automatically and rotate newest-first."
        ),
    }
    return _dump(status)


@mcp.tool()
def gemini_offload_list_models() -> str:
    """Query the Gemini API to verify which strong and lite models are active on the configured keys."""
    return _dump(_get_pool().fallback_router.list_models())


@mcp.tool()
def gemini_offload_list_roles() -> str:
    """List built-in specialized agent roles and language aliases."""
    return _dump(list_roles())


@mcp.tool()
def gemini_offload_run(
    prompt: str,
    role: str | None = None,
    system_instruction: str | None = None,
    files: list[str] | None = None,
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
    urls: list[str] | None = None,
    web_search: bool = False,
    search_query: str | None = None,
) -> str:
    """Run one Gemini subagent with role preset, file attachments, URLs, public web search, sanitized schema, and optional file handoff."""
    return _dump(
        _get_pool().run_agent(
            prompt=prompt,
            role=role,
            system_instruction=system_instruction,
            files=files,
            out_path=out_path,
            json_schema=json_schema,
            json_mode=json_mode,
            tier=tier,
            allow_lite_fallback=allow_lite_fallback,
            exclude_model=exclude_model,
            preferred_model=preferred_model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            return_content=return_content,
            urls=urls,
            web_search=web_search,
            search_query=search_query,
        )
    )


@mcp.tool()
def gemini_offload_batch(
    tasks: list[BatchTaskSpec],
    role: str | None = None,
    system_instruction: str | None = None,
    common_files: list[str] | None = None,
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
    urls: list[str] | None = None,
    web_search: bool = False,
    search_query: str | None = None,
) -> str:
    """Run tasks concurrently across configured API keys with incremental out_path resume and compact reporting."""
    return _dump(
        _get_pool().run_parallel_batch(
            tasks=tasks,
            role=role,
            system_instruction=system_instruction,
            common_files=common_files,
            json_schema=json_schema,
            json_mode=json_mode,
            tier=tier,
            allow_lite_fallback=allow_lite_fallback,
            exclude_model=exclude_model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            resume=resume,
            max_workers=max_workers,
            return_content=return_content,
            urls=urls,
            web_search=web_search,
            search_query=search_query,
        )
    )


@mcp.tool()
def gemini_offload_review(
    artifact_path: str,
    mode: Literal["adversarial", "blind", "editorial", "security"] = "adversarial",
    criteria: str = "",
    reference_files: list[str] | None = None,
    out_json: str | None = None,
    exclude_model: str | None = None,
    tier: Literal["strong", "lite"] = "strong",
    allow_lite_fallback: bool = True,
    max_output_tokens: int = 16384,
) -> str:
    """Cross-model structured audit (adversarial/blind/editorial/security) saving full JSON and returning top findings."""
    return _dump(
        _get_pool().review_artifact(
            artifact_path=artifact_path,
            mode=mode,
            criteria=criteria,
            reference_files=reference_files,
            out_json=out_json,
            exclude_model=exclude_model,
            tier=tier,
            allow_lite_fallback=allow_lite_fallback,
            max_output_tokens=max_output_tokens,
        )
    )


@mcp.tool()
def gemini_offload_web_search(
    query: str,
    sources: list[str] | None = None,
    max_results: int = 8,
) -> str:
    """Search MDN, Wikipedia, DuckDuckGo, StackOverflow, and GitHub APIs concurrently without consuming Gemini quota."""
    return _dump(search_web_public(query, sources=sources, max_results=max_results))


@mcp.tool()
def gemini_offload_inspect_web(
    url: str,
    criteria: str = "",
    out_dir: str | None = None,
    out_json: str | None = None,
    viewports: list[ViewportSpec] | None = None,
    actions: list[WebActionSpec] | None = None,
    full_page: bool = True,
    analyze_with_gemini: bool = True,
    tier: Literal["lite", "strong"] = "lite",
    allow_lite_fallback: bool = True,
    exclude_model: str | None = None,
    ignore_https_errors: bool = False,
) -> str:
    """Hybrid Playwright + Gemini vision frontend audit: captures desktop/mobile screenshots and DOM/console/network telemetry."""
    return _dump(
        _get_pool().inspect_web(
            url=url,
            criteria=criteria,
            out_dir=out_dir,
            out_json=out_json,
            viewports=viewports,
            actions=actions,
            full_page=full_page,
            analyze_with_gemini=analyze_with_gemini,
            tier=tier,
            allow_lite_fallback=allow_lite_fallback,
            exclude_model=exclude_model,
            ignore_https_errors=ignore_https_errors,
        )
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
