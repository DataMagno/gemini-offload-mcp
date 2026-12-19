"""Local OpenAI-compatible gateway for OpenCode.

Exposes an OpenAI-style /v1/chat/completions endpoint backed by:

- Gemini Neon through the OpenUI (Thesys) API with multi-key rotation
  (``neon`` / ``neon-orchestrator``).
- Gemini Flash/Hydrogen/Flash-Lite through the existing gemini-offload
  multi-key pool (``hydrogen``, ``flash``, ``flash-lite``).
- An orchestrator alias (``neon-orchestrator``) where Neon receives an internal
  ``delegate_to_gemini`` tool and can dispatch subtasks to the Gemini worker
  pool (strong = Hydrogen/Flash, lite = Flash-Lite) before answering. OpenCode's
  own tools are passed through to Neon untouched.

Run with::

    python -m gemini_offload.gateway --host 127.0.0.1 --port 8787
    gemini-offload gateway --port 8787
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import threading
import time
import urllib.error
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

from .agents import GeminiAgentPool, list_roles
from .client import ConfigurationError, GeminiCallError, QuotaExhaustedError
from .config import Settings
from .openui import (
    OpenUIError,
    OpenUIKey,
    OpenUIQuotaError,
    OpenUIRouter,
    OpenUISettings,
    load_openui_settings,
)

logger = logging.getLogger("gemini_offload.gateway")

DELEGATE_TOOL_NAME = "delegate_to_gemini"
DEFAULT_MAX_ORCHESTRATOR_ROUNDS = 6
MAX_DELEGATE_TASKS = 16
MAX_DELEGATE_TEXT_CHARS = 24000
MAX_REQUEST_BYTES = 64 * 1024 * 1024

ORCHESTRATOR_ALIASES = frozenset(
    {"neon-orchestrator", "orchestrator", "carbon-orchestrator", "orchestrator-carbon"}
)
CARBON_ORCHESTRATOR_ALIASES = frozenset({"carbon-orchestrator", "orchestrator-carbon"})
NEON_ALIASES = frozenset({"neon", "gemini-4-neon", "gemini-neon"})


def _is_free_openui_model(model: str) -> bool:
    """Only *-free OpenUI models are allowed (paid models require credits/BYOK)."""
    return model.strip().lower().endswith("-free")

GEMINI_ALIASES: dict[str, tuple[str, str | None]] = {
    "helium": ("strong", "gemini-helium"),
    "hydrogen": ("strong", "gemini-4-hydrogen"),
    "flash": ("strong", "gemini-3.6-flash"),
    "flash-lite": ("lite", "gemini-3.5-flash-lite"),
    "strong": ("strong", None),
    "lite": ("lite", None),
}

PROVIDER_MODELS: tuple[dict[str, Any], ...] = (
    {"id": "neon-orchestrator", "name": "Neon Orchestrator (OpenUI + Gemini offload)"},
    {"id": "carbon-orchestrator", "name": "Carbon Orchestrator (OpenUI + Gemini offload)"},
    {"id": "hydrogen", "name": "Hydrogen (Gemini offload strong)"},
    {"id": "helium", "name": "Helium (Gemini offload strong)"},
    {"id": "flash", "name": "Flash (Gemini offload strong)"},
    {"id": "flash-lite", "name": "Flash Lite (Gemini offload lite)"},
)


# ---------------------------------------------------------------------------
# Gateway state with .env hot-reload
# ---------------------------------------------------------------------------


def _resolve_watched_env(env_file: str | Path | None) -> Path | None:
    from .config import resolve_candidate_env_paths

    for candidate in resolve_candidate_env_paths(env_file):
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def _env_signature(path: Path | None) -> tuple[str, int, int] | None:
    if path is None:
        return None
    try:
        st = path.stat()
        return (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


@dataclass
class Runtime:
    gemini_settings: Settings
    pool: GeminiAgentPool
    openui_settings: OpenUISettings
    openui_router: OpenUIRouter
    env_signature: tuple[str, int, int] | None


class GatewayState:
    """Owns the Gemini pool + OpenUI router and reloads them when the .env changes."""

    def __init__(self, env_file: str | Path | None = None) -> None:
        self.env_file = env_file
        self._lock = threading.Lock()
        self._runtime: Runtime | None = None
        self._signature: tuple[str, int, int] | None = None
        self._initialized = False

    def _watch_path(self) -> Path | None:
        if self._runtime is not None and self._runtime.gemini_settings.env_file_path:
            return self._runtime.gemini_settings.env_file_path
        return _resolve_watched_env(self.env_file)

    def _build_runtime(self) -> Runtime:
        gemini_settings = Settings.from_env(env_file=self.env_file, override_env=True)
        pool = GeminiAgentPool(settings=gemini_settings)
        openui_settings = load_openui_settings(env_file=self.env_file, cache_dir=gemini_settings.cache_dir)
        openui_router = OpenUIRouter(openui_settings)
        sig = _env_signature(self._watch_path() or gemini_settings.env_file_path)
        logger.info(
            "Gateway runtime ready: %d OpenUI key(s), %d Gemini key(s), neon_model=%s, carbon_model=%s, env=%s",
            len(openui_settings.keys),
            len(gemini_settings.keys),
            openui_settings.neon_model,
            openui_settings.carbon_model,
            gemini_settings.env_file_path,
        )
        return Runtime(
            gemini_settings=gemini_settings,
            pool=pool,
            openui_settings=openui_settings,
            openui_router=openui_router,
            env_signature=sig,
        )

    def get(self) -> Runtime:
        with self._lock:
            if not self._initialized:
                self._runtime = self._build_runtime()
                self._signature = self._runtime.env_signature
                self._initialized = True
                return self._runtime

            watched = self._watch_path()
            current_sig = _env_signature(watched)
            if current_sig != self._signature:
                logger.info("Detected .env change; reloading gateway runtime.")
                try:
                    self._runtime = self._build_runtime()
                    self._signature = self._runtime.env_signature
                except Exception as exc:  # keep serving with the previous runtime
                    logger.warning("Config reload failed (%s: %s); keeping previous runtime.", type(exc).__name__, exc)
            assert self._runtime is not None
            return self._runtime


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _roles_for_tool() -> list[str]:
    try:
        roles = list_roles().get("roles", [])
        names = [str(r.get("role") or r.get("name")) for r in roles if isinstance(r, dict)]
        names = [n for n in names if n]
        if names:
            return names
    except Exception:  # pragma: no cover - defensive
        pass
    return ["free", "coder", "researcher", "architect", "reviewer", "writer"]


def build_delegate_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": DELEGATE_TOOL_NAME,
            "description": (
                "Delegate focused subtasks to Gemini workers powered by the local gemini-offload pool "
                "(rotating Gemini API keys, no OpenUI quota). Use it to offload heavy reading, extraction, "
                "drafting, code review or parallel research and then continue reasoning with the results. "
                "Tier 'strong' uses Gemini Hydrogen/Flash; tier 'lite' uses Flash-Lite for cheap/fast tasks. "
                "Workers cannot call tools or edit files: give them the full relevant context in 'task'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "description": "Tasks executed in parallel by Gemini workers.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "task": {"type": "string", "description": "Self-contained task and context."},
                                "tier": {
                                    "type": "string",
                                    "enum": ["strong", "lite"],
                                    "description": "Worker tier. Default strong.",
                                },
                                "role": {
                                    "type": "string",
                                    "enum": _roles_for_tool(),
                                    "description": "Optional role preset.",
                                },
                                "system_instruction": {
                                    "type": "string",
                                    "description": "Optional extra system instruction.",
                                },
                            },
                            "required": ["task"],
                        },
                    }
                },
                "required": ["tasks"],
            },
        },
    }


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _run_delegate_task(pool: GeminiAgentPool, task: Any) -> dict[str, Any]:
    if not isinstance(task, dict):
        return {"ok": False, "error": "Each task must be an object with a 'task' string."}
    prompt = task.get("task")
    if not isinstance(prompt, str) or not prompt.strip():
        return {"ok": False, "error": "Task is missing a non-empty 'task' string."}
    tier = str(task.get("tier") or "strong").lower()
    if tier not in ("strong", "lite"):
        return {"ok": False, "error": f"Invalid tier {task.get('tier')!r}; expected 'strong' or 'lite'."}
    role = task.get("role") if isinstance(task.get("role"), str) else None
    sys_instr = task.get("system_instruction") if isinstance(task.get("system_instruction"), str) else None

    try:
        result = pool.run_agent(
            prompt=prompt,
            role=role,
            system_instruction=sys_instr,
            tier=tier,  # type: ignore[arg-type]
            allow_lite_fallback=(tier == "strong"),
            return_content=True,
            max_output_tokens=16384,
        )
    except QuotaExhaustedError as exc:
        return {"ok": False, "tier": tier, "error": f"Gemini quota exhausted: {exc}"}
    except ConfigurationError as exc:
        return {"ok": False, "tier": tier, "error": f"Gemini configuration error: {exc}"}
    except GeminiCallError as exc:
        return {"ok": False, "tier": tier, "error": f"Gemini call failed: {exc}"}
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "tier": tier, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "ok": True,
        "model": result.get("model"),
        "tier": result.get("tier", tier),
        "role": result.get("role"),
        "key_id": result.get("key_id"),
        "text": _truncate(str(result.get("text") or ""), MAX_DELEGATE_TEXT_CHARS),
    }


def execute_delegate_tool(pool: GeminiAgentPool, arguments: Any) -> str:
    """Parse a delegate_to_gemini call and execute its tasks in parallel.

    Always returns a compact JSON string suitable as a tool message content.
    """
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return json.dumps({"ok": False, "error": f"Invalid JSON arguments: {exc.msg}"}, ensure_ascii=False)
    elif isinstance(arguments, dict):
        parsed = arguments
    else:
        return json.dumps({"ok": False, "error": "Arguments must be a JSON object."}, ensure_ascii=False)

    if not isinstance(parsed, dict):
        return json.dumps({"ok": False, "error": "Arguments must be a JSON object."}, ensure_ascii=False)

    tasks = parsed.get("tasks")
    if tasks is None and isinstance(parsed.get("task"), str):
        tasks = [{"task": parsed["task"], "tier": parsed.get("tier", "strong")}]
    if not isinstance(tasks, list) or not tasks:
        return json.dumps({"ok": False, "error": "Provide a non-empty 'tasks' array."}, ensure_ascii=False)
    if len(tasks) > MAX_DELEGATE_TASKS:
        return json.dumps(
            {"ok": False, "error": f"Too many tasks ({len(tasks)}); maximum is {MAX_DELEGATE_TASKS}."},
            ensure_ascii=False,
        )

    workers = min(8, len(tasks))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(lambda task: _run_delegate_task(pool, task), tasks))

    return json.dumps({"ok": True, "results": results}, ensure_ascii=False)


def _sum_usage(total: dict[str, int], usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + int(value)


def orchestrate_chat(
    body: dict[str, Any],
    openui_router: OpenUIRouter,
    openui_settings: OpenUISettings,
    pool: GeminiAgentPool,
    *,
    max_rounds: int = DEFAULT_MAX_ORCHESTRATOR_ROUNDS,
    base_model: str | None = None,
) -> dict[str, Any]:
    """Run an orchestrator loop (Neon or Carbon) and return an OpenAI completion payload."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty array.")
    alias = str(body.get("model") or "neon-orchestrator")
    orchestrator_model = base_model or openui_settings.neon_model
    if not _is_free_openui_model(orchestrator_model):
        raise ValueError(
            f"Paid OpenUI model is disabled in Neon Router: {orchestrator_model!r}. Use a *-free model."
        )

    client_tools = body.get("tools") if isinstance(body.get("tools"), list) else []
    tools: list[Any] = [
        t
        for t in copy.deepcopy(client_tools)
        if not (isinstance(t, dict) and (t.get("function") or {}).get("name") == DELEGATE_TOOL_NAME)
    ]
    tools.append(build_delegate_tool())

    working_messages = copy.deepcopy(messages)
    base_payload = copy.deepcopy(body)
    base_payload.pop("stream", None)
    base_payload.pop("stream_options", None)
    base_payload["model"] = orchestrator_model
    base_payload["stream"] = False
    base_payload["tools"] = tools
    if "tool_choice" in base_payload and base_payload["tool_choice"] == "none":
        # The orchestrator still needs its internal delegation tool.
        base_payload["tool_choice"] = "auto"

    usage_total: dict[str, int] = {}
    last_data: dict[str, Any] | None = None

    for round_idx in range(max(1, max_rounds)):
        payload = copy.deepcopy(base_payload)
        payload["messages"] = working_messages
        payload["tools"] = tools
        data, _key = openui_router.chat_json(payload)
        last_data = data
        _sum_usage(usage_total, data.get("usage"))

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise OpenUIError(f"OpenUI response missing choices: {json.dumps(data)[:300]}")
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
        delegate_calls = [
            tc
            for tc in tool_calls
            if isinstance(tc, dict) and ((tc.get("function") or {}).get("name") == DELEGATE_TOOL_NAME)
        ]
        native_calls = [
            tc
            for tc in tool_calls
            if not (isinstance(tc, dict) and ((tc.get("function") or {}).get("name") == DELEGATE_TOOL_NAME))
        ]

        if not delegate_calls or native_calls:
            # Final answer or native OpenCode tool calls: return to the client.
            # If native calls were mixed with a delegation, never expose the
            # internal delegate tool or drop the native calls: return only the
            # native calls so OpenCode can execute them.
            final = copy.deepcopy(data)
            final["model"] = alias
            if usage_total:
                final["usage"] = usage_total
            if native_calls and len(native_calls) != len(tool_calls):
                choice = final["choices"][0]
                message = choice.setdefault("message", {})
                message["tool_calls"] = copy.deepcopy(native_calls)
                choice["finish_reason"] = "tool_calls"
                if message.get("content") is None:
                    message["content"] = ""
            return final

        if round_idx >= max_rounds - 1:
            raise OpenUIError(
                f"Orchestrator exceeded {max_rounds} rounds while still requesting delegations."
            )

        results_by_call: dict[str, str] = {}
        normalized_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(delegate_calls):
            call_id = str(tc.get("id") or f"call_delegate_{round_idx}_{idx}")
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            result_json = execute_delegate_tool(pool, args)
            results_by_call[call_id] = result_json
            normalized_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": DELEGATE_TOOL_NAME,
                        "arguments": args if isinstance(args, str) else json.dumps(args or {}),
                    },
                }
            )

        assistant_content = msg.get("content")
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": assistant_content if assistant_content is not None else "",
            "tool_calls": normalized_calls,
        }
        working_messages.append(assistant_msg)
        for call in normalized_calls:
            working_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": results_by_call[call["id"]],
                }
            )

    raise OpenUIError(f"Orchestrator failed to produce a final response: {last_data}")  # pragma: no cover


# ---------------------------------------------------------------------------
# Gemini-backed direct models
# ---------------------------------------------------------------------------


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif part.get("type") == "image_url":
                    parts.append("[image omitted by local text gateway]")
        return "\n".join(p for p in parts if p)
    return str(content)


def _messages_to_gemini_prompt(messages: list[Any]) -> tuple[str, str | None]:
    system_parts: list[str] = []
    turns: list[str] = []
    user_count = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").lower()
        text = _content_to_text(msg.get("content"))
        if role == "system":
            if text.strip():
                system_parts.append(text)
        elif role == "user":
            user_count += 1
            turns.append(text if user_count == 1 and len(messages) == 1 else f"User:\n{text}")
        elif role == "assistant":
            turns.append(f"Assistant:\n{text}")
        elif role == "tool":
            turns.append(f"Tool result ({msg.get('tool_call_id', 'unknown')}):\n{text}")
    system_instruction = "\n\n".join(system_parts) if system_parts else None
    if len(messages) == 1 and user_count == 1:
        return turns[0], system_instruction
    return "\n\n".join(turns), system_instruction


def _gemini_route(body: dict[str, Any], pool: GeminiAgentPool, settings: Settings) -> tuple[str, str | None, str]:
    model = str(body.get("model") or "").strip()
    low = model.lower()
    tier: str | None = None
    preferred: str | None = None
    if low in GEMINI_ALIASES:
        tier, preferred = GEMINI_ALIASES[low]
    elif model in settings.strong_models:
        tier, preferred = "strong", model
    elif model in settings.lite_models:
        tier, preferred = "lite", model
    else:
        raise ValueError(f"Unknown Gemini-backed model: {model!r}")

    assert tier is not None
    allowed = settings.models_for_tier(tier)
    if preferred is not None and preferred not in allowed:
        # Alias points at an unconfigured model; let the router choose from the pool.
        preferred = None
    return tier, preferred, low


def gemini_chat(body: dict[str, Any], pool: GeminiAgentPool, settings: Settings) -> dict[str, Any]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty array.")
    tier, preferred, alias = _gemini_route(body, pool, settings)
    prompt, system_instruction = _messages_to_gemini_prompt(messages)
    if not prompt.strip():
        raise ValueError("No textual content found in messages.")

    raw_max = body.get("max_completion_tokens") or body.get("max_tokens")
    max_tokens = 16384
    if isinstance(raw_max, (int, float)) and raw_max > 0:
        max_tokens = int(min(max(raw_max, 256), 32768))

    result = pool.run_agent(
        prompt=prompt,
        role="free",
        system_instruction=system_instruction,
        tier=tier,  # type: ignore[arg-type]
        allow_lite_fallback=(tier == "strong"),
        preferred_model=preferred,
        return_content=True,
        max_output_tokens=max_tokens,
    )
    text = str(result.get("text") or "")
    tokens_in = int(result.get("tokens_in") or 0)
    tokens_out = int(result.get("tokens_out") or 0)
    return {
        "id": f"chatcmpl-local-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": str(body.get("model") or alias),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        },
    }


# ---------------------------------------------------------------------------
# Streaming helpers
# ---------------------------------------------------------------------------


def sse_chunks_from_completion(data: dict[str, Any], *, chunk_size: int = 160) -> Iterator[bytes]:
    """Convert a non-streaming chat.completion payload into OpenAI SSE events."""
    completion_id = str(data.get("id") or f"chatcmpl-local-{uuid.uuid4().hex[:16]}")
    created = int(data.get("created") or time.time())
    model = str(data.get("model") or "local")
    choices = data.get("choices") or [{}]
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = message.get("content")
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []

    def event(delta: dict[str, Any], finish_reason: str | None = None, usage: dict[str, Any] | None = None) -> bytes:
        payload: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}
            ],
        }
        if usage is not None:
            payload["usage"] = usage
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")

    yield event({"role": "assistant", "content": ""})
    if isinstance(content, str) and content:
        for i in range(0, len(content), chunk_size):
            yield event({"content": content[i : i + chunk_size]})

    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        arguments = fn.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        # OpenAI streaming shape: first chunk carries id/type/name, then argument fragments.
        yield event(
            {
                "tool_calls": [
                    {
                        "index": idx,
                        "id": tc.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": fn.get("name") or "", "arguments": ""},
                    }
                ]
            }
        )
        for i in range(0, len(arguments), chunk_size):
            yield event(
                {
                    "tool_calls": [
                        {
                            "index": idx,
                            "function": {"arguments": arguments[i : i + chunk_size]},
                        }
                    ]
                }
            )

    finish_reason = choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
    yield event({}, finish_reason=finish_reason)
    if isinstance(data.get("usage"), dict):
        final: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": data["usage"],
        }
        yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


class _BrokenClientConnection(Exception):
    pass


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], state: GatewayState) -> None:
        super().__init__(server_address, GatewayHandler)
        self.state = state


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GatewayHTTPServer  # type: ignore[assignment]

    # -- low-level helpers --------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise _BrokenClientConnection() from exc

    def _send_api_error(self, status: int, message: str, *, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type, "param": None}})

    def _start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _write_chunk(self, data: bytes) -> None:
        if not data:
            return
        try:
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise _BrokenClientConnection() from exc

    def _end_chunks(self) -> None:
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise _BrokenClientConnection() from exc

    # -- routing ------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            runtime = self.server.state.get()
            if path in ("/health", "/v1/health"):
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "models": [m["id"] for m in PROVIDER_MODELS],
                        "openui": runtime.openui_router.status(),
                        "gemini_keys": len(runtime.gemini_settings.keys),
                        "gemini_strong_models": list(runtime.gemini_settings.strong_models),
                        "gemini_lite_models": list(runtime.gemini_settings.lite_models),
                    },
                )
                return
            if path in ("/v1/models", "/models"):
                created = 0
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": m["id"],
                                "object": "model",
                                "created": created,
                                "owned_by": "neon-router",
                            }
                            for m in PROVIDER_MODELS
                        ],
                    },
                )
                return
            self._send_api_error(404, f"Unknown path: {path}")
        except _BrokenClientConnection:
            self.close_connection = True
            return
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("GET %s failed", path)
            try:
                self._send_api_error(500, f"Internal error: {exc}")
            except _BrokenClientConnection:
                pass

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_api_error(404, f"Unknown path: {path}")
            return
        try:
            length_header = self.headers.get("Content-Length")
            try:
                length = int(length_header) if length_header else 0
            except ValueError:
                length = 0
            if length <= 0:
                self._send_api_error(400, "Request body is required.")
                return
            if length > MAX_REQUEST_BYTES:
                self._send_api_error(413, f"Request body too large ({length} bytes).")
                return
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_api_error(400, f"Invalid JSON body: {exc}")
                return
            if not isinstance(body, dict):
                self._send_api_error(400, "Request body must be a JSON object.")
                return
            self._handle_chat(body)
        except _BrokenClientConnection:
            self.close_connection = True
            return
        except OpenUIQuotaError as exc:
            self._send_api_error(429, str(exc), err_type="rate_limit_error")
        except OpenUIError as exc:
            status = exc.status if isinstance(exc.status, int) and 400 <= exc.status <= 599 else 502
            self._send_api_error(status, str(exc))
        except QuotaExhaustedError as exc:
            self._send_api_error(429, str(exc), err_type="rate_limit_error")
        except ConfigurationError as exc:
            self._send_api_error(503, str(exc))
        except GeminiCallError as exc:
            self._send_api_error(502, str(exc))
        except ValueError as exc:
            self._send_api_error(400, str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("POST %s failed", path)
            try:
                self._send_api_error(500, f"Internal error: {exc}")
            except _BrokenClientConnection:
                pass

    def _handle_chat(self, body: dict[str, Any]) -> None:
        runtime = self.server.state.get()
        model = str(body.get("model") or "").strip()
        low = model.lower()
        if low.startswith(("neon-router/", "neon/")):
            alias = model.split("/", 1)[1]
            low = alias.lower()
        else:
            alias = model

        stream = bool(body.get("stream"))
        if low in ORCHESTRATOR_ALIASES:
            payload_body = dict(body)
            payload_body["model"] = alias or "neon-orchestrator"
            base_model = (
                runtime.openui_settings.carbon_model
                if low in CARBON_ORCHESTRATOR_ALIASES
                else runtime.openui_settings.neon_model
            )
            data = orchestrate_chat(
                payload_body,
                runtime.openui_router,
                runtime.openui_settings,
                runtime.pool,
                base_model=base_model,
            )
            self._send_completion(data, stream=stream)
            return

        if low in NEON_ALIASES:
            self._proxy_openui_chat(
                body,
                alias or "neon",
                runtime,
                stream=stream,
                upstream_model=runtime.openui_settings.neon_model,
            )
            return

        strong = {m.lower() for m in runtime.gemini_settings.strong_models}
        lite = {m.lower() for m in runtime.gemini_settings.lite_models}
        if low in GEMINI_ALIASES or low in strong or low in lite:
            data = gemini_chat(dict(body), runtime.pool, runtime.gemini_settings)
            self._send_completion(data, stream=stream)
            return

        if "/" in model:
            if not _is_free_openui_model(model):
                raise ValueError(
                    f"Paid OpenUI model is disabled in Neon Router: {model!r}. Use a *-free model."
                )
            self._proxy_openui_chat(
                body,
                alias or model,
                runtime,
                stream=stream,
                upstream_model=model,
            )
            return

        raise ValueError(f"Unknown model: {model!r}")

    def _send_completion(self, data: dict[str, Any], *, stream: bool) -> None:
        if not stream:
            self._send_json(200, data)
            return
        self._start_sse()
        try:
            for chunk in sse_chunks_from_completion(data):
                self._write_chunk(chunk)
        finally:
            self._end_chunks()

    def _proxy_openui_chat(
        self,
        body: dict[str, Any],
        alias: str,
        runtime: Runtime,
        *,
        stream: bool,
        upstream_model: str,
    ) -> None:
        if not _is_free_openui_model(upstream_model):
            raise ValueError(
                f"Paid OpenUI model is disabled in Neon Router: {upstream_model!r}. Use a *-free model."
            )
        payload = copy.deepcopy(body)
        payload["model"] = upstream_model
        payload["stream"] = stream
        resp, _key = runtime.openui_router.chat_completions(payload, stream=stream)
        try:
            if not stream:
                raw = resp.read()
                text = raw.decode("utf-8", "replace")
                try:
                    data = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise OpenUIError(f"OpenUI returned invalid JSON: {text[:200]}") from exc
                if isinstance(data, dict):
                    data["model"] = alias
                    self._send_json(200, data)
                else:
                    raise OpenUIError(f"OpenUI returned unexpected payload: {text[:200]}")
                return

            self._start_sse()
            try:
                # Forward complete SSE lines so event framing is never split mid-line.
                for line in resp:
                    if line:
                        self._write_chunk(line if isinstance(line, bytes) else str(line).encode("utf-8"))
            finally:
                self._end_chunks()
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()


def make_server(host: str = "127.0.0.1", port: int = 8787, env_file: str | Path | None = None) -> GatewayHTTPServer:
    state = GatewayState(env_file=env_file)
    state.get()  # validate/load eagerly so startup logs and errors surface immediately
    return GatewayHTTPServer((host, port), state)


def serve(host: str = "127.0.0.1", port: int = 8787, env_file: str | Path | None = None) -> int:
    server = make_server(host, port, env_file)
    logger.info("Neon Router gateway listening on http://%s:%d/v1", host, server.server_address[1])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down gateway.")
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gemini_offload.gateway")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--check", action="store_true", help="Print configuration summary and exit.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        from logging.handlers import RotatingFileHandler
        import os as _os

        cache_dir = Path(_os.environ.get("GEMINI_OFFLOAD_CACHE_DIR") or (Path.home() / ".cache" / "gemini-offload"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(cache_dir / "gateway.log", maxBytes=2 * 1024 * 1024, backupCount=2)
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logging.getLogger("gemini_offload").addHandler(file_handler)
    except OSError:  # pragma: no cover - best effort log file
        pass

    if args.check:
        runtime = GatewayState(env_file=args.env_file).get()
        summary = {
            "ok": True,
            "models": [m["id"] for m in PROVIDER_MODELS],
            "openui": runtime.openui_router.status(),
            "gemini_keys": len(runtime.gemini_settings.keys),
            "gemini_strong_models": list(runtime.gemini_settings.strong_models),
            "gemini_lite_models": list(runtime.gemini_settings.lite_models),
            "env_file": str(runtime.gemini_settings.env_file_path) if runtime.gemini_settings.env_file_path else None,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    return serve(args.host, args.port, args.env_file)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
