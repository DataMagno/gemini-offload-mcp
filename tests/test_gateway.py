"""Gateway/orchestrator unit tests with fake OpenUI and Gemini pools."""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from gemini_offload.gateway import (
    DELEGATE_TOOL_NAME,
    GatewayHTTPServer,
    Runtime,
    build_delegate_tool,
    execute_delegate_tool,
    orchestrate_chat,
    sse_chunks_from_completion,
)
from gemini_offload.openui import OpenUIError, OpenUISettings


def _openui_settings(tmp_path: Path) -> OpenUISettings:
    return OpenUISettings(keys=(), cache_dir=tmp_path / ".cache", neon_model="google/gemini-4-neon-free")


class FakeRouter:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.payloads: list[dict[str, Any]] = []
        self.key = None

    def chat_json(self, payload: dict[str, Any]):
        self.payloads.append(payload)
        if not self.responses:
            raise AssertionError("FakeRouter ran out of scripted responses")
        return self.responses.pop(0), None

    def status(self) -> dict[str, Any]:
        return {"keys_configured": 0, "key_order": "balanced", "keys": []}


class FakePool:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_on = fail_on

    def run_agent(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        prompt = kwargs["prompt"]
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("boom")
        return {
            "ok": True,
            "model": f"gemini-{kwargs.get('tier')}-model",
            "tier": kwargs.get("tier"),
            "role": kwargs.get("role") or "free",
            "key_id": "key1",
            "text": f"worker result for: {prompt}",
            "tokens_in": 10,
            "tokens_out": 5,
        }


def _final_completion(content: str = "final answer") -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "google/gemini-4-neon-free",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


def _delegate_completion(arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "google/gemini-4-neon-free",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {"name": DELEGATE_TOOL_NAME, "arguments": json.dumps(arguments)},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
    }


def test_orchestrator_delegates_tasks_and_returns_final_answer(tmp_path: Path) -> None:
    router = FakeRouter(
        [
            _delegate_completion(
                {
                    "tasks": [
                        {"task": "analyse A", "tier": "strong"},
                        {"task": "list B", "tier": "lite", "role": "coder"},
                    ]
                }
            ),
            _final_completion("done"),
        ]
    )
    pool = FakePool()
    settings = _openui_settings(tmp_path)

    result = orchestrate_chat(
        {"model": "neon-orchestrator", "messages": [{"role": "user", "content": "hi"}]},
        router,  # type: ignore[arg-type]
        settings,
        pool,  # type: ignore[arg-type]
    )

    assert result["choices"][0]["message"]["content"] == "done"
    assert result["model"] == "neon-orchestrator"
    assert result["usage"]["total_tokens"] == 25 + 18

    assert len(pool.calls) == 2
    by_prompt = {c["prompt"]: c for c in pool.calls}
    assert by_prompt["analyse A"]["tier"] == "strong"
    assert by_prompt["analyse A"]["allow_lite_fallback"] is True
    assert by_prompt["list B"]["tier"] == "lite"
    assert by_prompt["list B"]["allow_lite_fallback"] is False
    assert by_prompt["list B"]["role"] == "coder"

    # Second OpenUI request must include the assistant delegation turn + tool result.
    second_messages = router.payloads[1]["messages"]
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in second_messages)
    tool_msgs = [m for m in second_messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_abc"
    payload_result = json.loads(tool_msgs[0]["content"])
    assert payload_result["ok"] is True
    assert "worker result for: analyse A" in payload_result["results"][0]["text"]
    assert "worker result for: list B" in payload_result["results"][1]["text"]

    # Internal delegate tool is offered alongside caller tools, and stream=false upstream.
    first_payload = router.payloads[0]
    tool_names = [t["function"]["name"] for t in first_payload["tools"]]
    assert DELEGATE_TOOL_NAME in tool_names
    assert first_payload["model"] == "google/gemini-4-neon-free"
    assert first_payload["stream"] is False


def test_orchestrator_returns_native_client_tool_calls_without_delegating(tmp_path: Path) -> None:
    native = {
        "id": "chatcmpl-2",
        "object": "chat.completion",
        "created": 2,
        "model": "google/gemini-4-neon-free",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_read", "type": "function", "function": {"name": "read", "arguments": "{}"}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    router = FakeRouter([native])
    pool = FakePool()
    result = orchestrate_chat(
        {
            "model": "neon-orchestrator",
            "messages": [{"role": "user", "content": "read file"}],
            "tools": [{"type": "function", "function": {"name": "read", "description": "read", "parameters": {}}}],
        },
        router,  # type: ignore[arg-type]
        _openui_settings(tmp_path),
        pool,  # type: ignore[arg-type]
    )
    assert result["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read"
    assert pool.calls == []
    assert result["model"] == "neon-orchestrator"


def test_carbon_orchestrator_uses_carbon_model_and_returns_alias(tmp_path: Path) -> None:
    router = FakeRouter([_final_completion("carbon done")])
    pool = FakePool()
    settings = _openui_settings(tmp_path)
    result = orchestrate_chat(
        {"model": "carbon-orchestrator", "messages": [{"role": "user", "content": "hi"}]},
        router,  # type: ignore[arg-type]
        settings,
        pool,  # type: ignore[arg-type]
        base_model=settings.carbon_model,
    )
    assert router.payloads[0]["model"] == "google/gemini-4-carbon-free"
    assert result["choices"][0]["message"]["content"] == "carbon done"
    assert result["model"] == "carbon-orchestrator"


def test_delegate_tool_reports_worker_errors_without_crashing() -> None:
    pool = FakePool(fail_on="explode")
    payload = json.loads(
        execute_delegate_tool(
            pool,
            {"tasks": [{"task": "explode now", "tier": "strong"}, {"task": "fine task", "tier": "lite"}]},
        )
    )
    assert payload["ok"] is True
    assert payload["results"][0]["ok"] is False
    assert "RuntimeError" in payload["results"][0]["error"]
    assert payload["results"][1]["ok"] is True


def test_delegate_tool_handles_invalid_json_and_missing_tasks() -> None:
    pool = FakePool()
    invalid = json.loads(execute_delegate_tool(pool, "{not json"))
    assert invalid["ok"] is False
    empty = json.loads(execute_delegate_tool(pool, {"tasks": []}))
    assert empty["ok"] is False
    assert pool.calls == []


def test_orchestrator_max_rounds_raises(tmp_path: Path) -> None:
    looping = _delegate_completion({"tasks": [{"task": "again"}]})
    router = FakeRouter([looping, looping])
    with pytest.raises(OpenUIError, match="exceeded 2 rounds"):
        orchestrate_chat(
            {"model": "neon-orchestrator", "messages": [{"role": "user", "content": "hi"}]},
            router,  # type: ignore[arg-type]
            _openui_settings(tmp_path),
            FakePool(),  # type: ignore[arg-type]
            max_rounds=2,
        )


def test_sse_chunks_from_completion_streams_content_tool_calls_and_usage() -> None:
    payload = {
        "id": "chatcmpl-9",
        "created": 1,
        "model": "neon-orchestrator",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "hello world",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a"}}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }
    raw = b"".join(sse_chunks_from_completion(payload, chunk_size=5))
    events = [line[6:].decode() for line in raw.split(b"\n\n") if line.startswith(b"data: ")]
    assert events[-1] == "[DONE]"
    parsed = [json.loads(e) for e in events[:-1]]
    deltas = []
    for item in parsed:
        for choice in item.get("choices", []):
            deltas.append(choice.get("delta", {}))
    content = "".join(d.get("content", "") for d in deltas)
    assert content == "hello world"
    tool_deltas = [d for d in deltas if d.get("tool_calls")]
    assert tool_deltas[0]["tool_calls"][0]["function"]["name"] == "read"
    assert tool_deltas[0]["tool_calls"][0].get("id") == "call_1"
    args_joined = "".join(
        d["tool_calls"][0].get("function", {}).get("arguments", "")
        for d in tool_deltas
        if d["tool_calls"][0].get("index") == 0
    )
    assert json.loads(args_joined) == {"path": "a"}
    assert any(c.get("finish_reason") == "tool_calls" for p in parsed for c in p.get("choices", []))
    assert parsed[-1]["usage"]["total_tokens"] == 3


class DummyState:
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime

    def get(self) -> Runtime:
        return self.runtime


class DummyGeminiSettings:
    keys = ("fake-gemini-key",)
    strong_models = ("gemini-4-hydrogen", "gemini-3.6-flash")
    lite_models = ("gemini-3.5-flash-lite",)

    def models_for_tier(self, tier: str):
        return self.strong_models if tier == "strong" else self.lite_models


def _post(url: str, payload: dict[str, Any]):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=10)


def test_http_endpoints_health_models_and_orchestrator(tmp_path: Path) -> None:
    router = FakeRouter([_final_completion("resposta via gateway")])
    pool = FakePool()
    runtime = Runtime(
        gemini_settings=DummyGeminiSettings(),  # type: ignore[arg-type]
        pool=pool,  # type: ignore[arg-type]
        openui_settings=_openui_settings(tmp_path),
        openui_router=router,  # type: ignore[arg-type]
        env_signature=None,
    )
    server = GatewayHTTPServer(("127.0.0.1", 0), DummyState(runtime))  # type: ignore[arg-type]
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/health", timeout=5) as resp:
            health = json.loads(resp.read())
        assert health["ok"] is True
        assert "neon-orchestrator" in health["models"]

        with urllib.request.urlopen(base + "/v1/models", timeout=5) as resp:
            models = json.loads(resp.read())["data"]
        assert [m["id"] for m in models][:3] == ["neon-orchestrator", "carbon-orchestrator", "hydrogen"]

        with _post(
            base + "/v1/chat/completions",
            {"model": "neon-orchestrator", "messages": [{"role": "user", "content": "oi"}]},
        ) as resp:
            completion = json.loads(resp.read())
        assert completion["choices"][0]["message"]["content"] == "resposta via gateway"
        assert completion["model"] == "neon-orchestrator"

        # Streaming request yields SSE chunks ending with [DONE].
        router.responses.append(_final_completion("streamed!"))
        with _post(
            base + "/v1/chat/completions",
            {"model": "neon-orchestrator", "messages": [{"role": "user", "content": "oi"}], "stream": True},
        ) as resp:
            raw_stream = resp.read().decode("utf-8")
        assert "streamed!" in raw_stream
        assert raw_stream.rstrip().endswith("[DONE]")

        # Unknown model -> 400 OpenAI-style error.
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            _post(
                base + "/v1/chat/completions",
                {"model": "no-such-model", "messages": [{"role": "user", "content": "oi"}]},
            )
        assert excinfo.value.code == 400
        err = json.loads(excinfo.value.read())
        assert "Unknown model" in err["error"]["message"]

        # Paid OpenUI models are rejected in Neon Router.
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            _post(
                base + "/v1/chat/completions",
                {"model": "openai/gpt-6.3-astra", "messages": [{"role": "user", "content": "oi"}]},
            )
        assert excinfo.value.code == 400
        err = json.loads(excinfo.value.read())
        assert "Paid OpenUI model is disabled" in err["error"]["message"]
    finally:
        server.shutdown()
        server.server_close()


def test_build_delegate_tool_schema_has_roles() -> None:
    tool = build_delegate_tool()
    assert tool["function"]["name"] == DELEGATE_TOOL_NAME
    roles = tool["function"]["parameters"]["properties"]["tasks"]["items"]["properties"]["role"]["enum"]
    assert "coder" in roles
