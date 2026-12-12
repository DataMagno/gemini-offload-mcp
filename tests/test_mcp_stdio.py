"""End-to-end stdio MCP handshake, compact quota status, roles, and .env hot-reload test."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_mcp_stdio_tools_roles_and_hot_reload(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".cache"
    env_file = tmp_path / ".env"
    env_file.write_text("# empty keys initially\n", encoding="utf-8")

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "gemini_offload.mcp_server"],
            env={
                "PATH": "",
                "HOME": str(tmp_path / "home"),
                "GEMINI_OFFLOAD_CACHE_DIR": str(cache_dir),
                "GEMINI_OFFLOAD_ENV_FILE": str(env_file),
            },
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools_resp = await session.list_tools()
                names = sorted(t.name for t in tools_resp.tools)
                expected = sorted(
                    [
                        "gemini_offload_quota_status",
                        "gemini_offload_list_models",
                        "gemini_offload_list_roles",
                        "gemini_offload_run",
                        "gemini_offload_batch",
                        "gemini_offload_review",
                        "gemini_offload_web_search",
                        "gemini_offload_inspect_web",
                        "gemini_offload_image_draft",
                        "gemini_offload_image_render",
                        "gemini_offload_image_quota",
                        "gemini_offload_image_resume",
                    ]
                )
                assert names == expected

                roles_res = await session.call_tool("gemini_offload_list_roles", {})
                roles_json = json.loads(roles_res.content[0].text)
                assert {r["role"] for r in roles_json["roles"]} == {
                    "architect",
                    "coder",
                    "extractor",
                    "free",
                    "refiner",
                    "researcher",
                    "reviewer",
                    "validator",
                    "writer",
                }

                q1 = json.loads((await session.call_tool("gemini_offload_quota_status", {})).content[0].text)
                assert q1["keys_configured"] == []
                assert "slots" not in q1
                assert q1["slots_count"] == 0
                assert "free_tier_guidance" in q1

                img_q = json.loads((await session.call_tool("gemini_offload_image_quota", {})).content[0].text)
                assert img_q["ok"] is True
                assert img_q["paused"] is False
                assert "block_used" in img_q and "bucket" in img_q
                # No agy on PATH nor under HOME, so the probe must fail closed instead of crashing.
                assert img_q["bucket"]["ok"] is False

                env_file.write_text(
                    "GEMINI_API_KEY_1=TEST_MCP_HOTRELOAD_KEY_001\n"
                    "GEMINI_API_KEY_2=TEST_MCP_HOTRELOAD_KEY_002\n"
                    "GEMINI_OFFLOAD_STRONG_MODELS=gemini-4-hydrogen,gemini-3.8-flash,gemini-3.6-flash\n",
                    encoding="utf-8",
                )
                q2 = json.loads((await session.call_tool("gemini_offload_quota_status", {})).content[0].text)
                assert len(q2["keys_configured"]) == 2
                assert q2["strong"]["limit"] == 120
                assert "slots" not in q2
                assert q2["slots_count"] == 10

                q2_full = json.loads(
                    (await session.call_tool("gemini_offload_quota_status", {"include_slots": True})).content[0].text
                )
                assert len(q2_full["slots"]) == 10
                assert "slots_count" not in q2_full

                # Hot-add keys 3 and EXTRA live without restarting MCP
                env_file.write_text(
                    "GEMINI_API_KEY_1=TEST_MCP_HOTRELOAD_KEY_001\n"
                    "GEMINI_API_KEY_2=TEST_MCP_HOTRELOAD_KEY_002\n"
                    "GEMINI_API_KEY_3=TEST_MCP_HOTRELOAD_KEY_003\n"
                    "GEMINI_API_KEY_EXTRA=TEST_MCP_HOTRELOAD_KEY_004\n"
                    "GEMINI_OFFLOAD_STRONG_MODELS=gemini-4-hydrogen,gemini-3.8-flash,gemini-3.6-flash\n",
                    encoding="utf-8",
                )
                q3 = json.loads((await session.call_tool("gemini_offload_quota_status", {})).content[0].text)
                assert len(q3["keys_configured"]) == 4
                assert q3["strong"]["limit"] == 240
                assert q3["slots_count"] == 20
                assert q3["free_tier_guidance"]["strong_real_rpd_approx"] == 180

                # Hot-remove key 1 live without restarting MCP
                env_file.write_text(
                    "GEMINI_API_KEY_2=TEST_MCP_HOTRELOAD_KEY_002\n"
                    "GEMINI_API_KEY_3=TEST_MCP_HOTRELOAD_KEY_003\n"
                    "GEMINI_API_KEY_EXTRA=TEST_MCP_HOTRELOAD_KEY_004\n"
                    "GEMINI_OFFLOAD_STRONG_MODELS=gemini-4-hydrogen,gemini-3.8-flash,gemini-3.6-flash\n",
                    encoding="utf-8",
                )
                q4 = json.loads((await session.call_tool("gemini_offload_quota_status", {})).content[0].text)
                assert len(q4["keys_configured"]) == 3
                assert q4["strong"]["limit"] == 180
                assert q4["slots_count"] == 15

    asyncio.run(_run())
