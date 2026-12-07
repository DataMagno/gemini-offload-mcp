"""Tests for gemini-offload-mcp multi-agent orchestration, secret blocking, bilingual roles, and CLI."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

from gemini_offload import cli
from gemini_offload.agents import (
    GeminiAgentPool,
    is_blocked_secret_path,
    list_roles,
    resolve_system_instruction,
    validate_attachment_paths,
)


class _FakeFiles:
    def __init__(self, key_tag: str) -> None:
        self.key_tag = key_tag
        self.uploads: list[str] = []

    def upload(self, file: str, config: dict | None = None):
        self.uploads.append(file)
        return SimpleNamespace(
            name=f"files/{self.key_tag}-{len(self.uploads)}",
            uri=f"https://generativelanguage.googleapis.com/v1beta/files/{self.key_tag}-{len(self.uploads)}",
            mime_type=(config or {}).get("mime_type", "text/plain"),
            state=SimpleNamespace(name="ACTIVE"),
        )

    def get(self, name: str):
        return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))


class _FakeClient:
    def __init__(self, key_tag: str, handler) -> None:
        self.files = _FakeFiles(key_tag)
        self.models = SimpleNamespace(
            generate_content=lambda model, contents, config=None: handler(key_tag, model, contents, config)
        )


def test_secret_path_guard_blocks_credentials_and_symlinks(tmp_path: Path) -> None:
    blocked = [
        tmp_path / ".env",
        tmp_path / ".env.prod",
        tmp_path / "id_rsa",
        tmp_path / "id_ed25519",
        tmp_path / "tls.key",
        tmp_path / "cert.pem",
        tmp_path / "bundle.p12",
        tmp_path / ".npmrc",
        tmp_path / ".git-credentials",
        tmp_path / "credentials.json",
        tmp_path / "secrets.yaml",
        tmp_path / "service-account-prod.json",
        tmp_path / "home" / ".aws" / "credentials",
        tmp_path / "home" / ".kube" / "config",
        Path(".aws/credentials"),
        Path(".kube/config"),
    ]
    allowed = [
        tmp_path / ".env.example",
        tmp_path / ".env.sample",
        tmp_path / "README.md",
        tmp_path / "data.json",
    ]
    for p in blocked:
        assert is_blocked_secret_path(p) is True, f"Expected blocked: {p}"
    for p in allowed:
        assert is_blocked_secret_path(p) is False, f"Expected allowed: {p}"

    # Symlink trick: innocent name -> .env target
    real_env = tmp_path / ".env"
    real_env.write_text("SECRET=1\n", encoding="utf-8")
    symlink_alias = tmp_path / "innocent.txt"
    symlink_alias.symlink_to(real_env)
    with pytest.raises(ValueError, match="Sensitive file blocked"):
        validate_attachment_paths([symlink_alias])


def test_bilingual_roles_and_system_instruction() -> None:
    catalog = list_roles()
    names = {r["role"] for r in catalog["roles"]}
    assert names == {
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

    sys_en, temp_en = resolve_system_instruction("researcher", "Focus on Active Recall.")
    sys_pt, temp_pt = resolve_system_instruction("pesquisador", "Focus on Active Recall.")
    assert sys_en == sys_pt
    assert temp_en == temp_pt == 0.25
    assert "Researcher" in (sys_en or "")
    assert "Focus on Active Recall." in (sys_en or "")

    free_sys, free_temp = resolve_system_instruction("livre", "Reply OK.")
    assert free_sys == "Reply OK."
    assert free_temp == 0.3

    with pytest.raises(ValueError, match="Unknown role"):
        resolve_system_instruction("unknown_role", None)


def test_run_agent_attachments_sanitized_schema_and_file_handoff(test_settings, tmp_path: Path) -> None:
    note = tmp_path / "note.md"
    note.write_text("# Title\nReference content.\n", encoding="utf-8")
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    secret = tmp_path / ".env"
    secret.write_text("SECRET=123\n", encoding="utf-8")

    captured: list[dict] = []

    def handler(key_tag: str, model: str, contents, config):
        captured.append({"contents": contents, "config": config, "model": model, "key_tag": key_tag})
        payload = {"title": "Plan", "items": ["Step 1"]}
        return SimpleNamespace(
            text=json.dumps(payload),
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10),
        )

    pool = GeminiAgentPool(
        settings=test_settings,
        client_factory=lambda k: _FakeClient("k1" if k.endswith("0001") else "k2", handler),
        sleep_fn=lambda _: None,
    )

    with pytest.raises(ValueError, match="Sensitive file blocked"):
        pool.run_agent(prompt="Read", files=[secret])

    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 5},
            "items": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"}},
        },
        "required": ["title", "items"],
    }
    out_file = tmp_path / "out" / "result.json"

    res = pool.run_agent(
        prompt="Generate short plan.",
        role="arquiteto",
        system_instruction="Use at most 3 steps.",
        files=[note, img],
        out_path=str(out_file),
        json_schema=schema,
        tier="lite",
    )

    assert res["ok"] is True
    assert res["role"] == "architect"
    assert res["out_path"] == str(out_file.resolve())
    assert "text" not in res
    assert "preview" in res
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"title": "Plan", "items": ["Step 1"]}

    call = captured[0]
    assert len(call["contents"]) == 2
    assert "Reference content." in call["contents"][1]
    sent_schema = call["config"].response_json_schema
    assert "minLength" not in sent_schema["properties"]["title"]
    assert "minItems" not in sent_schema["properties"]["items"]

    res_full = pool.run_agent(
        prompt="Again.",
        role="writer",
        out_path=str(tmp_path / "out" / "full.json"),
        json_schema=schema,
        tier="lite",
        return_content=True,
    )
    assert res_full["parsed"] == {"title": "Plan", "items": ["Step 1"]}
    assert "text" in res_full


def test_parallel_batch_uses_both_keys_resumes_and_isolates_failures(test_settings, tmp_path: Path) -> None:
    lock = threading.Lock()
    seen_keys: set[str] = set()

    def handler(key_tag: str, model: str, contents, config):
        del model, config
        time.sleep(0.02)
        with lock:
            seen_keys.add(key_tag)
        if "INTENTIONAL_FAIL" in str(contents):
            raise errors.APIError(
                400, {"error": {"code": 400, "message": "Intentional failure", "status": "INVALID_ARGUMENT"}}
            )
        return SimpleNamespace(
            text=json.dumps({"ok": True, "key": key_tag}),
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=6),
        )

    pool = GeminiAgentPool(
        settings=test_settings,
        client_factory=lambda k: _FakeClient("k1" if k.endswith("0001") else "k2", handler),
        sleep_fn=lambda _: None,
    )

    existing_ok = tmp_path / "u0.json"
    existing_ok.write_text('{"ready": true}\n', encoding="utf-8")

    corrupted = tmp_path / "u2.json"
    corrupted.write_text("{broken json", encoding="utf-8")

    tasks = [
        {"id": "t0", "prompt": "Skip existing", "out_path": str(existing_ok)},
        {"id": "t1", "prompt": "Task 1", "out_path": str(tmp_path / "u1.json")},
        {"id": "t2", "prompt": "Task 2 recreate", "out_path": str(corrupted)},
        {"id": "t3", "prompt": "INTENTIONAL_FAIL", "out_path": str(tmp_path / "u3.json")},
    ]

    summary = pool.run_parallel_batch(tasks=tasks, tier="lite", json_mode=True, resume=True)
    assert summary["total"] == 4
    assert summary["skipped"] == 1
    assert summary["completed"] == 2
    assert summary["failed"] == 1
    assert summary["ok"] is False
    assert set(summary["keys_used"]) == {"key1", "key2"}
    assert [r["id"] for r in summary["results"]] == ["t0", "t1", "t2", "t3"]
    assert summary["results"][0]["status"] == "skipped_existing"
    assert summary["results"][3]["status"] == "failed"
    assert json.loads(corrupted.read_text(encoding="utf-8"))["ok"] is True


def test_parallel_batch_fallbacks_when_one_key_exhausted(test_settings, tmp_path: Path) -> None:
    def handler(key_tag: str, model: str, contents, config):
        del model, contents, config
        if key_tag == "k1":
            raise errors.APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded PerDay limit: 20",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )
        return SimpleNamespace(
            text=f"OK via {key_tag}",
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=8, candidates_token_count=4),
        )

    pool = GeminiAgentPool(
        settings=test_settings,
        client_factory=lambda k: _FakeClient("k1" if k.endswith("0001") else "k2", handler),
        sleep_fn=lambda _: None,
    )

    summary = pool.run_parallel_batch(
        tasks=[
            {"id": "a", "prompt": "One", "out_path": str(tmp_path / "a.txt")},
            {"id": "b", "prompt": "Two", "out_path": str(tmp_path / "b.txt")},
        ],
        tier="lite",
        allow_lite_fallback=False,
    )
    assert summary["ok"] is True
    assert summary["completed"] == 2
    assert summary["keys_used"] == ["key2"]


def test_review_artifact_and_cli_subcommands(test_settings, tmp_path: Path, capsys) -> None:
    art = tmp_path / "artifact.md"
    art.write_text("# Plan\nDraft body.\n", encoding="utf-8")

    def handler(key_tag: str, model: str, contents, config):
        del key_tag, contents
        if config and getattr(config, "response_schema", None) is not None:
            payload = {
                "veredito": "APROVADO_COM_RESSALVAS",
                "resumo": "One critical item.",
                "achados": [
                    {
                        "id": "A1",
                        "severidade": "critico",
                        "categoria": "logic",
                        "localizacao": "line 2",
                        "problema": "Missing guard",
                        "evidencia": "null check absent",
                        "sugestao": "Add check",
                    },
                    {
                        "id": "A2",
                        "severidade": "medio",
                        "categoria": "style",
                        "localizacao": "line 1",
                        "problema": "Generic heading",
                        "evidencia": "Plan",
                        "sugestao": "Expand title",
                    },
                ],
                "pontos_fortes": ["Concise"],
            }
            return SimpleNamespace(
                text=json.dumps(payload),
                parsed=None,
                usage_metadata=SimpleNamespace(prompt_token_count=15, candidates_token_count=15),
            )
        return SimpleNamespace(
            text='{"status": "done"}',
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
        )

    pool = GeminiAgentPool(
        settings=test_settings,
        client_factory=lambda k: _FakeClient("k1" if k.endswith("0001") else "k2", handler),
        sleep_fn=lambda _: None,
    )

    rev_out = tmp_path / "rev.json"
    rev = pool.review_artifact(
        artifact_path=str(art),
        mode="adversarial",
        exclude_model="gemini-4-hydrogen",
        out_json=str(rev_out),
        tier="strong",
    )
    assert rev["model"] != "gemini-4-hydrogen"
    assert rev["contagem_severidade"] == {"critico": 1, "alto": 0, "medio": 1, "baixo": 0}
    assert len(rev["achados_criticos_altos"]) == 1

    assert cli.main(["roles"], pool=pool) == 0
    assert len(json.loads(capsys.readouterr().out)["roles"]) == 9

    assert cli.main(["quota"], pool=pool) == 0
    q_compact = json.loads(capsys.readouterr().out)
    assert "slots" not in q_compact
    assert q_compact["slots_count"] == 10

    assert cli.main(["quota", "--slots"], pool=pool) == 0
    q_full = json.loads(capsys.readouterr().out)
    assert len(q_full["slots"]) == 10

    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type": "object", "properties": {"status": {"type": "string", "minLength": 2}}}', encoding="utf-8")
    run_out = tmp_path / "run.json"
    assert cli.main(["run", "--prompt", "Gen JSON", "--role", "writer", "--json-schema", str(schema_file), "--out", str(run_out), "--tier", "lite"], pool=pool) == 0
    assert json.loads(run_out.read_text(encoding="utf-8")) == {"status": "done"}
    capsys.readouterr()

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "role": "writer",
                "tier": "lite",
                "tasks": [
                    {"id": "b1", "prompt": "One", "out_path": str(tmp_path / "b1.json")},
                    {"id": "b2", "prompt": "Two", "out_path": str(tmp_path / "b2.json")},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["batch", "--manifest", str(manifest)], pool=pool) == 0
    batch_out = json.loads(capsys.readouterr().out)
    assert batch_out["completed"] == 2
    assert set(batch_out["keys_used"]) == {"key1", "key2"}

    assert cli.main(["review", "--artifact", str(run_out), "--mode", "blind", "--tier", "lite"], pool=pool) == 0
    cli_rev = json.loads(capsys.readouterr().out)
    assert cli_rev["veredito"] == "APROVADO_COM_RESSALVAS"
    assert len(cli_rev["achados_criticos_altos"]) == 1
