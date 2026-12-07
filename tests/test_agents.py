"""Tests for gemini-offload-mcp multi-agent orchestration, secret blocking, bilingual roles, and CLI."""
from __future__ import annotations

import json
import os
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
from gemini_offload.config import ApiKeyConfig, Settings
from gemini_offload.quota import QuotaManager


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


def test_n_key_env_discovery_hot_reload_removal_and_batch_newest_first(tmp_path: Path, monkeypatch) -> None:
    import gemini_offload.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "_DOTENV_MANAGED", {})
    for k in list(os.environ):
        if k.startswith("GEMINI_API_KEY") or k.startswith("GEMINI_OFFLOAD_"):
            monkeypatch.delenv(k, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY_1=TEST_KEY_ALPHA_1111\n"
        "GEMINI_API_KEY_2=TEST_KEY_BETA_2222\n"
        "GEMINI_API_KEY_WORK=TEST_KEY_WORK_3333\n"
        "GEMINI_API_KEYS=TEST_KEY_DELTA_4444,TEST_KEY_EPSILON_5555,TEST_KEY_ALPHA_1111,YOUR_KEY_PLACEHOLDER\n",
        encoding="utf-8",
    )

    s1 = Settings.from_env(env_file=env_file, cache_dir=tmp_path / ".cache_env", override_env=True)
    assert [k.key_id for k in s1.keys] == ["key1", "key2", "key_work", "key3", "key4"]
    assert s1.max_retries == 10
    assert s1.key_order == "newest_first"

    # Remove GEMINI_API_KEY_1 and add GEMINI_API_KEY_6: reconciliation removes key1 from os.environ
    env_file.write_text(
        "GEMINI_API_KEY_2=TEST_KEY_BETA_2222\n"
        "GEMINI_API_KEY_WORK=TEST_KEY_WORK_3333\n"
        "GEMINI_API_KEYS=TEST_KEY_DELTA_4444,TEST_KEY_EPSILON_5555\n"
        "GEMINI_API_KEY_6=TEST_KEY_ZETA_6666\n",
        encoding="utf-8",
    )
    s2 = Settings.from_env(env_file=env_file, cache_dir=tmp_path / ".cache_env", override_env=True)
    assert "GEMINI_API_KEY_1" not in os.environ
    assert [k.key_id for k in s2.keys] == ["key2", "key_work", "key1", "key3", "key6"]

    # Cleanup dotenv state back onto empty env before batch check
    env_file.write_text("", encoding="utf-8")
    Settings.from_env(env_file=env_file, cache_dir=tmp_path / ".cache_env", override_env=True)

    # Batch newest-first across 4 keys where key1 & key2 already have prior usage in lite
    cache_batch = tmp_path / ".cache_batch"
    s_old = Settings(
        cache_dir=cache_batch,
        keys=(
            ApiKeyConfig("key1", "TEST_BATCH_KEY_0001", "...0001"),
            ApiKeyConfig("key2", "TEST_BATCH_KEY_0002", "...0002"),
        ),
        min_interval_sec=0.0,
    )
    qm_old = QuotaManager(s_old, sleep_fn=lambda _: None)
    for _ in range(4):
        sl = qm_old.select_slot("lite")
        assert sl is not None
        qm_old.record_success(sl.key_id, sl.model)

    s_four = Settings(
        cache_dir=cache_batch,
        keys=(
            ApiKeyConfig("key1", "TEST_BATCH_KEY_0001", "...0001"),
            ApiKeyConfig("key2", "TEST_BATCH_KEY_0002", "...0002"),
            ApiKeyConfig("key3", "TEST_BATCH_KEY_0003", "...0003"),
            ApiKeyConfig("key4", "TEST_BATCH_KEY_0004", "...0004"),
        ),
        min_interval_sec=0.0,
    )

    def batch_handler(key_tag: str, model: str, contents, config):
        del model, contents, config
        time.sleep(0.01)
        return SimpleNamespace(
            text=json.dumps({"key": key_tag}),
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=3),
        )

    pool = GeminiAgentPool(
        settings=s_four,
        client_factory=lambda raw: _FakeClient(raw[-4:], batch_handler),
        sleep_fn=lambda _: None,
    )
    summary = pool.run_parallel_batch(
        tasks=[
            {"id": "n1", "prompt": "One", "out_path": str(tmp_path / "n1.json")},
            {"id": "n2", "prompt": "Two", "out_path": str(tmp_path / "n2.json")},
        ],
        tier="lite",
        json_mode=True,
        resume=False,
    )
    assert summary["ok"] is True
    assert set(summary["keys_used"]) == {"key3", "key4"}
