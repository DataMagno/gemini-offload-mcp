"""Router tests: retries, schema sanitization, google_search 429 guard, and FilesCache isolation."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

from gemini_offload.client import (
    GeminiRouter,
    QuotaExhaustedError,
    SearchGroundingUnavailableError,
    _is_file_error,
    sanitize_json_schema,
)
from gemini_offload.config import is_vertex_key
from gemini_offload.files_cache import FilesCache
from gemini_offload.quota import QuotaManager


def _api_error(code: int, message: str, status: str = "ERROR") -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": status}})


class FakeFilesAPI:
    def __init__(self, key_tag: str) -> None:
        self.key_tag = key_tag
        self.upload_calls: list[str] = []

    def upload(self, file: str, config: dict | None = None):
        self.upload_calls.append(file)
        idx = len(self.upload_calls)
        return SimpleNamespace(
            name=f"files/{self.key_tag}-{idx}",
            uri=f"https://generativelanguage.googleapis.com/v1beta/files/{self.key_tag}-{idx}",
            mime_type=(config or {}).get("mime_type", "application/pdf"),
            state=SimpleNamespace(name="ACTIVE"),
        )

    def get(self, name: str):
        return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))


class FakeClient:
    def __init__(self, key_tag: str, handler) -> None:
        self.files = FakeFilesAPI(key_tag)
        self.models = SimpleNamespace(
            generate_content=lambda model, contents, config=None: handler(key_tag, model, contents, config)
        )


def test_sanitize_json_schema_preserves_user_properties_and_strips_constraints() -> None:
    original = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "minProperties": 1,
        "maxProperties": 10,
        "properties": {
            "default": {"type": ["string", "null"], "minLength": 2, "maxLength": 80, "pattern": "^[a-z]+$"},
            "pattern": {"type": "string", "const": "abc"},
            "minimum": {"type": "integer", "minimum": 1, "maximum": 10},
            "tags": {
                "type": "array",
                "minItems": 1,
                "maxItems": 5,
                "uniqueItems": True,
                "items": {"type": "string", "minLength": 1},
            },
        },
        "$defs": {
            "default": {"type": "string", "minLength": 3, "default": "x"},
        },
        "required": ["default", "pattern", "minimum"],
    }

    cleaned = sanitize_json_schema(original)

    assert "$schema" in original
    assert original["properties"]["tags"]["minItems"] == 1
    assert "$schema" not in cleaned
    assert "additionalProperties" not in cleaned
    assert "minProperties" not in cleaned
    assert "maxProperties" not in cleaned
    assert "default" in cleaned["properties"]
    assert "pattern" in cleaned["properties"]
    assert "minimum" in cleaned["properties"]
    assert cleaned["properties"]["default"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert "minLength" not in cleaned["properties"]["default"]
    assert cleaned["properties"]["pattern"]["enum"] == ["abc"]
    assert "minimum" not in cleaned["properties"]["minimum"]
    assert "minItems" not in cleaned["properties"]["tags"]
    assert "default" in cleaned["$defs"]
    assert "default" not in cleaned["$defs"]["default"]


def test_retry_429_transient_and_503_502_504_network(test_settings) -> None:
    calls: list[tuple[str, str]] = []

    def handler(key_tag: str, model: str, contents, config):
        del contents, config
        calls.append((key_tag, model))
        n = len(calls)
        if n == 1:
            raise _api_error(429, "Rate limit exceeded, retry in 12s", "RESOURCE_EXHAUSTED")
        if n == 2:
            raise _api_error(503, "Service unavailable", "UNAVAILABLE")
        if n == 3:
            raise _api_error(502, "Bad gateway", "BAD_GATEWAY")
        if n == 4:
            raise _api_error(504, "Gateway timeout", "DEADLINE_EXCEEDED")
        if n == 5:
            raise TimeoutError("socket timed out")
        return SimpleNamespace(
            text="RESPONSE_OK",
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
        )

    qm = QuotaManager(test_settings, sleep_fn=lambda _: None)
    router = GeminiRouter(
        settings=test_settings,
        quota=qm,
        files_cache=FilesCache(test_settings.files_cache_path, sleep_fn=lambda _: None),
        client_factory=lambda k: FakeClient("k1" if k.endswith("0001") else "k2", handler),
        sleep_fn=lambda _: None,
    )

    resp = router.generate(tier="strong", contents_builder=lambda _c, _k: "ping")
    assert resp.text == "RESPONSE_OK"
    assert resp.attempts == 6
    assert qm.get_status()["strong"]["used"] == 1


def test_daily_429_fallback_to_lite_and_google_search_guard(test_settings) -> None:
    def handler(key_tag: str, model: str, contents, config):
        del key_tag, contents, config
        if "flash-lite" not in model:
            raise _api_error(429, "Quota exceeded PerDay limit: 20", "RESOURCE_EXHAUSTED")
        return SimpleNamespace(
            text="LITE_OK",
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=2),
        )

    object.__setattr__(test_settings, "max_retries", 10)
    qm = QuotaManager(test_settings, sleep_fn=lambda _: None)
    router = GeminiRouter(
        settings=test_settings,
        quota=qm,
        files_cache=FilesCache(test_settings.files_cache_path, sleep_fn=lambda _: None),
        client_factory=lambda k: FakeClient(k[-4:], handler),
        sleep_fn=lambda _: None,
    )

    with pytest.raises(QuotaExhaustedError):
        router.generate(tier="strong", contents_builder=lambda _c, _k: "ping", allow_lite_fallback=False)

    assert qm.get_status()["strong"]["remaining"] == 0

    resp = router.generate(tier="strong", contents_builder=lambda _c, _k: "ping", allow_lite_fallback=True)
    assert resp.text == "LITE_OK"
    assert resp.tier == "lite"

    # Test google_search 429 guard does not pollute lite quota
    def search_429_handler(key_tag: str, model: str, contents, config):
        del key_tag, model, contents, config
        raise _api_error(429, "Quota exceeded for search grounding PerDay", "RESOURCE_EXHAUSTED")

    lite_before = qm.get_status()["lite"]["remaining"]
    search_router = GeminiRouter(
        settings=test_settings,
        quota=qm,
        files_cache=FilesCache(test_settings.files_cache_path, sleep_fn=lambda _: None),
        client_factory=lambda k: FakeClient(k[-4:], search_429_handler),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(SearchGroundingUnavailableError):
        search_router.generate(tier="lite", contents_builder=lambda _c, _k: "search", enable_google_search=True)
    assert qm.get_status()["lite"]["remaining"] == lite_before


def test_files_cache_isolated_per_key_and_recovers_from_403(test_settings, tmp_path: Path) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%fake\n")

    fc = FilesCache(test_settings.files_cache_path, sleep_fn=lambda _: None)
    client_k1 = FakeClient("k1", lambda *_a: None)
    client_k2 = FakeClient("k2", lambda *_a: None)

    p1 = fc.get_or_upload(client_k1, "key1", pdf)
    p1_again = fc.get_or_upload(client_k1, "key1", pdf)
    p2 = fc.get_or_upload(client_k2, "key2", pdf)

    assert p1.file_data.file_uri == p1_again.file_data.file_uri
    assert p1.file_data.file_uri != p2.file_data.file_uri

    seen_uris: list[str] = []

    def handler(key_tag: str, model: str, contents, config):
        del key_tag, model, config
        uri = contents[0].file_data.file_uri
        seen_uris.append(uri)
        if len(seen_uris) == 1:
            raise _api_error(403, "Permission denied for File files/k1-1", "PERMISSION_DENIED")
        return SimpleNamespace(
            text="RECOVERED",
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=4),
        )

    qm = QuotaManager(test_settings, sleep_fn=lambda _: None)
    router = GeminiRouter(
        settings=test_settings,
        quota=qm,
        files_cache=fc,
        client_factory=lambda k: FakeClient("key1" if k.endswith("0001") else "key2", handler),
        sleep_fn=lambda _: None,
    )

    resp = router.generate(
        tier="lite",
        contents_builder=lambda c, kid: [fc.get_or_upload(c, kid, pdf), "Inspect"],
    )
    assert resp.text == "RECOVERED"
    assert len(seen_uris) == 2
    assert seen_uris[0] != seen_uris[1]


def test_vertex_flag_file_error_guard_and_list_models(test_settings) -> None:
    assert is_vertex_key("TEST_KEY_123") is False
    assert is_vertex_key("TEST_KEY_123", override=True) is True
    assert _is_file_error(403, "SERVICE_DISABLED PERMISSION_DENIED") is False
    assert _is_file_error(403, "Cannot access File files/abc-1") is True

    class ListClient:
        def __init__(self) -> None:
            self.models = SimpleNamespace(
                list=lambda: [
                    SimpleNamespace(name="models/gemini-4-hydrogen"),
                    SimpleNamespace(name="publishers/google/models/gemini-3.8-flash"),
                    SimpleNamespace(name="models/gemini-3.5-flash-lite"),
                ]
            )

    router = GeminiRouter(
        settings=test_settings,
        quota=QuotaManager(test_settings, sleep_fn=lambda _: None),
        files_cache=FilesCache(test_settings.files_cache_path, sleep_fn=lambda _: None),
        client_factory=lambda _k: ListClient(),
        sleep_fn=lambda _: None,
    )
    res = router.list_models()
    assert res["ok"] is True
    strong_avail = {m["model"]: m["available"] for m in res["strong_configured"]}
    assert strong_avail["gemini-4-hydrogen"] is True
    assert strong_avail["gemini-3.6-flash"] is False


def test_400_api_key_invalid_invalidates_bad_key_and_rotates(test_settings) -> None:
    seen: list[str] = []

    def handler(key_tag: str, model: str, contents, config):
        del model, contents, config
        seen.append(key_tag)
        if key_tag == "key2":
            raise _api_error(400, "API key not valid. Please pass a valid API key. API_KEY_INVALID", "INVALID_ARGUMENT")
        return SimpleNamespace(
            text="GOOD_KEY_OK",
            parsed=None,
            usage_metadata=SimpleNamespace(prompt_token_count=8, candidates_token_count=4),
        )

    qm = QuotaManager(test_settings, sleep_fn=lambda _: None)
    router = GeminiRouter(
        settings=test_settings,
        quota=qm,
        files_cache=FilesCache(test_settings.files_cache_path, sleep_fn=lambda _: None),
        client_factory=lambda k: FakeClient("key1" if k.endswith("0001") else "key2", handler),
        sleep_fn=lambda _: None,
    )
    resp = router.generate(tier="lite", contents_builder=lambda _c, _k: "ping")
    assert resp.text == "GOOD_KEY_OK"
    assert resp.key_id == "key1"
    assert seen == ["key2", "key1"]
    status = qm.get_status()
    k2_row = next(k for k in status["keys_configured"] if k["key_id"] == "key2")
    assert k2_row["invalid_today"] is True
