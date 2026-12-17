"""OpenUI multi-key parsing, rotation and cooldown state tests."""
from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone
from email.message import Message
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from gemini_offload.openui import (
    OpenUIError,
    OpenUIQuotaError,
    OpenUIRouter,
    _is_quota_exhausted,
    _quota_reset_at,
    load_openui_settings,
)

PT = ZoneInfo("America/Los_Angeles")


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def ts(self) -> float:
        return self.current.timestamp()

    def advance(self, seconds: float) -> None:
        self.current = self.current + timedelta(seconds=seconds)


class FakeResponse:
    def __init__(self, body: bytes = b'{"choices":[]}', status: int = 200) -> None:
        self._body = body
        self.status = status
        self.closed = False

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            data, self._body = self._body, b""
            return data
        data, self._body = self._body[:n], self._body[n:]
        return data

    def close(self) -> None:
        self.closed = True


def _http_error(code: int, body: str, headers: dict[str, str] | None = None) -> urllib.error.HTTPError:
    msg = Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError("https://api.thesys.dev/v1/chat/completions", code, "err", msg, io.BytesIO(body.encode()))


def _clean_openui_env(monkeypatch, tmp_path: Path) -> None:
    for key in list(__import__("os").environ):
        if key.startswith("OPENUI_") or key == "GEMINI_OFFLOAD_ENV_FILE":
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)


def _write_env(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "offload.env"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_openui_settings_parses_numbered_named_and_list_keys(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(
        tmp_path,
        [
            "OPENUI_API_KEY_1=sk-th-first-key-0001",
            "OPENUI_API_KEY_2=sk-th-second-key-0002",
            "OPENUI_API_KEY_WORK=sk-th-named-key-0003",
            "OPENUI_API_KEY_FILE=should-not-be-a-key",
            "OPENUI_API_KEY_3=your_placeholder_key",
            "OPENUI_API_KEYS=sk-th-first-key-0001,sk-th-list-key-0004",
            "OPENUI_ROUTER_ORDER=balanced",
            "OPENUI_ROUTER_COOLDOWN_SEC=45",
        ],
    )

    settings = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")

    assert [k.key_id for k in settings.keys] == ["key1", "key2", "key_work", "list2"]
    assert [k.value for k in settings.keys] == [
        "sk-th-first-key-0001",
        "sk-th-second-key-0002",
        "sk-th-named-key-0003",
        "sk-th-list-key-0004",
    ]
    assert settings.env_file_path == env.resolve()
    assert settings.key_order == "balanced"
    assert settings.cooldown_sec == 45.0
    assert "sk-th" not in repr(settings.keys[0])


def test_router_balances_keys_across_requests(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(
        tmp_path,
        [
            "OPENUI_API_KEY_1=sk-th-key-1-aaaa",
            "OPENUI_API_KEY_2=sk-th-key-2-bbbb",
            "OPENUI_API_KEY_3=sk-th-key-3-cccc",
        ],
    )
    settings = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    clock = FakeClock(datetime(2026, 12, 17, 10, 0, tzinfo=PT))
    router = OpenUIRouter(settings, now_fn=clock.ts)
    monkeypatch.setattr(router, "_open_request", lambda key, payload, stream: FakeResponse())

    used = []
    for _ in range(6):
        resp, key = router.chat_completions({"model": "m", "messages": []})
        assert isinstance(resp, FakeResponse)
        used.append(key.key_id)
        router.record_success(key)
        clock.advance(1)

    # balanced: least used first, newer key wins ties.
    assert used == ["key3", "key2", "key1", "key3", "key2", "key1"]
    status = router.status()
    assert all(item["used_today"] == 2 for item in status["keys"])


def test_router_rotates_on_429_and_respects_cooldown(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(
        tmp_path,
        [
            "OPENUI_API_KEY_1=sk-th-key-1-aaaa",
            "OPENUI_API_KEY_2=sk-th-key-2-bbbb",
        ],
    )
    settings = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    clock = FakeClock(datetime(2026, 12, 17, 10, 0, tzinfo=PT))
    router = OpenUIRouter(settings, now_fn=clock.ts)

    attempted: list[str] = []

    def fake_open_request(key, payload, stream):
        attempted.append(key.key_id)
        if key.key_id == "key2":
            raise _http_error(429, '{"error":{"message":"rate limited"}}', {"Retry-After": "30"})
        return FakeResponse()

    monkeypatch.setattr(router, "_open_request", fake_open_request)

    resp, key = router.chat_completions({"model": "m", "messages": []})
    assert key.key_id == "key1"
    assert attempted == ["key2", "key1"]

    # key2 stays in cooldown and is skipped until the 30s expire.
    attempted.clear()
    _, key = router.chat_completions({"model": "m", "messages": []})
    assert key.key_id == "key1"
    assert attempted == ["key1"]

    clock.advance(31)
    attempted.clear()
    _, key = router.chat_completions({"model": "m", "messages": []})
    # After cooldown expires key2 is tried again first, hits 429 again, then rotates to key1.
    assert attempted == ["key2", "key1"]
    assert key.key_id == "key1"


def test_router_disables_invalid_key_for_the_day_and_recovers_next_day(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(tmp_path, ["OPENUI_API_KEY_1=sk-th-key-1-aaaa", "OPENUI_API_KEY_2=sk-th-key-2-bbbb"])
    settings = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    clock = FakeClock(datetime(2026, 12, 17, 10, 0, tzinfo=PT))
    router = OpenUIRouter(settings, now_fn=clock.ts)

    def fake_open_request(key, payload, stream):
        if key.key_id == "key2":
            raise _http_error(401, '{"error":{"message":"Incorrect API key provided","code":"invalid_api_key"}}')
        return FakeResponse()

    monkeypatch.setattr(router, "_open_request", fake_open_request)

    _, key = router.chat_completions({"model": "m", "messages": []})
    assert key.key_id == "key1"
    status = router.status()
    by_id = {item["key_id"]: item for item in status["keys"]}
    assert by_id["key2"]["disabled"] is True
    assert by_id["key2"]["available"] is False

    clock.advance(24 * 3600)
    status = router.status()
    by_id = {item["key_id"]: item for item in status["keys"]}
    assert by_id["key2"]["disabled"] is False
    assert by_id["key2"]["available"] is True


def test_router_raises_quota_error_when_all_keys_cooling(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(tmp_path, ["OPENUI_API_KEY_1=sk-th-key-1-aaaa"])
    settings = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    clock = FakeClock(datetime(2026, 12, 17, 10, 0, tzinfo=PT))
    router = OpenUIRouter(settings, now_fn=clock.ts)

    def always_429(key, payload, stream):
        raise _http_error(429, '{"error":{"message":"needs credits"}}')

    monkeypatch.setattr(router, "_open_request", always_429)
    with pytest.raises(OpenUIError):
        router.chat_completions({"model": "m", "messages": []})
    with pytest.raises(OpenUIQuotaError):
        router.chat_completions({"model": "m", "messages": []})


def test_router_returns_400_without_rotating(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(tmp_path, ["OPENUI_API_KEY_1=sk-th-key-1-aaaa", "OPENUI_API_KEY_2=sk-th-key-2-bbbb"])
    settings = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    router = OpenUIRouter(settings, now_fn=lambda: 0.0)

    attempted: list[str] = []

    def bad_request(key, payload, stream):
        attempted.append(key.key_id)
        raise _http_error(400, '{"error":{"message":"bad request"}}')

    monkeypatch.setattr(router, "_open_request", bad_request)
    with pytest.raises(OpenUIError) as excinfo:
        router.chat_completions({"model": "m", "messages": []})
    assert excinfo.value.status == 400
    assert len(attempted) == 1


def test_router_disables_daily_quota_key_until_utc_reset(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(tmp_path, ["OPENUI_API_KEY_1=sk-th-key-1-aaaa", "OPENUI_API_KEY_2=sk-th-key-2-bbbb"])
    settings = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    clock = FakeClock(datetime(2026, 12, 17, 14, 0, tzinfo=timezone.utc))
    router = OpenUIRouter(settings, now_fn=clock.ts)
    reset = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)

    attempted: list[str] = []

    def fake_open_request(key, payload, stream):
        attempted.append(key.key_id)
        if key.key_id == "key2" and clock.current < reset:
            raise _http_error(
                429,
                json.dumps(
                    {
                        "error": {
                            "message": (
                                "You've used today's free-model requests. They reset at 00:00 UTC "
                                "(in 10h 0m); see console.thesys.dev/limits."
                            ),
                            "type": "promotion_blocked",
                            "param": None,
                        }
                    }
                ),
            )
        return FakeResponse()

    monkeypatch.setattr(router, "_open_request", fake_open_request)

    _, key = router.chat_completions({"model": "m", "messages": []})
    assert key.key_id == "key1"
    assert attempted == ["key2", "key1"]

    status = router.status()
    by_id = {item["key_id"]: item for item in status["keys"]}
    assert by_id["key2"]["disabled"] is False
    assert by_id["key2"]["quota_kind"] == "daily"
    assert by_id["key2"]["quota_left_sec"] == 36000.0
    assert by_id["key2"]["quota_reset_at"] == "2026-12-18T00:00:00Z"
    assert by_id["key2"]["available"] is False

    attempted.clear()
    _, key = router.chat_completions({"model": "m", "messages": []})
    assert key.key_id == "key1"
    assert attempted == ["key1"]

    clock.current = reset + timedelta(seconds=1)
    attempted.clear()
    _, key = router.chat_completions({"model": "m", "messages": []})
    assert key.key_id == "key2"
    assert attempted == ["key2"]


def test_router_monthly_quota_stays_disabled_across_pacific_day_rollover(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(tmp_path, ["OPENUI_API_KEY_1=sk-th-key-1-aaaa", "OPENUI_API_KEY_2=sk-th-key-2-bbbb"])
    settings = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    clock = FakeClock(datetime(2026, 12, 17, 14, 0, tzinfo=timezone.utc))
    router = OpenUIRouter(settings, now_fn=clock.ts)

    def fake_open_request(key, payload, stream):
        if key.key_id == "key2":
            raise _http_error(
                429,
                json.dumps(
                    {
                        "error": {
                            "message": (
                                "You've used this month's free-model usage. It resets on Jan 1; "
                                "see console.thesys.dev/limits."
                            ),
                            "type": "promotion_blocked",
                            "param": None,
                        }
                    }
                ),
            )
        return FakeResponse()

    monkeypatch.setattr(router, "_open_request", fake_open_request)

    _, key = router.chat_completions({"model": "m", "messages": []})
    assert key.key_id == "key1"
    first_status = router.status()
    by_id = {item["key_id"]: item for item in first_status["keys"]}
    assert by_id["key2"]["quota_kind"] == "monthly"
    assert by_id["key2"]["quota_reset_at"] == "2027-01-01T00:00:00Z"
    assert by_id["key2"]["available"] is False

    clock.advance(24 * 3600)
    second_status = router.status()
    assert second_status["date_pt"] != first_status["date_pt"]
    by_id = {item["key_id"]: item for item in second_status["keys"]}
    assert by_id["key2"]["quota_left_sec"] > 0
    assert by_id["key2"]["available"] is False

    attempted: list[str] = []

    def only_key1(key, payload, stream):
        attempted.append(key.key_id)
        return FakeResponse()

    monkeypatch.setattr(router, "_open_request", only_key1)
    _, key = router.chat_completions({"model": "m", "messages": []})
    assert key.key_id == "key1"
    assert attempted == ["key1"]


def test_quota_reset_parser_handles_daily_monthly_and_fallbacks() -> None:
    now = datetime(2026, 12, 17, 14, 0, tzinfo=timezone.utc).timestamp()

    daily_body = json.dumps(
        {"error": {"type": "promotion_blocked", "message": "You've used today's free-model requests. They reset at 00:00 UTC (in 9h 48m)."}}
    )
    assert _is_quota_exhausted(daily_body) is True
    reset_at, kind = _quota_reset_at(daily_body, now)
    assert kind == "daily"
    assert reset_at == datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc).timestamp()

    monthly_body = json.dumps(
        {"error": {"type": "promotion_blocked", "message": "You've used this month's free-model usage. It resets on Jan 1."}}
    )
    reset_at, kind = _quota_reset_at(monthly_body, now)
    assert kind == "monthly"
    assert reset_at == datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp()

    fallback_daily, kind = _quota_reset_at(json.dumps({"error": {"message": "free-model quota reached"}}), now)
    assert kind == "daily"
    assert fallback_daily == datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc).timestamp()

    fallback_monthly, kind = _quota_reset_at(json.dumps({"error": {"message": "monthly free-model quota reached"}}), now)
    assert kind == "monthly"
    assert fallback_monthly == datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp()

    assert _is_quota_exhausted(json.dumps({"error": {"message": "rate limited, slow down"}})) is False


def test_hot_reload_picks_up_new_key_from_env_file(monkeypatch, tmp_path: Path) -> None:
    _clean_openui_env(monkeypatch, tmp_path)
    env = _write_env(tmp_path, ["OPENUI_API_KEY_1=sk-th-key-1-aaaa"])
    first = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    assert len(first.keys) == 1

    with env.open("a", encoding="utf-8") as fh:
        fh.write("OPENUI_API_KEY_2=sk-th-key-2-bbbb\n")
    second = load_openui_settings(env_file=env, cache_dir=tmp_path / "cache")
    assert [k.key_id for k in second.keys] == ["key1", "key2"]
