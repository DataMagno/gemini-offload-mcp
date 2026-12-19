"""QuotaManager unit tests: key alternation, Pacific midnight reset, and cooldowns."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from gemini_offload.config import ApiKeyConfig, Settings
from gemini_offload.quota import QuotaManager

PT = ZoneInfo("America/Los_Angeles")


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current = self.current + timedelta(seconds=seconds)


def test_quota_alternates_keys_and_balances_models(test_settings) -> None:
    clock = FakeClock(datetime(2026, 12, 6, 10, 0, 0, tzinfo=PT))
    qm = QuotaManager(test_settings, now_fn=clock.now, sleep_fn=lambda _: None)

    chosen = []
    for _ in range(6):
        slot = qm.select_slot("strong")
        assert slot is not None
        chosen.append((slot.key_id, slot.model))
        qm.record_success(slot.key_id, slot.model, tokens_in=100, tokens_out=200)
        clock.advance(1.0)

    assert [k for k, _ in chosen] == ["key2", "key1", "key2", "key1", "key2", "key1"]
    assert len(set(chosen)) == 6


def test_quota_tracks_across_strong_models(test_settings) -> None:
    clock = FakeClock(datetime(2026, 12, 6, 8, 0, 0, tzinfo=PT))
    qm = QuotaManager(test_settings, now_fn=clock.now, sleep_fn=lambda _: None)

    for _ in range(50):
        s_first = qm.select_slot("strong")
        assert s_first is not None
        qm.record_success(s_first.key_id, s_first.model)
        clock.advance(65.0)

        s_review = qm.select_slot("strong", exclude_model=s_first.model)
        assert s_review is not None
        assert s_review.model != s_first.model
        qm.record_success(s_review.key_id, s_review.model)
        clock.advance(65.0)

    status = qm.get_status()
    assert status["strong"]["used"] == 100
    assert status["strong"]["limit"] == 160
    assert status["strong"]["remaining"] == 60
    for slot in status["slots"]:
        if slot["tier"] == "strong":
            assert slot["used"] <= 20


def test_quota_reset_on_pacific_midnight(test_settings) -> None:
    clock = FakeClock(datetime(2026, 12, 6, 23, 55, 0, tzinfo=PT))
    qm = QuotaManager(test_settings, now_fn=clock.now, sleep_fn=lambda _: None)

    slot = qm.select_slot("strong")
    assert slot is not None
    qm.record_success(slot.key_id, slot.model)
    qm.record_rate_limit("key2", "gemini-4-hydrogen", is_daily=True)
    assert qm.get_status()["strong"]["used"] == 1

    clock.advance(600)
    status_after = qm.get_status()
    assert status_after["date_pt"] == "2026-12-07"
    assert status_after["strong"]["used"] == 0
    assert status_after["strong"]["remaining"] == 160


def test_quota_cooldown_and_exclude_relaxation(test_settings) -> None:
    clock = FakeClock(datetime(2026, 12, 6, 12, 0, 0, tzinfo=PT))
    qm = QuotaManager(test_settings, now_fn=clock.now, sleep_fn=lambda _: None)

    for k in ("key1", "key2"):
        qm.record_rate_limit(k, "gemini-helium", is_daily=True)
        qm.record_rate_limit(k, "gemini-3.8-flash", is_daily=True)
        qm.record_rate_limit(k, "gemini-3.6-flash", is_daily=True)

    slot = qm.select_slot("strong", exclude_model="gemini-4-hydrogen")
    assert slot is not None
    assert slot.model == "gemini-4-hydrogen"
    assert slot.relaxed_exclude is True

    cd = qm.record_rate_limit("key1", "gemini-4-hydrogen", is_daily=False, retry_after=10.0)
    assert cd == 10.0
    slot2 = qm.select_slot("strong")
    assert slot2 is not None and slot2.key_id == "key2"

    qm.record_rate_limit("key2", "gemini-4-hydrogen", is_daily=False, retry_after=10.0)
    assert qm.select_slot("strong") is None
    wait = qm.earliest_cooldown_wait("strong")
    assert wait is not None and 9.0 <= wait <= 10.0

    clock.advance(11.0)
    assert qm.select_slot("strong") is not None


def test_dynamic_n_keys_newest_first_midday_addition_and_replacement(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".cache"
    clock = FakeClock(datetime(2026, 12, 6, 9, 0, 0, tzinfo=PT))

    s_initial = Settings(
        cache_dir=cache_dir,
        keys=(
            ApiKeyConfig("key1", "TEST_DYNAMIC_KEY_0001", "...0001"),
            ApiKeyConfig("key2", "TEST_DYNAMIC_KEY_0002", "...0002"),
        ),
        min_interval_sec=0.0,
    )
    qm = QuotaManager(s_initial, now_fn=clock.now, sleep_fn=lambda _: None)

    for _ in range(20):
        slot = qm.select_slot("strong")
        assert slot is not None
        qm.record_success(slot.key_id, slot.model)
        clock.advance(65.0)
    qm.record_rate_limit("key1", "gemini-3.6-flash", is_daily=True)

    # Hot-add key3 and key4 midday: newest keys enter at ratio 0.0 and rotate first
    s_expanded = Settings(
        cache_dir=cache_dir,
        keys=(
            ApiKeyConfig("key1", "TEST_DYNAMIC_KEY_0001", "...0001"),
            ApiKeyConfig("key2", "TEST_DYNAMIC_KEY_0002", "...0002"),
            ApiKeyConfig("key3", "TEST_DYNAMIC_KEY_0003", "...0003"),
            ApiKeyConfig("key4", "TEST_DYNAMIC_KEY_0004", "...0004"),
        ),
        min_interval_sec=0.0,
    )
    qm2 = QuotaManager(s_expanded, now_fn=clock.now, sleep_fn=lambda _: None)

    next_six = []
    for _ in range(6):
        slot = qm2.select_slot("strong")
        assert slot is not None
        next_six.append(slot.key_id)
        qm2.record_success(slot.key_id, slot.model)
        clock.advance(65.0)
    assert next_six == ["key4", "key3", "key4", "key3", "key4", "key3"]

    # RPM burst spill: 8 rapid calls within 10s saturate strong rpm_soft_cap=4 on key4+key3,
    # so the 9th rapid call spills cleanly to key2 instead of piling onto hot keys
    burst = []
    for _ in range(9):
        slot = qm2.select_slot("strong")
        assert slot is not None
        burst.append(slot.key_id)
        qm2.record_success(slot.key_id, slot.model)
        clock.advance(1.0)
    assert burst[:8] == ["key4", "key3", "key4", "key3", "key4", "key3", "key4", "key3"]
    assert burst[8] == "key2"

    # Secret replacement on key1 resets old usage/exhaustion and promotes key1 to newest added_seq
    clock.advance(65.0)
    s_replaced = Settings(
        cache_dir=cache_dir,
        keys=(
            ApiKeyConfig("key1", "TEST_DYNAMIC_KEY_0001_NEW", "..._NEW"),
            ApiKeyConfig("key2", "TEST_DYNAMIC_KEY_0002", "...0002"),
            ApiKeyConfig("key3", "TEST_DYNAMIC_KEY_0003", "...0003"),
            ApiKeyConfig("key4", "TEST_DYNAMIC_KEY_0004", "...0004"),
        ),
        min_interval_sec=0.0,
    )
    qm3 = QuotaManager(s_replaced, now_fn=clock.now, sleep_fn=lambda _: None)
    status = qm3.get_status()
    k1_meta = next(k for k in status["keys_configured"] if k["key_id"] == "key1")
    assert k1_meta["added_seq"] == 5
    for slot_row in status["slots"]:
        if slot_row["key_id"] == "key1" and slot_row["tier"] == "strong":
            assert slot_row["used"] == 0
            assert slot_row["exhausted_today"] is False
    first_after_replace = qm3.select_slot("strong")
    assert first_after_replace is not None and first_after_replace.key_id == "key1"

    # oldest_first mode selects key1 before key2 on a fresh pool
    s_oldest = Settings(
        cache_dir=tmp_path / ".cache_oldest",
        keys=(
            ApiKeyConfig("key1", "TEST_OLDEST_0001", "...0001"),
            ApiKeyConfig("key2", "TEST_OLDEST_0002", "...0002"),
        ),
        key_order="oldest_first",
        min_interval_sec=0.0,
    )
    qm_oldest = QuotaManager(s_oldest, now_fn=clock.now, sleep_fn=lambda _: None)
    assert qm_oldest.select_slot("strong").key_id == "key1"
