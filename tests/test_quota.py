"""QuotaManager unit tests: key alternation, Pacific midnight reset, and cooldowns."""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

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

    assert [k for k, _ in chosen] == ["key1", "key2", "key1", "key2", "key1", "key2"]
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
    assert status["strong"]["limit"] == 120
    assert status["strong"]["remaining"] == 20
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
    assert status_after["strong"]["remaining"] == 120


def test_quota_cooldown_and_exclude_relaxation(test_settings) -> None:
    clock = FakeClock(datetime(2026, 12, 6, 12, 0, 0, tzinfo=PT))
    qm = QuotaManager(test_settings, now_fn=clock.now, sleep_fn=lambda _: None)

    for k in ("key1", "key2"):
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
