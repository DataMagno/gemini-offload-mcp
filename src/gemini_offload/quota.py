"""Persistent daily quota tracking (America/Los_Angeles), key rotation, and cooldown state."""
from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Iterator, Literal
from zoneinfo import ZoneInfo

from ._fs import atomic_write_json, file_lock
from .config import Settings

logger = logging.getLogger("gemini_offload.quota")

PT_TZ = ZoneInfo("America/Los_Angeles")


@dataclass(frozen=True)
class SlotSelection:
    """Selected (key_id, model) slot for an outgoing request."""

    key_id: str
    key_fingerprint: str
    model: str
    tier: Literal["strong", "lite"]
    used_today: int
    rpd_limit: int
    last_used_ts: float
    relaxed_exclude: bool = False

    @property
    def slot_id(self) -> str:
        return f"{self.key_id}:{self.model}"


class QuotaManager:
    """Track daily quotas per (key, model), rotate evenly across keys, and enforce cooldowns."""

    def __init__(
        self,
        settings: Settings,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.settings = settings
        self._now_fn = now_fn or (lambda: datetime.now(PT_TZ))
        self._sleep_fn = sleep_fn or time.sleep
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.settings.cache_dir / "quota_state.lock"

    def _current_dt(self) -> datetime:
        dt = self._now_fn()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=PT_TZ)
        return dt.astimezone(PT_TZ)

    def _current_date_pt(self) -> str:
        return self._current_dt().strftime("%Y-%m-%d")

    def _current_ts(self) -> float:
        return self._current_dt().timestamp()

    @contextmanager
    def _locked_state(self, write: bool = True) -> Iterator[dict[str, Any]]:
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self._lock_path):
            state = self._load_and_normalize_locked()
            yield state
            if write:
                atomic_write_json(self.settings.quota_state_path, state)

    def _load_and_normalize_locked(self) -> dict[str, Any]:
        today_pt = self._current_date_pt()
        now_ts = self._current_ts()
        path = self.settings.quota_state_path
        state: dict[str, Any] = {}
        if path.is_file():
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Corrupted quota state (%s); reinitializing.", exc)
                state = {}

        if not isinstance(state, dict):
            state = {}

        history = state.get("history", [])
        if not isinstance(history, list):
            history = []

        key_registry = state.get("key_registry", {})
        if not isinstance(key_registry, dict):
            key_registry = {}
        try:
            next_added_seq = max(1, int(state.get("next_added_seq", 1) or 1))
        except (TypeError, ValueError):
            next_added_seq = 1

        old_date = state.get("date_pt")
        if old_date and old_date != today_pt:
            old_slots = state.get("slots", {})
            strong_used = sum(
                int(s.get("used", 0))
                for s in old_slots.values()
                if isinstance(s, dict) and s.get("tier") == "strong"
            )
            lite_used = sum(
                int(s.get("used", 0))
                for s in old_slots.values()
                if isinstance(s, dict) and s.get("tier") == "lite"
            )
            errors_total = sum(
                int(s.get("errors_today", 0))
                for s in old_slots.values()
                if isinstance(s, dict)
            )
            history.append(
                {
                    "date_pt": old_date,
                    "strong_used": strong_used,
                    "lite_used": lite_used,
                    "errors": errors_total,
                }
            )
            history = history[-7:]
            state = {
                "date_pt": today_pt,
                "slots": {},
                "key_stats": {},
                "history": history,
                "key_registry": key_registry,
                "next_added_seq": next_added_seq,
            }

        if not state.get("date_pt"):
            state = {
                "date_pt": today_pt,
                "slots": {},
                "key_stats": {},
                "history": history,
                "key_registry": key_registry,
                "next_added_seq": next_added_seq,
            }

        slots = state.setdefault("slots", {})
        key_stats = state.setdefault("key_stats", {})

        for key_cfg in self.settings.keys:
            if key_cfg.key_hash not in key_registry or not isinstance(key_registry[key_cfg.key_hash], dict):
                key_registry[key_cfg.key_hash] = {
                    "added_seq": next_added_seq,
                    "first_seen_ts": now_ts,
                }
                next_added_seq += 1
        state["key_registry"] = key_registry
        state["next_added_seq"] = next_added_seq

        existing_ks_by_hash: dict[str, dict[str, Any]] = {}
        for ks in key_stats.values():
            if isinstance(ks, dict) and ks.get("key_hash"):
                existing_ks_by_hash[str(ks["key_hash"])] = dict(ks)

        existing_slots_by_hash_model: dict[tuple[str, str], dict[str, Any]] = {}
        for slot in slots.values():
            if isinstance(slot, dict) and slot.get("key_hash") and slot.get("model"):
                existing_slots_by_hash_model[(str(slot["key_hash"]), str(slot["model"]))] = dict(slot)

        configured_hash_to_kid = {k.key_hash: k.key_id for k in self.settings.keys}
        for stale_slot_id in [
            sid
            for sid, sl in slots.items()
            if isinstance(sl, dict)
            and sl.get("key_hash") in configured_hash_to_kid
            and sl.get("key_id") != configured_hash_to_kid[str(sl["key_hash"])]
        ]:
            slots.pop(stale_slot_id, None)

        for key_cfg in self.settings.keys:
            added_seq = int(key_registry[key_cfg.key_hash].get("added_seq", 0))
            if key_cfg.key_hash in existing_ks_by_hash:
                ks = existing_ks_by_hash[key_cfg.key_hash]
            else:
                legacy_ks = key_stats.get(key_cfg.key_id)
                if isinstance(legacy_ks, dict) and not legacy_ks.get("key_hash"):
                    ks = legacy_ks
                else:
                    ks = {"last_used_ts": 0.0, "recent_timestamps": [], "invalid_today": False}
            ks.setdefault("last_used_ts", 0.0)
            ks.setdefault("recent_timestamps", [])
            ks.setdefault("invalid_today", False)
            ks["key_hash"] = key_cfg.key_hash
            ks["added_seq"] = added_seq
            key_stats[key_cfg.key_id] = ks

            for tier in ("strong", "lite"):
                rpd_limit = self.settings.rpd_for_tier(tier)
                for model in self.settings.models_for_tier(tier):
                    slot_id = f"{key_cfg.key_id}:{model}"
                    matched = existing_slots_by_hash_model.get((key_cfg.key_hash, model))
                    if matched is not None:
                        slot = matched
                    else:
                        existing = slots.get(slot_id)
                        if isinstance(existing, dict) and not existing.get("key_hash"):
                            slot = existing
                        else:
                            slot = {
                                "used": 0,
                                "exhausted_today": False,
                                "cooldown_until": 0.0,
                                "last_used_ts": 0.0,
                                "errors_today": 0,
                                "consecutive_429": 0,
                                "tokens_in": 0,
                                "tokens_out": 0,
                            }
                    slot["key_id"] = key_cfg.key_id
                    slot["key_hash"] = key_cfg.key_hash
                    slot["model"] = model
                    slot["tier"] = tier
                    slot["rpd_limit"] = rpd_limit
                    slot.setdefault("used", 0)
                    slot.setdefault("exhausted_today", False)
                    slot.setdefault("cooldown_until", 0.0)
                    slot.setdefault("last_used_ts", 0.0)
                    slot.setdefault("errors_today", 0)
                    slot.setdefault("consecutive_429", 0)
                    slot.setdefault("tokens_in", 0)
                    slot.setdefault("tokens_out", 0)
                    slots[slot_id] = slot

        return state

    def _key_metrics_for_tier(
        self,
        state: dict[str, Any],
        tier: Literal["strong", "lite"],
        now_ts: float,
    ) -> dict[str, dict[str, Any]]:
        configured_models = self.settings.models_for_tier(tier)
        slots = state.get("slots", {})
        key_stats = state.get("key_stats", {})
        order_map = {k.key_id: idx for idx, k in enumerate(self.settings.keys)}
        rpm_soft_cap = 4 if tier == "strong" else 10
        metrics: dict[str, dict[str, Any]] = {}

        for key_cfg in self.settings.keys:
            kid = key_cfg.key_id
            ks = key_stats.get(kid, {})
            tier_slots = [slots[f"{kid}:{m}"] for m in configured_models if f"{kid}:{m}" in slots]
            total_limit = sum(max(1, int(s.get("rpd_limit", 1))) for s in tier_slots) or 1
            effective_used = sum(
                int(s.get("rpd_limit", 1)) if s.get("exhausted_today") else int(s.get("used", 0))
                for s in tier_slots
            )
            key_tier_ratio = round(effective_used / total_limit, 6)
            recent_count = len([ts for ts in ks.get("recent_timestamps", []) if now_ts - ts <= 60.0])
            rpm_hot = 1 if recent_count >= rpm_soft_cap else 0
            key_last_ts = float(ks.get("last_used_ts", 0.0))
            added_seq = int(ks.get("added_seq", 0))
            order_idx = order_map.get(kid, 0)
            newness_rank = (
                (-added_seq, -order_idx)
                if self.settings.key_order == "newest_first"
                else (added_seq, order_idx)
            )
            metrics[kid] = {
                "rpm_hot": rpm_hot,
                "key_tier_ratio": key_tier_ratio,
                "recent_count": recent_count,
                "key_last_ts": key_last_ts,
                "newness_rank": newness_rank,
            }
        return metrics

    def _key_fingerprint(self, key_id: str) -> str:
        for k in self.settings.keys:
            if k.key_id == key_id:
                return k.fingerprint
        return "***"

    def _eligible_candidates(
        self,
        state: dict[str, Any],
        tier: Literal["strong", "lite"],
        tried_slots: set[str],
        now_ts: float,
    ) -> list[dict[str, Any]]:
        configured_models = set(self.settings.models_for_tier(tier))
        configured_keys = {k.key_id for k in self.settings.keys}
        key_stats = state.get("key_stats", {})

        candidates: list[dict[str, Any]] = []
        for slot_id, slot in state.get("slots", {}).items():
            if slot.get("tier") != tier:
                continue
            if slot.get("key_id") not in configured_keys:
                continue
            if slot.get("model") not in configured_models:
                continue
            if slot_id in tried_slots:
                continue
            if key_stats.get(slot["key_id"], {}).get("invalid_today"):
                continue
            if slot.get("exhausted_today"):
                continue
            if int(slot.get("used", 0)) >= int(slot.get("rpd_limit", 1)):
                continue
            if float(slot.get("cooldown_until", 0.0)) > now_ts:
                continue
            candidates.append(slot)
        return candidates

    def select_slot(
        self,
        tier: Literal["strong", "lite"],
        exclude_model: str | None = None,
        preferred_model: str | None = None,
        tried_slots: set[str] | None = None,
    ) -> SlotSelection | None:
        """Select the least-recently-used eligible slot, balancing keys and models."""
        if not self.settings.keys:
            return None

        tried = tried_slots or set()
        now_ts = self._current_ts()
        with self._locked_state(write=True) as state:
            candidates = self._eligible_candidates(state, tier, tried, now_ts)
            if not candidates:
                return None

            relaxed = False
            filtered = candidates
            if exclude_model:
                without_excluded = [s for s in candidates if s["model"] != exclude_model]
                if without_excluded:
                    filtered = without_excluded
                else:
                    relaxed = True
                    logger.warning(
                        "All alternative models in %s unavailable; relaxing exclude_model=%s",
                        tier,
                        exclude_model,
                    )

            models_order = list(self.settings.models_for_tier(tier))
            metrics = self._key_metrics_for_tier(state, tier, now_ts)

            def sort_key(slot: dict[str, Any]) -> tuple[Any, ...]:
                kid = slot["key_id"]
                m = metrics[kid]
                pref_rank = 0 if (preferred_model and slot["model"] == preferred_model) else 1
                slot_ratio = round(float(slot.get("used", 0)) / max(1, int(slot.get("rpd_limit", 1))), 6)
                try:
                    model_idx = models_order.index(slot["model"])
                except ValueError:
                    model_idx = 999
                return (
                    pref_rank,
                    m["rpm_hot"],
                    m["key_tier_ratio"],
                    m["recent_count"],
                    m["key_last_ts"],
                    slot_ratio,
                    model_idx,
                    m["newness_rank"],
                )

            chosen = min(filtered, key=sort_key)
            return SlotSelection(
                key_id=chosen["key_id"],
                key_fingerprint=self._key_fingerprint(chosen["key_id"]),
                model=chosen["model"],
                tier=tier,
                used_today=int(chosen.get("used", 0)),
                rpd_limit=int(chosen.get("rpd_limit", 1)),
                last_used_ts=float(chosen.get("last_used_ts", 0.0)),
                relaxed_exclude=relaxed,
            )

    def rank_keys_for_tier(self, tier: Literal["strong", "lite"]) -> list[tuple[str, bool]]:
        """Rank configured keys for parallel fan-out, preferring eligible and newest/freshest keys."""
        if not self.settings.keys:
            return []
        now_ts = self._current_ts()
        with self._locked_state(write=True) as state:
            metrics = self._key_metrics_for_tier(state, tier, now_ts)
            configured_models = self.settings.models_for_tier(tier)
            slots = state.get("slots", {})
            key_stats = state.get("key_stats", {})

            ranked_rows: list[tuple[tuple[Any, ...], str, bool]] = []
            for key_cfg in self.settings.keys:
                kid = key_cfg.key_id
                ks = key_stats.get(kid, {})
                if ks.get("invalid_today"):
                    availability_rank = 2
                else:
                    has_eligible = False
                    has_cooldown_only = False
                    for model in configured_models:
                        slot = slots.get(f"{kid}:{model}", {})
                        if slot.get("exhausted_today") or int(slot.get("used", 0)) >= int(slot.get("rpd_limit", 1)):
                            continue
                        if float(slot.get("cooldown_until", 0.0)) > now_ts:
                            has_cooldown_only = True
                        else:
                            has_eligible = True
                            break
                    availability_rank = 0 if has_eligible else (1 if has_cooldown_only else 2)

                m = metrics[kid]
                sort_tuple = (
                    availability_rank,
                    m["rpm_hot"],
                    m["key_tier_ratio"],
                    m["recent_count"],
                    m["key_last_ts"],
                    m["newness_rank"],
                )
                ranked_rows.append((sort_tuple, kid, availability_rank == 0))

            ranked_rows.sort(key=lambda item: item[0])
            return [(kid, usable) for _, kid, usable in ranked_rows]

    def earliest_cooldown_wait(
        self,
        tier: Literal["strong", "lite"],
        exclude_model: str | None = None,
        tried_slots: set[str] | None = None,
    ) -> float | None:
        """Return remaining cooldown seconds for the earliest recoverable slot, if any."""
        if not self.settings.keys:
            return None
        tried = tried_slots or set()
        now_ts = self._current_ts()
        with self._locked_state(write=False) as state:
            configured_models = set(self.settings.models_for_tier(tier))
            configured_keys = {k.key_id for k in self.settings.keys}
            key_stats = state.get("key_stats", {})
            waits: list[float] = []
            waits_no_excl: list[float] = []
            for slot_id, slot in state.get("slots", {}).items():
                if slot.get("tier") != tier or slot_id in tried:
                    continue
                if slot.get("key_id") not in configured_keys or slot.get("model") not in configured_models:
                    continue
                if key_stats.get(slot["key_id"], {}).get("invalid_today"):
                    continue
                if slot.get("exhausted_today") or int(slot.get("used", 0)) >= int(slot.get("rpd_limit", 1)):
                    continue
                cd = float(slot.get("cooldown_until", 0.0))
                if cd > now_ts:
                    diff = cd - now_ts
                    waits_no_excl.append(diff)
                    if not exclude_model or slot.get("model") != exclude_model:
                        waits.append(diff)
            pool = waits or waits_no_excl
            return min(pool) if pool else None

    def wait_for_pacing(self, slot: SlotSelection) -> float:
        """Respect minimum per-key/slot interval to stay friendly with RPM limits."""
        min_interval = self.settings.min_interval_sec
        if min_interval <= 0:
            return 0.0
        now_ts = self._current_ts()
        with self._locked_state(write=False) as state:
            slot_data = state.get("slots", {}).get(slot.slot_id, {})
            key_data = state.get("key_stats", {}).get(slot.key_id, {})
            last_slot_ts = float(slot_data.get("last_used_ts", 0.0))
            last_key_ts = float(key_data.get("last_used_ts", 0.0))
            last_ts = max(last_slot_ts, last_key_ts)
        elapsed = now_ts - last_ts
        if last_ts > 0 and elapsed < min_interval:
            wait_sec = min_interval - elapsed
            self._sleep_fn(wait_sec)
            return wait_sec
        return 0.0

    def record_success(
        self,
        key_id: str,
        model: str,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        """Record a successful request and update token/RPD counters."""
        now_ts = self._current_ts()
        slot_id = f"{key_id}:{model}"
        with self._locked_state(write=True) as state:
            slot = state["slots"].get(slot_id)
            if slot is not None:
                slot["used"] = int(slot.get("used", 0)) + 1
                slot["consecutive_429"] = 0
                slot["cooldown_until"] = 0.0
                slot["last_used_ts"] = now_ts
                slot["tokens_in"] = int(slot.get("tokens_in", 0)) + max(0, int(tokens_in))
                slot["tokens_out"] = int(slot.get("tokens_out", 0)) + max(0, int(tokens_out))

            ks = state["key_stats"].setdefault(
                key_id, {"last_used_ts": 0.0, "recent_timestamps": [], "invalid_today": False}
            )
            ks["last_used_ts"] = now_ts
            recent = [ts for ts in ks.get("recent_timestamps", []) if now_ts - ts <= 60.0]
            recent.append(now_ts)
            ks["recent_timestamps"] = recent

    def record_rate_limit(
        self,
        key_id: str,
        model: str,
        is_daily: bool,
        retry_after: float | None = None,
    ) -> float:
        """Record a 429 rate-limit response and return applied cooldown seconds."""
        now_ts = self._current_ts()
        slot_id = f"{key_id}:{model}"
        with self._locked_state(write=True) as state:
            slot = state["slots"].get(slot_id)
            if slot is None:
                return 0.0
            slot["errors_today"] = int(slot.get("errors_today", 0)) + 1
            slot["last_used_ts"] = now_ts
            ks = state["key_stats"].setdefault(
                key_id, {"last_used_ts": 0.0, "recent_timestamps": [], "invalid_today": False}
            )
            ks["last_used_ts"] = now_ts

            if is_daily:
                slot["exhausted_today"] = True
                slot["cooldown_until"] = now_ts + 86400.0
                return 86400.0

            consec = int(slot.get("consecutive_429", 0)) + 1
            slot["consecutive_429"] = consec
            if consec >= 4:
                cooldown = 900.0
            else:
                base = 5.0 * (2 ** (consec - 1))
                cooldown = min(120.0, float(retry_after) if retry_after and retry_after > 0 else base)
            slot["cooldown_until"] = now_ts + cooldown
            return cooldown

    def record_transient_error(self, key_id: str, model: str, code: int) -> float:
        """Record a transient server/network error without consuming daily quota."""
        del code
        now_ts = self._current_ts()
        slot_id = f"{key_id}:{model}"
        cooldown = 10.0
        with self._locked_state(write=True) as state:
            slot = state["slots"].get(slot_id)
            if slot is not None:
                slot["errors_today"] = int(slot.get("errors_today", 0)) + 1
                slot["cooldown_until"] = max(float(slot.get("cooldown_until", 0.0)), now_ts + cooldown)
                slot["last_used_ts"] = now_ts
        return cooldown

    def invalidate_key_for_today(self, key_id: str, reason: str = "") -> None:
        """Disable a rejected API key for the remainder of the Pacific day."""
        now_ts = self._current_ts()
        with self._locked_state(write=True) as state:
            ks = state["key_stats"].setdefault(
                key_id, {"last_used_ts": 0.0, "recent_timestamps": [], "invalid_today": False}
            )
            ks["invalid_today"] = True
            ks["invalid_reason"] = reason[:200]
            for slot in state.get("slots", {}).values():
                if slot.get("key_id") == key_id:
                    slot["exhausted_today"] = True
                    slot["cooldown_until"] = now_ts + 86400.0

    def get_status(self) -> dict[str, Any]:
        """Build consolidated daily quota summary by tier and slot."""
        now_ts = self._current_ts()
        with self._locked_state(write=True) as state:
            strong_used = 0
            strong_limit = 0
            strong_remaining = 0
            lite_used = 0
            lite_limit = 0
            lite_remaining = 0
            slots_report: list[dict[str, Any]] = []
            key_stats = state.get("key_stats", {})

            configured_keys = {k.key_id for k in self.settings.keys}
            for slot_id, slot in sorted(state.get("slots", {}).items()):
                kid = slot.get("key_id")
                model = slot.get("model")
                tier = slot.get("tier")
                if kid not in configured_keys:
                    continue
                if tier not in ("strong", "lite") or model not in self.settings.models_for_tier(tier):
                    continue

                used = int(slot.get("used", 0))
                rpd = int(slot.get("rpd_limit", 1))
                exhausted = bool(slot.get("exhausted_today")) or bool(
                    key_stats.get(kid, {}).get("invalid_today")
                )
                rem = 0 if exhausted else max(0, rpd - used)
                cd_rem = max(0.0, round(float(slot.get("cooldown_until", 0.0)) - now_ts, 1))

                if tier == "strong":
                    strong_used += used
                    strong_limit += rpd
                    strong_remaining += rem
                else:
                    lite_used += used
                    lite_limit += rpd
                    lite_remaining += rem

                slots_report.append(
                    {
                        "slot": slot_id,
                        "key_id": kid,
                        "key_fingerprint": self._key_fingerprint(kid),
                        "model": model,
                        "tier": tier,
                        "used": used,
                        "rpd_limit": rpd,
                        "remaining": rem,
                        "exhausted_today": exhausted,
                        "cooldown_remaining_sec": cd_rem,
                        "errors_today": int(slot.get("errors_today", 0)),
                        "tokens_in": int(slot.get("tokens_in", 0)),
                        "tokens_out": int(slot.get("tokens_out", 0)),
                    }
                )

            return {
                "date_pt": state.get("date_pt"),
                "key_order": self.settings.key_order,
                "keys_configured": [
                    {
                        "key_id": k.key_id,
                        "fingerprint": k.fingerprint,
                        "source": k.source,
                        "added_seq": int(key_stats.get(k.key_id, {}).get("added_seq", 0)),
                        "invalid_today": bool(key_stats.get(k.key_id, {}).get("invalid_today", False)),
                    }
                    for k in self.settings.keys
                ],
                "strong": {
                    "used": strong_used,
                    "limit": strong_limit,
                    "remaining": strong_remaining,
                },
                "lite": {
                    "used": lite_used,
                    "limit": lite_limit,
                    "remaining": lite_remaining,
                },
                "slots": slots_report,
            }
