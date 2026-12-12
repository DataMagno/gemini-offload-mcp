"""Image quota guard: measure real Antigravity usage, pause every block, keep an audit ledger.

The Antigravity CLI exposes the account quota through ``agy usage --json``. Each
generation is bracketed by two reads of the configured bucket, and the drop is
accumulated into a block. When the block crosses ``block_fraction`` (5% by
default) the pipeline pauses and the user has to resume explicitly.

The whole paid render (gate -> spawn -> measure -> commit) runs inside one
exclusive file lock, so two MCP sessions or a concurrent CLI can never both
spend the same block. If a previous process died mid-render, the reservation it
left behind is reconciled on the next gate instead of being silently forgotten.

``reset_time`` from the upstream service is not stable: it drifts by minutes
while the window is open, so it is only treated as a new window when it jumps
forward by more than :data:`WINDOW_ADVANCE_TOLERANCE`.
"""
from __future__ import annotations

import json
import logging
import math
import os
import shlex
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator
from zoneinfo import ZoneInfo

from ._fs import atomic_write_json, file_lock
from .config import ImageSettings, Settings, resolve_executable

logger = logging.getLogger("gemini_offload.image_budget")

PT_TZ = ZoneInfo("America/Los_Angeles")
SCHEMA_VERSION = 1
HISTORY_LIMIT = 7
WINDOW_ADVANCE_TOLERANCE = timedelta(hours=1)
ZERO_DELTA_LIMIT = 2

# (command, timeout) -> stdout of the usage probe
UsageRunner = Callable[[list[str], float], str]
NotifyRunner = Callable[[str, str], None]


@dataclass(frozen=True)
class UsageSnapshot:
    """One reading of the account quota buckets."""

    ok: bool
    remaining: float | None = None
    reset_at: str | None = None
    error: str | None = None

    @property
    def window_id(self) -> str | None:
        """The quota window is identified by when it resets."""
        return self.reset_at

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "remaining": self.remaining,
            "reset_at": self.reset_at,
            "error": self.error,
        }


def parse_reset_time(value: Any) -> datetime | None:
    """Parse the upstream ``reset_time``; anything unreadable is treated as unknown."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=PT_TZ)


def _default_usage_runner(cmd: list[str], timeout: float) -> str:
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd)} exited with {completed.returncode}: "
            f"{(completed.stderr or '').strip()[:200]}"
        )
    return completed.stdout


def _default_notify_runner(command: str, payload: str) -> None:
    """Run the notification hook without a shell, feeding the event on stdin."""
    argv = shlex.split(command)
    if not argv:
        return
    subprocess.run(argv, input=payload, text=True, timeout=20, check=False)


def parse_usage_payload(raw: str, bucket_id: str) -> UsageSnapshot:
    """Extract one bucket from ``agy usage --json`` output (tolerant to extra fields)."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return UsageSnapshot(ok=False, error=f"usage payload is not JSON: {exc}")

    groups = ((payload.get("command") or {}).get("data") or {}).get("groups") or []
    for group in groups:
        for bucket in group.get("buckets") or []:
            if bucket.get("id") != bucket_id:
                continue
            remaining = bucket.get("remaining_fraction")
            try:
                fraction = float(remaining)
            except (TypeError, ValueError):
                return UsageSnapshot(
                    ok=False, error=f"bucket {bucket_id!r} has no numeric remaining_fraction"
                )
            if not math.isfinite(fraction):
                return UsageSnapshot(
                    ok=False, error=f"bucket {bucket_id!r} has a non-finite remaining_fraction"
                )
            reset_at = bucket.get("reset_time")
            return UsageSnapshot(
                ok=True,
                remaining=max(0.0, min(1.0, fraction)),
                reset_at=reset_at if parse_reset_time(reset_at) else None,
            )
    return UsageSnapshot(ok=False, error=f"bucket {bucket_id!r} not found in usage payload")


class ImageBudget:
    """Persistent block budget for image generation, keyed by the upstream quota window."""

    def __init__(
        self,
        settings: Settings,
        usage_runner: UsageRunner | None = None,
        notify_runner: NotifyRunner | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings
        self.image: ImageSettings = settings.image
        self.state_path: Path = settings.image_budget_path
        self.ledger_path: Path = settings.image_ledger_path
        self._state_lock = self.state_path.with_suffix(".lock")
        self._ledger_lock = self.ledger_path.with_suffix(".lock")
        self._render_lock = self.image.image_dir / "render.lock"
        self._usage_runner = usage_runner or _default_usage_runner
        self._notify_runner = notify_runner or (
            _default_notify_runner if self.image.notify_cmd else None
        )
        self._now_fn = now_fn or (lambda: datetime.now(PT_TZ))
        self._local = threading.local()

    # ------------------------------------------------------------------ helpers
    def _now(self) -> datetime:
        dt = self._now_fn()
        return dt.replace(tzinfo=PT_TZ) if dt.tzinfo is None else dt.astimezone(PT_TZ)

    def _today(self) -> str:
        return self._now().strftime("%Y-%m-%d")

    def read_usage(self) -> UsageSnapshot:
        """Run ``agy usage --json`` and return the configured bucket (never raises)."""
        cmd = [resolve_executable(self.image.agy_bin), "usage", "--json"]
        try:
            raw = self._usage_runner(cmd, min(60.0, self.image.timeout_sec))
        except Exception as exc:  # noqa: BLE001 - misconfigured binary must not crash the tool
            logger.warning("agy usage probe failed: %s", exc)
            return UsageSnapshot(ok=False, error=str(exc))
        return parse_usage_payload(raw, self.image.bucket_id)

    def _default_state(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "bucket_id": self.image.bucket_id,
            "window_reset_at": None,
            "block_fraction": self.image.block_fraction,
            "block_used": 0.0,
            "block_index": 1,
            "block_start_remaining": None,
            "zero_delta_streak": 0,
            "paused": False,
            "paused_at": None,
            "paused_reason": None,
            "unmeasured": False,
            "in_flight": None,
            "totals": {"agy_images": 0, "drafts": 0, "keeps": 0, "measured_renders": 0},
            "day_pt": self._today(),
            "day": {"drafts": 0, "agy_images": 0},
            "last_usage": None,
            "history": [],
        }

    @contextmanager
    def _locked_state(self) -> Iterator[tuple[dict[str, Any], bool]]:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self._state_lock):
            state, corrupted = self._load()
            yield state, corrupted
            atomic_write_json(self.state_path, state)

    def _load(self) -> tuple[dict[str, Any], bool]:
        state = self._default_state()
        if not self.state_path.is_file():
            return state, False
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Corrupted image budget state (%s); pausing until explicit resume.", exc)
            return self._corrupt(state), True
        if not isinstance(loaded, dict):
            logger.error("Image budget state is not an object; pausing until explicit resume.")
            return self._corrupt(state), True
        if loaded.get("schema_version") != SCHEMA_VERSION:
            logger.error("Unknown image budget schema %r; pausing.", loaded.get("schema_version"))
            return self._corrupt(state), True
        try:
            loaded["block_used"] = max(0.0, float(loaded.get("block_used") or 0.0))
            loaded["block_fraction"] = float(
                loaded.get("block_fraction") or self.image.block_fraction
            )
            loaded["block_index"] = max(1, int(loaded.get("block_index") or 1))
            loaded["zero_delta_streak"] = max(0, int(loaded.get("zero_delta_streak") or 0))
            baseline = loaded.get("block_start_remaining")
            loaded["block_start_remaining"] = (
                None if baseline is None else max(0.0, min(1.0, float(baseline)))
            )
            if not math.isfinite(loaded["block_used"]) or not math.isfinite(
                loaded["block_fraction"]
            ):
                raise ValueError("non-finite counters")
        except (TypeError, ValueError) as exc:
            logger.error("Invalid image budget values (%s); pausing until explicit resume.", exc)
            return self._corrupt(state), True
        state.update(loaded)
        if state.get("day_pt") != self._today():
            state["day_pt"] = self._today()
            state["day"] = {"drafts": 0, "agy_images": 0}
        return state, False

    def _corrupt(self, state: dict[str, Any]) -> dict[str, Any]:
        merged = dict(state)
        merged["paused"] = True
        merged["paused_reason"] = "corrupt"
        merged["paused_at"] = self._now().isoformat()
        return merged

    def _window_advanced(self, previous: Any, current: Any) -> bool:
        """Only a jump forward beyond the drift tolerance counts as a new window."""
        prev_dt = parse_reset_time(previous)
        new_dt = parse_reset_time(current)
        if prev_dt is None or new_dt is None:
            return False
        return new_dt > prev_dt + WINDOW_ADVANCE_TOLERANCE

    def _same_window(self, before: UsageSnapshot, after: UsageSnapshot) -> bool:
        """Two reads belong to the same block unless the upstream window jumped forward."""
        if not (before.ok and after.ok):
            return False
        if before.remaining is None or after.remaining is None:
            return False
        if before.reset_at is None or after.reset_at is None:
            return False
        prev = parse_reset_time(before.reset_at)
        cur = parse_reset_time(after.reset_at)
        if prev is None or cur is None:
            return False
        return not (cur > prev + WINDOW_ADVANCE_TOLERANCE)

    def _sync_window(self, state: dict[str, Any], snapshot: UsageSnapshot) -> None:
        """Close the current block only when the upstream window genuinely advanced."""
        if not snapshot.ok or not snapshot.reset_at:
            return
        previous = state.get("window_reset_at")
        if previous is None:
            state["window_reset_at"] = snapshot.reset_at
            return
        if not self._window_advanced(previous, snapshot.reset_at):
            prev_dt = parse_reset_time(previous)
            new_dt = parse_reset_time(snapshot.reset_at)
            if prev_dt and new_dt and new_dt > prev_dt:
                state["window_reset_at"] = snapshot.reset_at
            return
        history = list(state.get("history") or [])
        history.append(
            {
                "window_reset_at": previous,
                "block_used": state.get("block_used", 0.0),
                "block_index": state.get("block_index", 1),
                "closed_at": self._now().isoformat(),
            }
        )
        state["history"] = history[-HISTORY_LIMIT:]
        state["window_reset_at"] = snapshot.reset_at
        state["block_used"] = 0.0
        state["block_index"] = 1
        state["block_start_remaining"] = snapshot.remaining
        state["zero_delta_streak"] = 0
        if state.get("paused_reason") != "corrupt":
            state["paused"] = False
            state["paused_at"] = None
            state["paused_reason"] = None
            state["unmeasured"] = False
        state["in_flight"] = None

    def _pid_alive(self, pid: Any) -> bool:
        try:
            os.kill(int(pid), 0)
        except (ValueError, TypeError, ProcessLookupError, PermissionError, OSError):
            return False
        return True

    def _reconcile_orphan(self, state: dict[str, Any], snapshot: UsageSnapshot) -> dict[str, Any] | None:
        """Attribute the cost of a render whose owner died (or leaked) before measuring it.

        Called inside the render lock, so any reservation older than the render timeout
        belongs to a render that will never settle, even when the PID is still alive
        (the same process can leak a reservation after an exception).
        """
        reservation = state.get("in_flight")
        if not isinstance(reservation, dict):
            return None
        started = float(reservation.get("started_monotonic") or 0.0)
        age = time.monotonic() - started if started else float("inf")
        if age <= self.image.timeout_sec and self._pid_alive(reservation.get("pid")):
            return None
        before_remaining = reservation.get("before_remaining")
        before_window = reservation.get("window_reset_at")
        delta: float | None = None
        reason = "orphan_unmeasured"
        if (
            snapshot.ok
            and snapshot.remaining is not None
            and before_remaining is not None
            and before_window == snapshot.window_id
        ):
            delta = max(0.0, float(before_remaining) - float(snapshot.remaining))
            reason = "orphan_render"
        state["in_flight"] = None
        if delta is not None:
            state["block_used"] = round(float(state["block_used"]) + delta, 6)
            state["totals"]["measured_renders"] += 1
        state["paused"] = True
        state["paused_reason"] = reason
        state["paused_at"] = self._now().isoformat()
        self.record(
            "orphan_render",
            {"delta": None if delta is None else round(delta, 6), "reason": reason},
        )
        return {"reason": reason, "delta": delta}

    # ------------------------------------------------------------------ ledger
    def record(self, event: str, payload: dict[str, Any] | None = None) -> None:
        """Append one audit event to the JSONL ledger (never fatal)."""
        entry = {
            "ts": self._now().isoformat(),
            "event": event,
            **(payload or {}),
        }
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with file_lock(self._ledger_lock):
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:  # pragma: no cover - disk full / permissions
            logger.warning("Could not write image ledger: %s", exc)

    # ------------------------------------------------------------------ status
    def status(self, snapshot: UsageSnapshot | None = None) -> dict[str, Any]:
        """Read the budget. Never changes the gate: reading must not un-pause a block."""
        snapshot = snapshot if snapshot is not None else self.read_usage()
        with self._locked_state() as (state, corrupted):
            if snapshot.ok:
                state["last_usage"] = {
                    **snapshot.as_dict(),
                    "read_at": self._now().isoformat(),
                }
            used = float(state["block_used"])
            fraction = float(state["block_fraction"])
            return {
                "ok": True,
                "window": {
                    "bucket_id": state["bucket_id"],
                    "reset_at": state.get("window_reset_at"),
                    "block_index": state["block_index"],
                },
                "block_fraction": fraction,
                "block_used": round(used, 6),
                "block_used_pct": round(used * 100, 2),
                "remaining_to_checkpoint": round(max(0.0, fraction - used), 6),
                "paused": bool(state["paused"]),
                "paused_reason": state.get("paused_reason"),
                "paused_at": state.get("paused_at"),
                "unmeasured": bool(state.get("unmeasured")),
                "totals": state["totals"],
                "today": state["day"],
                "bucket": snapshot.as_dict(),
                "next_checkpoint_pct": round((int(state["block_index"]) + 1) * fraction * 100, 2),
                "agy_bin": resolve_executable(self.image.agy_bin),
                "drafts_configured": self.image.flux_enabled,
                "image_dir": str(self.image.image_dir),
                "flux_model": self.image.flux_model,
                "flux_steps": self.image.flux_steps,
                "review_enabled": self.image.review,
            }

    # ------------------------------------------------------------------ render lock
    @contextmanager
    def render_slot(self) -> Iterator[None]:
        """Serialize the whole paid render across threads and processes (re-entrant)."""
        if self.inside_render:
            yield
            return
        self.image.image_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self._render_lock):
            self._local.depth = 1
            try:
                yield
            finally:
                self._local.depth = 0

    @property
    def inside_render(self) -> bool:
        return bool(getattr(self._local, "depth", 0))

    # ------------------------------------------------------------------ gate
    def begin(self) -> dict[str, Any]:
        """Decide whether a paid render may start, returning the snapshot to compare later.

        Must be called inside :meth:`render_slot`; it fails closed when the quota probe
        is unavailable, because an unmeasurable render is indistinguishable from a free one.
        """
        snapshot = self.read_usage()
        with self._locked_state() as (state, corrupted):
            if not corrupted:
                self._sync_window(state, snapshot)
            orphan = self._reconcile_orphan(state, snapshot)
            blocked_by_consumption = float(state["block_used"]) >= float(state["block_fraction"])
            if blocked_by_consumption and not state["paused"]:
                state["paused"] = True
                state["paused_reason"] = "block_consumed"
                state["paused_at"] = self._now().isoformat()
            allowed, reason = True, None
            if corrupted:
                allowed, reason = False, "corrupt"
            elif state["paused"]:
                allowed, reason = False, str(state["paused_reason"] or "paused")
            elif not snapshot.ok:
                allowed, reason = False, "usage_unavailable"
            elif (
                snapshot.remaining is not None
                and snapshot.remaining <= self.image.min_remaining
            ):
                allowed, reason = False, "bucket_low"
            elif float(state["block_used"]) >= float(state["block_fraction"]):
                allowed, reason = False, "block_consumed"
            if allowed and isinstance(state.get("in_flight"), dict):
                allowed, reason = False, "render_in_flight"
            if allowed:
                if state.get("block_start_remaining") is None:
                    state["block_start_remaining"] = snapshot.remaining
                state["in_flight"] = {
                    "pid": os.getpid(),
                    "started_monotonic": time.monotonic(),
                    "started_at": self._now().isoformat(),
                    "before_remaining": snapshot.remaining,
                    "window_reset_at": snapshot.window_id,
                }
            if snapshot.ok:
                state["last_usage"] = {**snapshot.as_dict(), "read_at": self._now().isoformat()}
            return {
                "allowed": allowed,
                "reason": reason,
                "snapshot": snapshot.as_dict(),
                "block_used": round(float(state["block_used"]), 6),
                "block_index": state["block_index"],
                "reset_at": state.get("window_reset_at"),
                "min_remaining": self.image.min_remaining,
                "orphan": orphan,
            }

    # ------------------------------------------------------------------ settle
    def finish(
        self,
        before: UsageSnapshot,
        after: UsageSnapshot | None,
        *,
        outcome: str,
        batch_id: str | None = None,
        path: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Accumulate the measured delta, pause on the checkpoint, and return the new budget state."""
        after = after if after is not None else self.read_usage()
        same_window = self._same_window(before, after)
        delta: float | None = None
        anomaly: str | None = None
        if not (before.ok and after.ok):
            anomaly = "unmeasured"
        elif not same_window:
            anomaly = "window_reset"
        else:
            raw_delta = float(before.remaining or 0.0) - float(after.remaining or 0.0)
            if raw_delta < -1e-9:
                anomaly = "negative_delta"
            else:
                delta = max(0.0, raw_delta)

        with self._locked_state() as (state, corrupted):
            if not corrupted:
                self._sync_window(state, after)
            state["in_flight"] = None
            state["totals"]["agy_images"] += 1
            state["day"]["agy_images"] += 1
            baseline = state.get("block_start_remaining")
            since_baseline: float | None = None
            if (
                after.ok
                and after.remaining is not None
                and isinstance(baseline, (int, float))
            ):
                since_baseline = max(0.0, float(baseline) - float(after.remaining))
            if delta is not None:
                state["totals"]["measured_renders"] += 1
                accumulated = float(state["block_used"]) + delta
                if since_baseline is not None:
                    accumulated = max(accumulated, since_baseline)
                state["block_used"] = round(accumulated, 6)
            else:
                state["unmeasured"] = True
            if delta is not None and delta <= 1e-9 and not since_baseline:
                state["zero_delta_streak"] = int(state.get("zero_delta_streak") or 0) + 1
            else:
                state["zero_delta_streak"] = 0
            if after.ok:
                state["last_usage"] = {**after.as_dict(), "read_at": self._now().isoformat()}

            reason: str | None = None
            if corrupted:
                reason = "corrupt"
            elif anomaly == "window_reset":
                reason = "window_reset"
            elif anomaly == "negative_delta":
                reason = "negative_delta"
            elif float(state["block_used"]) >= float(state["block_fraction"]):
                reason = "block_consumed"
            elif int(state.get("zero_delta_streak") or 0) >= ZERO_DELTA_LIMIT:
                reason = "degraded_measurement"
            elif state["unmeasured"]:
                reason = "degraded_measurement"
            if reason:
                state["paused"] = True
                state["paused_reason"] = reason
                state["paused_at"] = self._now().isoformat()

            result = {
                "paused": bool(state["paused"]),
                "paused_reason": state.get("paused_reason"),
                "block_used": round(float(state["block_used"]), 6),
                "block_used_pct": round(float(state["block_used"]) * 100, 2),
                "block_fraction": state["block_fraction"],
                "block_index": state["block_index"],
                "delta": None if delta is None else round(delta, 6),
                "delta_pct": None if delta is None else round(delta * 100, 3),
                "since_block_start": (
                    None if since_baseline is None else round(since_baseline, 6)
                ),
                "measured": delta is not None,
                "anomaly": anomaly,
                "totals": dict(state["totals"]),
            }

        self.record(
            "agy_render",
            {
                "outcome": outcome,
                "batch_id": batch_id,
                "path": path,
                "delta": result["delta"],
                "since_block_start": result["since_block_start"],
                "anomaly": anomaly,
                "block_used": result["block_used"],
                "paused": result["paused"],
                **(extra or {}),
            },
        )
        if result["paused"]:
            self.record("pause", {"reason": result["paused_reason"], "block_used": result["block_used"]})
            self._notify(result)
        return result

    def _notify(self, result: dict[str, Any]) -> None:
        if self._notify_runner is None:
            return
        payload = json.dumps(
            {
                "event": "image_budget_paused",
                "block_used_pct": result["block_used_pct"],
                "block_fraction": result["block_fraction"],
                "reason": result["paused_reason"],
                "totals": result["totals"],
                "resume_with": "gemini_offload_image_resume(confirm=true)",
            },
            ensure_ascii=False,
        )
        try:
            self._notify_runner(self.image.notify_cmd, payload)
        except Exception as exc:  # noqa: BLE001 - hook is best effort
            logger.warning("Image budget notify hook failed: %s", exc)

    # ------------------------------------------------------------------ resume
    def resume(self, confirm: bool) -> dict[str, Any]:
        """Release the next block; requires confirmation and a block that was actually used."""
        if not confirm:
            raise ValueError("resume requires confirm=True (the user must approve more image quota).")
        snapshot = self.read_usage()
        bucket_low = False
        not_consumed = False
        discarded = 0.0
        block_index = 1
        with self._locked_state() as (state, corrupted):
            if corrupted:
                state["paused"] = False
                state["paused_reason"] = None
                state["paused_at"] = None
                state["in_flight"] = None
                block_index = int(state["block_index"])
            else:
                self._sync_window(state, snapshot)
                discarded = float(state["block_used"])
                bucket_low = bool(
                    snapshot.ok
                    and snapshot.remaining is not None
                    and snapshot.remaining <= self.image.min_remaining
                )
                not_consumed = not (
                    bool(state["paused"]) or discarded >= float(state["block_fraction"])
                )
                if not bucket_low and not not_consumed:
                    state["block_used"] = 0.0
                    state["block_index"] = int(state["block_index"]) + 1
                    state["block_start_remaining"] = (
                        snapshot.remaining if snapshot.ok else None
                    )
                    state["zero_delta_streak"] = 0
                    state["paused"] = False
                    state["paused_at"] = None
                    state["paused_reason"] = None
                    state["unmeasured"] = False
                    state["in_flight"] = None
                    block_index = state["block_index"]
        if bucket_low or not_consumed:
            status = self.status(snapshot=snapshot)
            status["resumed"] = False
            status["message"] = (
                "Bucket abaixo do piso de segurança; aguarde o reset."
                if bucket_low
                else "Nenhum bloco de cota foi consumido; nada a retomar."
            )
            return status
        self.record(
            "resume",
            {
                "block_index": block_index,
                "block_used_discarded": round(discarded, 6),
                "bucket_remaining": snapshot.remaining,
            },
        )
        status = self.status(snapshot=snapshot)
        status["resumed"] = True
        status["resumed_block_index"] = block_index
        return status

    # ------------------------------------------------------------------ drafts
    def record_drafts(self, count: int, batch_id: str | None = None) -> dict[str, Any]:
        """Track drafts for visibility only: drafting never consumes the agy bucket."""
        with self._locked_state() as (state, corrupted):
            state["totals"]["drafts"] += int(count)
            state["day"]["drafts"] += int(count)
            today = dict(state["day"])
            totals = dict(state["totals"])
        self.record("draft_batch", {"batch_id": batch_id, "count": int(count)})
        return {"today": today, "totals": totals}

    def record_keep(self, batch_id: str | None, path: str) -> dict[str, Any]:
        """A kept draft costs nothing upstream, but it is worth auditing."""
        with self._locked_state() as (state, corrupted):
            state["totals"]["keeps"] += 1
            totals = dict(state["totals"])
        self.record("keep", {"batch_id": batch_id, "path": path})
        return {"totals": totals}
