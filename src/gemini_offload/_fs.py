"""Cross-platform file locking and atomic file writes."""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:  # pragma: no cover - POSIX hosts
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None

_INPROC_LOCKS_GUARD = threading.Lock()
_INPROC_LOCKS: dict[Path, threading.Lock] = {}


def _get_thread_lock(lock_path: Path) -> threading.Lock:
    resolved = lock_path.resolve()
    with _INPROC_LOCKS_GUARD:
        lock = _INPROC_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _INPROC_LOCKS[resolved] = lock
        return lock


@contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire both an in-process thread lock and an advisory OS file lock when supported."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    thread_lock = _get_thread_lock(lock_path)
    with thread_lock:
        if _fcntl is None:  # pragma: no cover
            yield
            return
        with open(lock_path, "a+", encoding="utf-8") as fh:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
            try:
                yield
            finally:
                _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)


def atomic_write_text(path: Path, content: str) -> int:
    """Write UTF-8 text atomically using a PID+thread-scoped temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)
    return path.stat().st_size


def atomic_write_json(path: Path, data: Any) -> int:
    """Serialize JSON (UTF-8, readable formatting) and write atomically."""
    return atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
