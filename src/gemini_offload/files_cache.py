"""Per-key Gemini Files API upload cache (46h TTL) with inline fast-path for small images."""
from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from google.genai import errors, types

from ._fs import atomic_write_json, file_lock

logger = logging.getLogger("gemini_offload.files_cache")

INLINE_IMAGE_MAX_BYTES = 4 * 1024 * 1024
FILE_TTL_SEC = 46 * 3600
SAFETY_MARGIN_SEC = 300


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def guess_mime_type(file_path: Path, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return "application/pdf"
    if ext == ".png":
        return "image/png"
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(str(file_path))
    return guessed or "application/octet-stream"


class FilesCache:
    """Manage persistent Gemini Files API references keyed by (key_id, sha256)."""

    def __init__(
        self,
        cache_path: Path,
        sleep_fn: Callable[[float], None] | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.cache_path.with_suffix(".lock")
        self._sleep_fn = sleep_fn or time.sleep
        self._time_fn = time_fn or time.time

    @contextmanager
    def _locked(self, write: bool = True) -> Iterator[dict[str, Any]]:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self._lock_path):
            data: dict[str, Any] = {}
            if self.cache_path.is_file():
                try:
                    loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except (json.JSONDecodeError, OSError):
                    data = {}
            yield data
            if write:
                atomic_write_json(self.cache_path, data)

    def get_or_upload(
        self,
        client: Any,
        key_id: str,
        file_path: str | Path,
        mime_type: str | None = None,
        max_upload_retries: int = 4,
    ) -> types.Part:
        """Return inline Part for compact images (or Vertex Express) or cached Files API URI Part."""
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        resolved_mime = guess_mime_type(path, mime_type)
        size = path.stat().st_size

        is_vertex = bool(getattr(getattr(client, "_api_client", None), "vertexai", False))
        if is_vertex:
            if size > 18 * 1024 * 1024:
                logger.warning(
                    "File %s is %.1f MB (near/above ~20 MB inline limit on Vertex Express).",
                    path.name,
                    size / (1024 * 1024),
                )
            return types.Part.from_bytes(data=path.read_bytes(), mime_type=resolved_mime)

        if resolved_mime.startswith("image/") and size <= INLINE_IMAGE_MAX_BYTES:
            return types.Part.from_bytes(data=path.read_bytes(), mime_type=resolved_mime)

        digest = compute_sha256(path)
        cache_key = f"{key_id}:{digest}"
        now_ts = self._time_fn()

        with self._locked(write=False) as cache:
            entry = cache.get(cache_key)
            if isinstance(entry, dict) and float(entry.get("expires_at", 0.0)) > now_ts + SAFETY_MARGIN_SEC:
                return types.Part.from_uri(
                    file_uri=entry["uri"],
                    mime_type=entry.get("mime_type") or resolved_mime,
                )

        file_ref = self._upload_with_retry(
            client=client,
            path=path,
            mime_type=resolved_mime,
            max_retries=max_upload_retries,
        )
        uploaded_at = self._time_fn()
        entry = {
            "key_id": key_id,
            "sha256": digest,
            "filename": path.name,
            "name": getattr(file_ref, "name", ""),
            "uri": getattr(file_ref, "uri", ""),
            "mime_type": getattr(file_ref, "mime_type", None) or resolved_mime,
            "uploaded_at": uploaded_at,
            "expires_at": uploaded_at + FILE_TTL_SEC,
        }
        with self._locked(write=True) as cache:
            cache[cache_key] = entry

        return types.Part.from_uri(file_uri=entry["uri"], mime_type=entry["mime_type"])

    def _upload_with_retry(
        self,
        client: Any,
        path: Path,
        mime_type: str,
        max_retries: int,
    ) -> Any:
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                file_ref = client.files.upload(file=str(path), config={"mime_type": mime_type})
                file_ref = self._wait_until_active(client, file_ref)
                return file_ref
            except errors.APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                if code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    delay = min(30.0, 2.0 ** (attempt + 1)) + random.uniform(0.1, 0.7)
                    logger.warning(
                        "Error %s uploading %s (attempt %d/%d); sleeping %.1fs",
                        code,
                        path.name,
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    self._sleep_fn(delay)
                    continue
                raise
            except (TimeoutError, ConnectionError, OSError) as exc:
                last_exc = exc
                if attempt < max_retries - 1:
                    delay = min(20.0, 2.0 ** (attempt + 1))
                    logger.warning("Network error uploading %s (%s); sleeping %.1fs", path.name, exc, delay)
                    self._sleep_fn(delay)
                    continue
                raise
        if last_exc:
            raise last_exc
        raise RuntimeError(f"Unknown failure uploading {path}")

    def _wait_until_active(self, client: Any, file_ref: Any, timeout_sec: float = 180.0) -> Any:
        deadline = self._time_fn() + timeout_sec
        while True:
            state = getattr(file_ref, "state", None)
            state_name = getattr(state, "name", str(state or "")).upper()
            if state_name in {"", "ACTIVE", "FILESTATE.ACTIVE"}:
                return file_ref
            if state_name in {"FAILED", "FILESTATE.FAILED"}:
                raise RuntimeError(f"Files API processing failed for {getattr(file_ref, 'name', '')}")
            if self._time_fn() >= deadline:
                raise TimeoutError(f"Timed out waiting for ACTIVE state: {getattr(file_ref, 'name', '')}")
            self._sleep_fn(2.0)
            file_ref = client.files.get(name=file_ref.name)

    def evict(self, key_id: str, file_path: str | Path) -> bool:
        """Remove a specific file cache entry for key_id."""
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            return False
        digest = compute_sha256(path)
        cache_key = f"{key_id}:{digest}"
        removed = False
        with self._locked(write=True) as cache:
            if cache_key in cache:
                del cache[cache_key]
                removed = True
        return removed

    def evict_key(self, key_id: str) -> int:
        """Remove all cached file entries owned by key_id."""
        prefix = f"{key_id}:"
        count = 0
        with self._locked(write=True) as cache:
            to_delete = [k for k in cache if k.startswith(prefix)]
            for k in to_delete:
                del cache[k]
                count += 1
        return count
