"""Simple file-based TTL cache.

The FPL API is undocumented and has no published rate limits, so we cache
slow-changing endpoints (bootstrap-static, fixtures) locally instead of
hitting the API on every tool call.
"""

import json
import time
from pathlib import Path

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "fpl-assistant"


class FileCache:
    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get_or_fetch(self, key: str, fetch_fn, ttl_seconds: int):
        path = self._path(key)
        if path.exists():
            try:
                entry = json.loads(path.read_text())
            except (json.JSONDecodeError, KeyError):
                entry = None
            if entry is not None and time.time() - entry["cached_at"] < ttl_seconds:
                return entry["data"]

        data = fetch_fn()
        path.write_text(json.dumps({"cached_at": time.time(), "data": data}))
        return data
