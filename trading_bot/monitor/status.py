"""Live status snapshot (state/status.json) written by the running bot, read by the panel.

The file is replaced atomically (write temp file, then os.replace) so a reader never
sees a half-written file.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def write_json_atomic(path: Path, data: Any) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, default=str, indent=1), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:  # Windows: a reader has the file open; retry briefly
            time.sleep(0.02 * (attempt + 1))
    log.debug("Could not replace %s (file busy)", path)
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


def read_status(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class StatusWriter:
    """Writes `snapshot()` to `path` at most every `interval` seconds (or when forced)."""

    def __init__(self, path: Path, interval: float = 2.0, clock: Callable[[], float] = time.monotonic):
        self.path = Path(path)
        self.interval = interval
        self._clock = clock
        self._last: float | None = None

    def maybe_write(self, snapshot: Callable[[], dict], force: bool = False) -> bool:
        now = self._clock()
        if not force and self._last is not None and now - self._last < self.interval:
            return False
        self._last = now
        return write_json_atomic(self.path, snapshot())
