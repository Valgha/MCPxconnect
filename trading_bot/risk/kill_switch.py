"""Kill switch: blocks all new entries while active.

File-based so it can be flipped from outside a running bot (CLI `kill`, MCP tool, or
just creating the file). Pass `path=None` for an in-memory switch (backtests).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


class KillSwitch:
    def __init__(self, path: Path | None = None):
        self.path = path
        self._memory_reason: str | None = None

    @property
    def active(self) -> bool:
        if self._memory_reason is not None:
            return True
        return self.path is not None and self.path.exists()

    @property
    def reason(self) -> str | None:
        if self._memory_reason is not None:
            return self._memory_reason
        if self.path is not None and self.path.exists():
            return self.path.read_text(encoding="utf-8").strip() or "activated"
        return None

    def activate(self, reason: str = "manual") -> None:
        text = f"{datetime.now().isoformat(timespec='seconds')} {reason}"
        if self.path is None:
            self._memory_reason = text
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(text, encoding="utf-8")
        log.warning("KILL SWITCH ACTIVATED: %s", reason)

    def deactivate(self) -> None:
        self._memory_reason = None
        if self.path is not None and self.path.exists():
            self.path.unlink()
        log.warning("Kill switch cleared")
