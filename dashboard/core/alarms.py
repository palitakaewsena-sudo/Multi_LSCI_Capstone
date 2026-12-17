"""IEC 60601-1-8 & ANSI/ISA-18.2 3-Tier Alarm Manager and Audit Event Log."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from typing import Optional


class AlarmPriority(IntEnum):
    NONE = 0
    LOW = 1       # Cyan steady — Awareness / Advisory
    MEDIUM = 2    # Amber/Yellow — Prompt action / Warning
    HIGH = 3      # Red — Immediate action / Fault


PRIORITY_GLYPH = {
    AlarmPriority.NONE: "✓",
    AlarmPriority.LOW: "i",
    AlarmPriority.MEDIUM: "▲",
    AlarmPriority.HIGH: "■",
}

PRIORITY_TAG = {
    AlarmPriority.NONE: "NORMAL",
    AlarmPriority.LOW: "LOW / ADVISORY",
    AlarmPriority.MEDIUM: "MED / WARNING",
    AlarmPriority.HIGH: "HIGH / ALARM",
}


@dataclass
class AlarmItem:
    code: str
    priority: AlarmPriority
    message: str
    timestamp: str
    acknowledged: bool = False


class AlarmManager:
    """Maintains active clinical/technical alarms sorted by IEC 60601-1-8 priority."""

    def __init__(self, max_log: int = 200):
        self._active: dict[str, AlarmItem] = {}
        self._event_log: list[str] = []
        self._max_log = max_log

    def _log(self, entry: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self._event_log.append(f"[{stamp}] {entry}")
        if len(self._event_log) > self._max_log:
            self._event_log = self._event_log[-self._max_log :]

    def set_condition(
        self,
        code: str,
        active: bool,
        priority: AlarmPriority = AlarmPriority.MEDIUM,
        message: str = "",
    ) -> bool:
        """Activate or clear a named alarm condition. Returns True if state changed."""
        if active:
            existing = self._active.get(code)
            if existing is not None and existing.priority == priority and existing.message == message:
                return False
            stamp = datetime.now().strftime("%H:%M:%S")
            self._active[code] = AlarmItem(
                code=code,
                priority=priority,
                message=message,
                timestamp=stamp,
                acknowledged=False,
            )
            self._log(f"RAISE [{PRIORITY_TAG[priority]}] {code}: {message}")
            return True
        else:
            if code in self._active:
                del self._active[code]
                self._log(f"CLEAR {code}")
                return True
            return False

    def acknowledge_all(self) -> int:
        """Acknowledge all currently active alarms (stops flashing, retains active status)."""
        count = 0
        for item in self._active.values():
            if not item.acknowledged:
                item.acknowledged = True
                count += 1
        if count > 0:
            self._log(f"ACK acknowledged {count} active alarm(s)")
        return count

    def active_alarms(self) -> list[AlarmItem]:
        """Return active alarms sorted highest priority first, then unacknowledged first."""
        return sorted(
            self._active.values(),
            key=lambda a: (int(a.priority), not a.acknowledged, a.timestamp),
            reverse=True,
        )

    def highest_active(self) -> Optional[AlarmItem]:
        items = self.active_alarms()
        return items[0] if items else None

    def event_log(self) -> list[str]:
        return list(self._event_log)
