"""Safety layer: kill switches, run cancellation, emergency guardrail and rate limiting."""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable

EMERGENCY_PATTERN = re.compile(
    r"\b(can'?t breathe|cannot breathe|unable to breathe|chest pain|choking|turning blue|blue lips|"
    r"unconscious|fainted|collapsed|seizure|heart attack|stroke|severe asthma attack|"
    r"सांस नहीं|साँस नहीं|सीने में दर्द|बेहोश)",
    re.IGNORECASE,
)

EMERGENCY_MESSAGE = (
    "This sounds like a medical emergency. Stop reading and call your local emergency number now "
    "(India: 112 / ambulance 108, US: 911, EU/UK: 112/999). Move the person to clean indoor air, keep them "
    "upright, and use their prescribed reliever inhaler if they have one. SmogShield has paused planning."
)


def detect_emergency(text: str) -> bool:
    return bool(text) and EMERGENCY_PATTERN.search(text) is not None


class KillSwitch:
    """Global agent on/off. Thread-safe; flipped by env at boot or an authenticated admin call."""

    def __init__(self, enabled: bool = True):
        self._enabled = enabled
        self._lock = threading.Lock()
        self.reason = "" if enabled else "Disabled by configuration"

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set(self, enabled: bool, reason: str = "") -> None:
        with self._lock:
            self._enabled = enabled
            self.reason = "" if enabled else (reason or "Disabled by operator")


class RunRegistry:
    """Tracks in-flight runs so a user can cancel (STOP) their own run. Bounded memory."""

    def __init__(self, max_runs: int = 1000):
        self._cancelled: OrderedDict[str, float] = OrderedDict()
        self._max = max_runs
        self._lock = threading.Lock()

    def cancel(self, run_id: str) -> None:
        with self._lock:
            self._cancelled[run_id] = time.monotonic()
            while len(self._cancelled) > self._max:
                self._cancelled.popitem(last=False)

    def is_cancelled(self, run_id: str) -> bool:
        return run_id in self._cancelled

    def clear(self, run_id: str) -> None:
        with self._lock:
            self._cancelled.pop(run_id, None)


class RateLimiter:
    """Sliding-window limiter per client key with a bounded number of tracked clients."""

    def __init__(self, limit: int, window_seconds: float = 60, max_clients: int = 10_000,
                 clock: Callable[[], float] = time.monotonic):
        self._limit = limit
        self._window = window_seconds
        self._max_clients = max_clients
        self._clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = deque()
                self._hits[key] = hits
                if len(self._hits) > self._max_clients:
                    self._hits.popitem(last=False)
            self._hits.move_to_end(key)
            while hits and now - hits[0] > self._window:
                hits.popleft()
            if len(hits) >= self._limit:
                return False
            hits.append(now)
            return True
