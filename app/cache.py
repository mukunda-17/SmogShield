"""Tiny bounded TTL cache — keeps memory flat no matter how many locations are queried."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any


class TTLCache:
    """LRU cache whose entries also expire after `ttl_seconds`."""

    def __init__(
        self, max_items: int = 256, ttl_seconds: float = 900, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """Hold at most `max_items`; `clock` is injectable for tests."""
        self._data: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._max = max_items
        self._ttl = ttl_seconds
        self._clock = clock

    def get(self, key: Hashable) -> Any | None:  # noqa: ANN401 - generic value store
        """Return a fresh value or None (expired entries are evicted)."""
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if expires < self._clock():
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: Hashable, value: Any) -> None:  # noqa: ANN401 - generic value store
        """Store a value, evicting the least recently used entry when full."""
        self._data[key] = (self._clock() + self._ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        """Number of stored entries."""
        return len(self._data)
