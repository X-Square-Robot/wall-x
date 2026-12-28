"""Process-local, pickle-safe, byte-bounded LRU memo for read-only metadata."""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any, Callable, Dict, Generic, Hashable, Optional, Tuple, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


def estimate_json_bytes(value: Any) -> int:
    """Return a fast, conservative byte-size estimate for decoded JSON values."""
    if value is None or isinstance(value, (bool, int, float)):
        return 32
    if isinstance(value, (str, bytes)):
        return 64 + len(value)
    if isinstance(value, (list, tuple)):
        return 64 + sum(estimate_json_bytes(item) for item in value)
    if isinstance(value, dict):
        total = 96
        for k, v in value.items():
            total += estimate_json_bytes(k) + estimate_json_bytes(v)
        return total
    return 128


class WorkerLRUMemo(Generic[K, V]):
    """PID-isolated LRU cache bounded by both entry count and estimated bytes.

    Across ``fork`` or ``pickle`` (DataLoader worker spawn), cached entries are
    automatically cleared so multi-megabyte dictionaries are never serialized
    over IPC pipes or shared mutably across worker processes.
    """

    def __init__(
        self,
        *,
        max_items: Optional[int] = 256,
        max_bytes: Optional[int] = 64 * 1024 * 1024,
        max_item_bytes: Optional[int] = 16 * 1024 * 1024,
    ) -> None:
        self.max_items = None if max_items is None else int(max_items)
        self.max_bytes = None if max_bytes is None else int(max_bytes)
        self.max_item_bytes = None if max_item_bytes is None else int(max_item_bytes)
        self._pid: Optional[int] = None
        self._items: OrderedDict[K, Tuple[V, int]] = OrderedDict()
        self._bytes: int = 0

    def __getstate__(self) -> Dict[str, Any]:
        return {
            "max_items": self.max_items,
            "max_bytes": self.max_bytes,
            "max_item_bytes": self.max_item_bytes,
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__init__(
            max_items=state.get("max_items"),
            max_bytes=state.get("max_bytes"),
            max_item_bytes=state.get("max_item_bytes"),
        )

    def _ensure_pid(self) -> None:
        pid = os.getpid()
        if self._pid != pid:
            self._pid = pid
            self._items.clear()
            self._bytes = 0

    @property
    def current_bytes(self) -> int:
        self._ensure_pid()
        return self._bytes

    def __len__(self) -> int:
        self._ensure_pid()
        return len(self._items)

    def clear(self) -> None:
        self._pid = os.getpid()
        self._items.clear()
        self._bytes = 0

    def get_or_load(
        self,
        key: K,
        loader: Callable[[], V],
        measure: Callable[[V], int] = estimate_json_bytes,
    ) -> V:
        """Return cached value for ``key`` or compute via ``loader``."""
        self._ensure_pid()
        if self.max_items == 0 or self.max_bytes == 0:
            return loader()
        if key in self._items:
            val, cost = self._items.pop(key)
            self._items[key] = (val, cost)
            return val
        val = loader()
        cost = max(0, int(measure(val)))
        if self.max_item_bytes is not None and cost > self.max_item_bytes:
            return val
        if self.max_bytes is not None and cost > self.max_bytes:
            return val
        self._items[key] = (val, cost)
        self._bytes += cost
        self._evict()
        return val

    def put(
        self,
        key: K,
        value: V,
        measure: Callable[[V], int] = estimate_json_bytes,
    ) -> None:
        self._ensure_pid()
        if self.max_items == 0 or self.max_bytes == 0:
            return
        if key in self._items:
            _, old_cost = self._items.pop(key)
            self._bytes -= old_cost
        cost = max(0, int(measure(value)))
        if self.max_item_bytes is not None and cost > self.max_item_bytes:
            return
        if self.max_bytes is not None and cost > self.max_bytes:
            return
        self._items[key] = (value, cost)
        self._bytes += cost
        self._evict()

    def get(self, key: K, default: Any = None) -> Any:
        self._ensure_pid()
        if key not in self._items:
            return default
        val, cost = self._items.pop(key)
        self._items[key] = (val, cost)
        return val

    def _evict(self) -> None:
        while self._items and (
            (self.max_items is not None and len(self._items) > self.max_items)
            or (self.max_bytes is not None and self._bytes > self.max_bytes)
        ):
            _, (_, old_cost) = self._items.popitem(last=False)
            self._bytes -= old_cost


__all__ = ["WorkerLRUMemo", "estimate_json_bytes"]
