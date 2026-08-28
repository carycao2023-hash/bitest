"""限流：令牌桶（web 入口防滥用，§4.2 闸门 4 的外围保护）。"""
from __future__ import annotations

import threading
import time


class TokenBucketLimiter:
    def __init__(self, capacity: int = 20, refill_per_sec: float = 2.0):
        self.capacity = capacity
        self.refill = refill_per_sec
        self._buckets: dict[str, list] = {}   # key -> [tokens, last_ts]
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = now if now is not None else time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill)
            if tokens >= 1.0:
                self._buckets[key] = [tokens - 1.0, now]
                return True
            self._buckets[key] = [tokens, now]
            return False
