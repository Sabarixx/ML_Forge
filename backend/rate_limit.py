"""Lightweight thread-safe sliding-window rate limiter for FastAPI routes."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from config import settings


class SlidingWindowLimiter:
    """Tracks per-key request timestamps within a moving time window."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, max_requests: int, window_seconds: int) -> int | None:
        """Record a hit or return retry-after seconds if the limit is exceeded."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            queue = self._buckets[key]
            while queue and queue[0] <= cutoff:
                queue.popleft()
            if len(queue) >= max_requests:
                retry_after = max(1, int(queue[0] + window_seconds - now) + 1)
                return retry_after
            queue.append(now)
        return None

    def reset(self) -> None:
        """Clear all rate-limit counters (useful in test isolation)."""
        with self._lock:
            self._buckets.clear()


limiter = SlidingWindowLimiter()


def _client_ip(request: Request) -> str:
    """Resolve best-effort client IP behind reverse proxies such as Render."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit(bucket: str, max_requests: int, window_seconds: int):
    """Return a FastAPI dependency enforcing per-IP request limits."""

    def _dependency(request: Request) -> None:
        if not settings.RATE_LIMIT_ENABLED:
            return
        key = f"{bucket}:{_client_ip(request)}"
        retry_after = limiter.check(key, max_requests, window_seconds)
        if retry_after is not None:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests. Please wait before retrying.",
                headers={"Retry-After": str(retry_after)},
            )

    return _dependency
