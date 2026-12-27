from __future__ import annotations

from typing import Any

import httpx

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def retry_after_seconds(response: httpx.Response, default: float, cap: float) -> float:
    raw: Any = None
    try:
        data = response.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        params = data.get("parameters")
        if isinstance(params, dict):
            raw = params.get("retry_after")
    if raw is None:
        raw = response.headers.get("Retry-After")
    try:
        delay = float(raw)
    except (TypeError, ValueError):
        delay = default
    return max(0.0, min(delay, cap))


def retry_delay_for(response: httpx.Response, default: float, cap: float) -> float:
    if response.status_code == 429:
        return retry_after_seconds(response, default=default, cap=cap)
    return default
