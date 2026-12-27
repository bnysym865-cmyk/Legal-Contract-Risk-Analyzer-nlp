"""Rate limiting and bounded 429 retries for synchronous Gemini requests."""

from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, TypeVar

Result = TypeVar("Result")

GEMINI_MIN_REQUEST_INTERVAL_SECONDS = 5.0
GEMINI_MAX_RETRIES = 3
GEMINI_INITIAL_BACKOFF_SECONDS = 5.0
GEMINI_MAX_BACKOFF_SECONDS = 30.0


class GeminiRequestGate:
    """Serialize Gemini calls, pace them, and retry only HTTP 429 failures."""

    def __init__(
        self,
        *,
        min_interval_seconds: float = GEMINI_MIN_REQUEST_INTERVAL_SECONDS,
        max_retries: int = GEMINI_MAX_RETRIES,
        initial_backoff_seconds: float = GEMINI_INITIAL_BACKOFF_SECONDS,
        max_backoff_seconds: float = GEMINI_MAX_BACKOFF_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative.")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if initial_backoff_seconds < 0 or max_backoff_seconds < 0:
            raise ValueError("Backoff intervals must be non-negative.")
        self._min_interval_seconds = min_interval_seconds
        self._max_retries = max_retries
        self._initial_backoff_seconds = initial_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._clock = clock
        self._sleep = sleep
        self._wall_clock = wall_clock
        self._lock = threading.Lock()
        self._last_completed_at: float | None = None

    def run(self, request: Callable[[], Result]) -> Result:
        """Run one request at a time, retrying 429s up to the configured limit."""
        with self._lock:
            for retry_index in range(self._max_retries + 1):
                self._wait_for_minimum_interval()
                try:
                    result = request()
                except Exception as error:
                    self._last_completed_at = self._clock()
                    if _http_status_code(error) != 429 or retry_index >= self._max_retries:
                        raise

                    exponential_delay = min(
                        self._initial_backoff_seconds * (2**retry_index),
                        self._max_backoff_seconds,
                    )
                    retry_after = _retry_after_seconds(error, self._wall_clock)
                    delay = max(
                        self._min_interval_seconds,
                        exponential_delay,
                        retry_after or 0.0,
                    )
                    self._sleep(delay)
                else:
                    self._last_completed_at = self._clock()
                    return result

        raise AssertionError("Gemini retry loop exited without a result or error.")

    def _wait_for_minimum_interval(self) -> None:
        if self._last_completed_at is None:
            return
        elapsed = self._clock() - self._last_completed_at
        remaining = self._min_interval_seconds - elapsed
        if remaining > 0:
            self._sleep(remaining)


def has_successful_gemini_result(result: Any) -> bool:
    """Return whether a stored per-clause result is complete and reusable."""
    return isinstance(result, dict) and "error" not in result


def analyze_pending_gemini_clauses(
    keyed_clauses: list[tuple[str, str]],
    results: dict[str, dict[str, Any]],
    analyze: Callable[[str], dict[str, Any]],
    on_progress: Callable[[float], Any] | None = None,
) -> int:
    """Keep successful results and run only missing or failed clause analyses."""
    preserved_results = 0
    total = len(keyed_clauses)
    for index, (key, text) in enumerate(keyed_clauses, start=1):
        if has_successful_gemini_result(results.get(key)):
            preserved_results += 1
        elif not text.strip():
            results[key] = {"error": "Clause is empty."}
        else:
            try:
                results[key] = analyze(text)
            except Exception as error:
                results[key] = {"error": str(error)}

        if on_progress is not None and total:
            on_progress(index / total)
    return preserved_results


def _http_status_code(error: Exception) -> int | None:
    response = getattr(error, "response", None)
    candidates = (
        getattr(error, "code", None),
        getattr(error, "status_code", None),
        getattr(response, "status_code", None),
    )
    for candidate in candidates:
        try:
            if candidate is not None:
                return int(candidate)
        except (TypeError, ValueError):
            continue
    return None


def _retry_after_seconds(
    error: Exception,
    wall_clock: Callable[[], datetime],
) -> float | None:
    delays: list[float] = []
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)

    retry_after = _get_header(headers, "retry-after")
    parsed = _parse_delay(retry_after, wall_clock())
    if parsed is not None:
        delays.append(parsed)

    retry_after_ms = _get_header(headers, "retry-after-ms")
    parsed_ms = _parse_delay(retry_after_ms, wall_clock())
    if parsed_ms is not None:
        delays.append(parsed_ms / 1000.0)

    parsed_attribute = _parse_delay(getattr(error, "retry_after", None), wall_clock())
    if parsed_attribute is not None:
        delays.append(parsed_attribute)

    delays.extend(_retry_info_delays(getattr(error, "details", None), wall_clock()))
    return max(delays) if delays else None


def _get_header(headers: Any, name: str) -> Any:
    if headers is None:
        return None
    try:
        value = headers.get(name)
        if value is not None:
            return value
    except AttributeError:
        pass
    try:
        for key, value in headers.items():
            if str(key).lower() == name.lower():
                return value
    except (AttributeError, TypeError, ValueError):
        pass
    return None


def _retry_info_delays(value: Any, now: datetime) -> list[float]:
    delays: list[float] = []
    if isinstance(value, dict):
        for key, child in value.items():
            normalized_key = str(key).replace("_", "").lower()
            if normalized_key in {"retrydelay", "retryafter"}:
                parsed = _parse_delay(child, now)
                if parsed is not None:
                    delays.append(parsed)
            delays.extend(_retry_info_delays(child, now))
    elif isinstance(value, (list, tuple)):
        for child in value:
            delays.extend(_retry_info_delays(child, now))
    return delays


def _parse_delay(value: Any, now: datetime) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, dict):
        try:
            seconds = float(value.get("seconds", 0))
            nanos = float(value.get("nanos", 0))
            return max(0.0, seconds + nanos / 1_000_000_000)
        except (TypeError, ValueError):
            return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))

    text = str(value).strip()
    duration_match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*s?", text, flags=re.IGNORECASE)
    if duration_match:
        return max(0.0, float(duration_match.group(1)))

    try:
        retry_at = parsedate_to_datetime(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    return max(0.0, (retry_at - now).total_seconds())


GEMINI_REQUEST_GATE = GeminiRequestGate()
