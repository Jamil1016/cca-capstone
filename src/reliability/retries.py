"""Reliability primitives: retry with backoff + jitter, a time budget, JSON trace logging.

Clock, sleep and randomness are injectable so tests run on a fake clock.
"""

from __future__ import annotations

import json
import random
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TextIO, TypeVar

T = TypeVar("T")


class BudgetExceeded(Exception):
    """The per-question time budget ran out."""


class TransientError(Exception):
    """Wrap an error with this to mark it retryable regardless of its type."""


@dataclass
class TimeBudget:
    seconds: float
    clock: Callable[[], float] = time.monotonic
    _start: float = field(init=False)

    def __post_init__(self) -> None:
        self._start = self.clock()

    def elapsed(self) -> float:
        return self.clock() - self._start

    def remaining(self) -> float:
        return max(0.0, self.seconds - self.elapsed())

    @property
    def expired(self) -> bool:
        return self.remaining() <= 0.0

    def check(self) -> None:
        if self.expired:
            raise BudgetExceeded(f"time budget of {self.seconds:.0f}s exhausted")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    jitter: float = 0.25  # +/- fraction of the computed delay

    def delay(self, attempt: int, rng: random.Random) -> float:
        """Delay before retry number `attempt` (1-based): base * 2^(attempt-1), capped, jittered."""
        raw: float = min(self.max_delay_s, self.base_delay_s * float(2 ** (attempt - 1)))
        return max(0.0, raw * (1 + rng.uniform(-self.jitter, self.jitter)))


def is_transient(exc: BaseException) -> bool:
    """True for errors worth retrying: rate limits, 5xx, timeouts, dropped connections."""
    if isinstance(exc, (TransientError, TimeoutError, ConnectionError)):
        return True
    try:
        import anthropic
    except ImportError:  # pragma: no cover - anthropic is a hard dependency
        return False
    if isinstance(exc, (anthropic.APIConnectionError, anthropic.RateLimitError)):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code >= 500 or exc.status_code in (408, 409)
    return False


def retry_call(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy | None = None,
    retryable: Callable[[BaseException], bool] = is_transient,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    budget: TimeBudget | None = None,
    on_retry: Callable[[int, float, BaseException], None] | None = None,
) -> T:
    """Call `fn`, retrying transient failures. Never sleeps past the time budget."""
    policy = policy or RetryPolicy()
    rng = rng or random.Random()
    attempt = 0
    while True:
        attempt += 1
        if budget is not None:
            budget.check()
        try:
            return fn()
        except Exception as exc:
            if attempt >= policy.max_attempts or not retryable(exc):
                raise
            delay = policy.delay(attempt, rng)
            if budget is not None and delay >= budget.remaining():
                raise BudgetExceeded("time budget exhausted while backing off") from exc
            if on_retry is not None:
                on_retry(attempt, delay, exc)
            sleep(delay)


class TraceLogger:
    """Structured JSON logging. Every event carries the trace id and a sequence number."""

    def __init__(
        self,
        trace_id: str | None = None,
        stream: TextIO | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:12]
        self.events: list[dict[str, Any]] = []
        self._stream = stream
        self._clock = clock

    def log(self, step: str, **fields: Any) -> dict[str, Any]:
        event: dict[str, Any] = {
            "ts": round(self._clock(), 3),
            "trace_id": self.trace_id,
            "seq": len(self.events) + 1,
            "step": step,
            **fields,
        }
        self.events.append(event)
        if self._stream is not None:
            self._stream.write(json.dumps(event, default=str) + "\n")
            self._stream.flush()
        return event

    def steps(self) -> list[str]:
        return [str(e["step"]) for e in self.events]


def stderr_logger(trace_id: str | None = None) -> TraceLogger:
    return TraceLogger(trace_id=trace_id, stream=sys.stderr)
