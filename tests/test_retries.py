"""Retry/backoff, time budget and trace logging, all on a fake clock."""

from __future__ import annotations

import io
import json
import random

import pytest

from src.reliability.retries import (
    BudgetExceeded,
    RetryPolicy,
    TimeBudget,
    TraceLogger,
    TransientError,
    is_transient,
    retry_call,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Flaky:
    def __init__(self, failures: int, error: Exception | None = None) -> None:
        self.failures = failures
        self.calls = 0
        self.error = error or TransientError("503")

    def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return "ok"


def test_succeeds_after_transient_failures_with_exponential_backoff() -> None:
    clock, fn = FakeClock(), Flaky(3)
    policy = RetryPolicy(max_attempts=5, base_delay_s=1.0, max_delay_s=60.0, jitter=0.0)
    assert retry_call(fn, policy=policy, sleep=clock.sleep) == "ok"
    assert fn.calls == 4
    assert clock.sleeps == [1.0, 2.0, 4.0]


def test_delay_is_capped() -> None:
    clock, fn = FakeClock(), Flaky(5)
    policy = RetryPolicy(max_attempts=6, base_delay_s=1.0, max_delay_s=3.0, jitter=0.0)
    retry_call(fn, policy=policy, sleep=clock.sleep)
    assert clock.sleeps == [1.0, 2.0, 3.0, 3.0, 3.0]


def test_jitter_stays_within_bounds_and_is_seedable() -> None:
    policy = RetryPolicy(base_delay_s=2.0, max_delay_s=100.0, jitter=0.25)
    delays = [policy.delay(2, random.Random(seed)) for seed in range(200)]
    assert all(3.0 <= d <= 5.0 for d in delays)  # 4s +/- 25%
    assert len(set(delays)) > 50  # actually jittered
    assert policy.delay(2, random.Random(7)) == policy.delay(2, random.Random(7))


def test_gives_up_after_max_attempts_and_reraises_the_last_error() -> None:
    clock, fn = FakeClock(), Flaky(10)
    with pytest.raises(TransientError):
        retry_call(fn, policy=RetryPolicy(max_attempts=3, jitter=0.0), sleep=clock.sleep)
    assert fn.calls == 3
    assert len(clock.sleeps) == 2


def test_non_transient_errors_are_not_retried() -> None:
    clock, fn = FakeClock(), Flaky(1, ValueError("bad request"))
    with pytest.raises(ValueError, match="bad request"):
        retry_call(fn, sleep=clock.sleep)
    assert fn.calls == 1 and clock.sleeps == []


def test_on_retry_callback_sees_attempt_delay_and_error() -> None:
    clock, fn, seen = FakeClock(), Flaky(2), []
    retry_call(
        fn,
        policy=RetryPolicy(jitter=0.0, base_delay_s=0.5),
        sleep=clock.sleep,
        on_retry=lambda attempt, delay, exc: seen.append((attempt, delay, type(exc).__name__)),
    )
    assert seen == [(1, 0.5, "TransientError"), (2, 1.0, "TransientError")]


def test_never_sleeps_past_the_time_budget() -> None:
    clock, fn = FakeClock(), Flaky(10)
    budget = TimeBudget(5.0, clock=clock)
    policy = RetryPolicy(max_attempts=10, base_delay_s=2.0, max_delay_s=60.0, jitter=0.0)
    with pytest.raises(BudgetExceeded):
        retry_call(fn, policy=policy, sleep=clock.sleep, budget=budget)
    assert clock.sleeps == [2.0]  # the next delay (4s) would overrun the remaining 3s
    assert clock.now <= 5.0


def test_expired_budget_stops_before_calling() -> None:
    clock, fn = FakeClock(), Flaky(0)
    budget = TimeBudget(1.0, clock=clock)
    clock.now = 2.0
    with pytest.raises(BudgetExceeded):
        retry_call(fn, budget=budget, sleep=clock.sleep)
    assert fn.calls == 0


def test_time_budget_arithmetic() -> None:
    clock = FakeClock()
    budget = TimeBudget(10.0, clock=clock)
    clock.now = 4.0
    assert budget.elapsed() == 4.0 and budget.remaining() == 6.0 and not budget.expired
    budget.check()
    clock.now = 11.0
    assert budget.remaining() == 0.0 and budget.expired


def test_is_transient_classification() -> None:
    assert is_transient(TransientError("x"))
    assert is_transient(TimeoutError())
    assert is_transient(ConnectionResetError())
    assert not is_transient(ValueError("x"))
    assert not is_transient(KeyError("x"))


def test_trace_logger_writes_json_lines_with_trace_id_and_sequence() -> None:
    stream = io.StringIO()
    log = TraceLogger(trace_id="abc123", stream=stream, clock=lambda: 1700000000.0)
    log.log("plan", steps=["a", "b"])
    log.log("tool_call", tool="run_report_query", payload={1, 2})  # non-JSON value
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [entry["seq"] for entry in lines] == [1, 2]
    assert {entry["trace_id"] for entry in lines} == {"abc123"}
    assert lines[0] == {
        "ts": 1700000000.0,
        "trace_id": "abc123",
        "seq": 1,
        "step": "plan",
        "steps": ["a", "b"],
    }
    assert log.steps() == ["plan", "tool_call"]


def test_trace_ids_are_unique_by_default() -> None:
    assert TraceLogger().trace_id != TraceLogger().trace_id
