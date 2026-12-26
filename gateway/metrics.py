"""Prometheus metrics plus an in-process latency reservoir.

Prometheus histograms are the export path for real monitoring. The reservoir
exists alongside them because the dashboard and the benchmark want exact
percentiles over a recent window, which bucketed histograms can only
approximate.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "gateway_requests_total", "Requests by outcome", ["tenant", "cache", "status"]
)
UPSTREAM_CALLS = Counter(
    "gateway_upstream_calls_total", "Upstream attempts", ["deployment", "outcome"]
)
TOKENS = Counter("gateway_tokens_total", "Tokens billed", ["tenant", "kind"])
COST_MICROS = Counter("gateway_cost_micros_total", "Cost in micro-dollars", ["tenant", "deployment"])
SAVED_MICROS = Counter(
    "gateway_cost_saved_micros_total", "Cost avoided by cache hits", ["tenant", "tier"]
)

LATENCY = Histogram(
    "gateway_request_latency_seconds",
    "End-to-end gateway latency",
    ["cache"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
UPSTREAM_LATENCY = Histogram(
    "gateway_upstream_latency_seconds",
    "Upstream call latency",
    ["deployment"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
QUEUE_WAIT = Histogram(
    "gateway_queue_wait_seconds",
    "Time spent waiting for an admission slot",
    buckets=(0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0),
)

IN_FLIGHT = Gauge("gateway_in_flight", "Upstream calls in flight")
QUEUE_DEPTH = Gauge("gateway_queue_depth", "Requests waiting for admission")
BREAKER_STATE = Gauge("gateway_breaker_state", "0 closed, 1 half-open, 2 open", ["deployment"])
SHED = Counter("gateway_shed_total", "Requests shed by admission control")
RATE_LIMITED = Counter("gateway_rate_limited_total", "Requests rejected", ["dimension"])


class LatencyReservoir:
    """Fixed-size ring of recent samples; exact percentiles on demand."""

    def __init__(self, capacity: int = 20_000) -> None:
        self._samples: deque[tuple[float, float]] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def observe(self, value_ms: float) -> None:
        with self._lock:
            self._samples.append((time.monotonic(), value_ms))

    def percentiles(self, window_s: float | None = None) -> dict[str, float]:
        cutoff = (time.monotonic() - window_s) if window_s else None
        with self._lock:
            values = sorted(v for ts, v in self._samples if cutoff is None or ts >= cutoff)
        if not values:
            return {"count": 0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}

        def pct(p: float) -> float:
            # Nearest-rank: no interpolation, so a reported p99 is a real
            # observed sample rather than a number nothing experienced.
            idx = min(len(values) - 1, max(0, int(round(p / 100 * len(values) + 0.5)) - 1))
            return values[idx]

        return {
            "count": len(values),
            "p50": round(pct(50), 2),
            "p90": round(pct(90), 2),
            "p95": round(pct(95), 2),
            "p99": round(pct(99), 2),
            "max": round(values[-1], 2),
            "mean": round(sum(values) / len(values), 2),
        }

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()


_BREAKER_CODE = {"closed": 0, "half_open": 1, "open": 2}


def publish_breaker_state(name: str, state: str) -> None:
    BREAKER_STATE.labels(deployment=name).set(_BREAKER_CODE.get(state, 0))
