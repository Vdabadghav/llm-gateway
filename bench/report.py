#!/usr/bin/env python3
"""Turn two loadgen JSON reports into the markdown table README.md carries."""
from __future__ import annotations

import json
import sys


def load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def fmt(v, suffix: str = "") -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.1f}{suffix}"
    return f"{v:,}{suffix}"


def main() -> None:
    baseline, cached = load(sys.argv[1]), load(sys.argv[2])
    bl, cl = baseline["client_latency_ms"], cached["client_latency_ms"]
    bs, cs = baseline["server_latency_ms"], cached["server_latency_ms"]

    rows = [
        ("Throughput (req/s)", fmt(baseline["rps"]), fmt(cached["rps"])),
        ("Throughput (req/min)", fmt(baseline["rpm"]), fmt(cached["rpm"])),
        ("Requests completed", fmt(baseline["requests"]), fmt(cached["requests"])),
        ("Success rate", f"{baseline['success_rate'] * 100:.2f}%", f"{cached['success_rate'] * 100:.2f}%"),
        ("Client p50 (ms)", fmt(bl.get("p50")), fmt(cl.get("p50"))),
        ("Client p95 (ms)", fmt(bl.get("p95")), fmt(cl.get("p95"))),
        ("Client p99 (ms)", fmt(bl.get("p99")), fmt(cl.get("p99"))),
        ("Gateway p50 (ms)", fmt(bs.get("p50")), fmt(cs.get("p50"))),
        ("Gateway p95 (ms)", fmt(bs.get("p95")), fmt(cs.get("p95"))),
        ("Gateway p99 (ms)", fmt(bs.get("p99")), fmt(cs.get("p99"))),
        (
            "Cache hit rate",
            f"{(baseline.get('cache_hit_rate') or 0) * 100:.1f}%",
            f"{(cached.get('cache_hit_rate') or 0) * 100:.1f}%",
        ),
        ("  exact hits", fmt(baseline.get("cache_exact_hits")), fmt(cached.get("cache_exact_hits"))),
        ("  semantic hits", fmt(baseline.get("cache_semantic_hits")), fmt(cached.get("cache_semantic_hits"))),
        ("Upstream spend (USD)", f"${baseline['spend_micros'] / 1e6:.4f}", f"${cached['spend_micros'] / 1e6:.4f}"),
        ("Spend avoided", f"{baseline['cost_reduction_pct']:.1f}%", f"{cached['cost_reduction_pct']:.1f}%"),
        ("Requests shed", fmt((baseline.get("admission") or {}).get("shed_total")),
         fmt((cached.get("admission") or {}).get("shed_total"))),
    ]

    cfg = cached["config"]
    print("| Metric | Baseline (cache bypassed) | Cached (exact + semantic) |")
    print("|---|---:|---:|")
    for name, a, b in rows:
        print(f"| {name} | {a} | {b} |")
    print()
    print(
        f"Both runs: {cfg['duration']:.0f}s at concurrency {cfg['concurrency']}, "
        f"prompt pool {cfg['pool']}, Zipf {cfg['zipf']}, "
        f"paraphrase rate {cfg['paraphrase_rate']}, max_tokens {cfg['max_tokens']}."
    )


if __name__ == "__main__":
    main()
