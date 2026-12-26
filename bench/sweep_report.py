#!/usr/bin/env python3
"""Render the cache sensitivity sweep as a markdown table."""
from __future__ import annotations

import json
import sys


def main() -> None:
    runs = []
    for path in sys.argv[1:]:
        with open(path) as fh:
            runs.append(json.load(fh))
    runs.sort(key=lambda r: -r["config"]["unique_rate"])

    print("| One-off prompts in traffic | Hit rate | Exact | Semantic | Upstream calls | Avoided spend | Throughput (req/s) | Gateway p95 (ms) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        srv = r.get("server_latency_ms", {}) or {}
        print(
            f"| {r['config']['unique_rate'] * 100:.0f}% "
            f"| {(r.get('cache_hit_rate') or 0) * 100:.1f}% "
            f"| {r.get('cache_exact_hits', 0):,} "
            f"| {r.get('cache_semantic_hits', 0):,} "
            f"| {r.get('cache_misses', 0):,} "
            f"| {r.get('cost_reduction_pct', 0):.1f}% "
            f"| {r['rps']:,.0f} "
            f"| {srv.get('p95', '-')} |"
        )
    cfg = runs[0]["config"]
    print()
    print(
        f"Each point: {cfg['duration']:.0f}s at concurrency {cfg['concurrency']}, "
        f"prompt pool {cfg['pool']}, Zipf {cfg['zipf']}, paraphrase rate "
        f"{cfg['paraphrase_rate']}. Only the one-off share varies."
    )


if __name__ == "__main__":
    main()
