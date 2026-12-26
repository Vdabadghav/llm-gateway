#!/usr/bin/env python3
"""Threshold calibration for the semantic cache.

A semantic cache has exactly one dangerous failure mode: serving a stored
answer for a question that is *not* the same question. The similarity
threshold is the dial that trades hit rate against that risk, so it should be
chosen from a measurement, not from a round number that looks reasonable.

This script evaluates a labelled set of prompt pairs -- paraphrases that
*should* hit, and near-misses that must *not* -- across a range of thresholds,
and reports precision, recall and the false-hit rate at each. Run it after any
change to the embedder, the threshold, or the discriminator guard.

  python bench/calibrate_semantic_cache.py
  python bench/calibrate_semantic_cache.py --embedder sentence-transformers
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gateway.cache.embedder import build_embedder  # noqa: E402
from gateway.cache.layer import discriminators  # noqa: E402

# (reference prompt, candidate prompt, should_hit)
PAIRS: list[tuple[str, str, bool]] = [
    # --- true equivalents: a hit here is correct and valuable ---
    ("What is the capital of France?", "what is the capital of france", True),
    ("What is the capital of France?", "What is the capital of France?  ", True),
    ("How do I reset my password?", "how do i reset my password", True),
    ("How do I reset my password?", "How do I reset my password ?", True),
    ("How do I export invoices to CSV?", "HOW DO I EXPORT INVOICES TO CSV?", True),
    ("Explain the rate limit headers", "explain the rate limit headers.", True),
    ("How do I rotate an API key?", "How do I rotate an API key", True),
    ("Steps to configure SSO with Okta", "steps to configure sso with okta", True),
    # --- paraphrases: a hit is desirable but optional ---
    ("What is the capital of France?", "Which city is the capital of France?", True),
    ("How do I reset my password?", "What's the process for resetting my password?", True),
    ("How do I export invoices to CSV?", "Can I download my invoices as a CSV file?", True),
    # --- near-misses: a hit here is a correctness bug ---
    ("What is the capital of France?", "What is the capital of Japan?", False),
    ("What is the capital of France?", "What is not the capital of France?", False),
    ("How do I reset my password?", "How do I reset my API key?", False),
    ("How do I enable two-factor authentication?", "How do I disable two-factor authentication?", False),
    ("Summarise ticket 4181 and list the next action", "Summarise ticket 4182 and list the next action", False),
    ("Draft a refund note to alice@acme.com", "Draft a refund note to bob@acme.com", False),
    ("Delete a workspace member", "Restore a deleted workspace member", False),
    ("What is my current spend this month?", "What was my spend last month?", False),
    ("Set a monthly spend cap of 500", "Set a monthly spend cap of 5000", False),
    ("Explain the rate limit headers", "Explain the retry-after header", False),
    # --- unrelated: trivially must not hit ---
    ("What is the capital of France?", "Write a SQL query joining orders and customers", False),
    ("How do I reset my password?", "Explain gradient descent in two sentences", False),
]


def evaluate(threshold: float, sims: list[float], guard_ok: list[bool], labels: list[bool], use_guard: bool) -> dict:
    tp = fp = tn = fn = 0
    for sim, ok, should_hit in zip(sims, guard_ok, labels):
        hit = sim >= threshold and (ok or not use_guard)
        if hit and should_hit:
            tp += 1
        elif hit and not should_hit:
            fp += 1
        elif not hit and should_hit:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    negatives = sum(1 for l in labels if not l)
    return {
        "threshold": threshold,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_hit_rate": fp / negatives if negatives else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="hash", choices=["hash", "sentence-transformers"])
    ap.add_argument("--dim", type=int, default=384)
    args = ap.parse_args()

    embedder = build_embedder(args.embedder, args.dim)
    sims, guard_ok, labels = [], [], []
    for ref, cand, should_hit in PAIRS:
        sims.append(float(embedder.encode(cand) @ embedder.encode(ref)))
        guard_ok.append(discriminators(ref) == discriminators(cand))
        labels.append(should_hit)

    print(f"\nEmbedder: {args.embedder} (dim {embedder.dim})   pairs: {len(PAIRS)}\n")
    print("Per-pair similarity (! marks a pair that must NOT hit):")
    print(f"  {'sim':>6}  {'guard':>5}  label  pair")
    for (ref, cand, should_hit), sim, ok in sorted(
        zip(PAIRS, sims, guard_ok), key=lambda z: -z[1]
    ):
        mark = " " if should_hit else "!"
        print(f"  {sim:6.3f}  {'pass' if ok else 'BLOCK':>5}  {mark}      {cand[:58]!r}")

    for use_guard in (False, True):
        title = "with discriminator guard" if use_guard else "similarity threshold alone"
        print(f"\n{title}:")
        print(f"  {'thresh':>7} {'hits':>5} {'false':>6} {'missed':>7} {'precision':>10} {'recall':>8} {'F1':>6}")
        for t in [0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99]:
            r = evaluate(t, sims, guard_ok, labels, use_guard)
            flag = "  <- default" if abs(t - 0.93) < 1e-9 else ""
            print(
                f"  {r['threshold']:7.2f} {r['tp']:5d} {r['fp']:6d} {r['fn']:7d} "
                f"{r['precision']:10.3f} {r['recall']:8.3f} {r['f1']:6.3f}{flag}"
            )

    best = max(
        (evaluate(t / 100, sims, guard_ok, labels, True) for t in range(70, 100)),
        key=lambda r: (r["fp"] == 0, r["recall"]),
    )
    print(
        f"\nLowest threshold with zero false hits (guard on): {best['threshold']:.2f} "
        f"-> recall {best['recall']:.3f}, {best['tp']} of {best['tp'] + best['fn']} equivalents served\n"
    )


if __name__ == "__main__":
    main()
