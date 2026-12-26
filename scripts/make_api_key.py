#!/usr/bin/env python3
"""Mint an API key and print the SQL to insert it.

The raw key is shown exactly once, here, and never stored: the database only
ever sees the SHA-256 hash. `key_prefix` is kept so an operator can identify a
key in the dashboard without the stored value being usable.

  python scripts/make_api_key.py --tenant acme --label "prod backend" --rpm 6000
"""
from __future__ import annotations

import argparse
import hashlib
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenant", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--rpm", type=int, default=600)
    ap.add_argument("--tpm", type=int, default=120_000)
    ap.add_argument("--monthly-budget-usd", type=float, default=0.0)
    args = ap.parse_args()

    raw = f"gw_{secrets.token_urlsafe(32)}"
    key_hash = hashlib.sha256(raw.encode()).hexdigest()
    key_id = f"key_{secrets.token_hex(8)}"
    budget_micros = int(args.monthly_budget_usd * 1_000_000)

    print("\n  Give this to the client. It is not recoverable:\n")
    print(f"    {raw}\n")
    print("  Then run:\n")
    print(
        "    INSERT INTO api_keys\n"
        "      (id, tenant_id, key_hash, key_prefix, label, rpm, tpm, monthly_budget_micros)\n"
        f"    VALUES ('{key_id}', '{args.tenant}', '{key_hash}',\n"
        f"            '{raw[:11]}', {args.label!r}, {args.rpm}, {args.tpm}, {budget_micros});\n"
    )


if __name__ == "__main__":
    main()
