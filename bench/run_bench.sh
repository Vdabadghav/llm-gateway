#!/usr/bin/env bash
# Reproduce the numbers in README.md.
#
#   ./bench/run_bench.sh [DURATION] [CONCURRENCY]
#
# Runs two measurements against the same build: a cache-bypassed baseline and a
# cached run, so the cache's effect is a difference between two measurements
# rather than a claim.
set -euo pipefail
cd "$(dirname "$0")/.."

DURATION="${1:-20}"
CONCURRENCY="${2:-48}"
PORT="${PORT:-8080}"
OUT=bench/results
mkdir -p "$OUT"

export GATEWAY_MYSQL_ENABLED=false
export GATEWAY_CACHE_BACKEND=memory
export GATEWAY_RATELIMIT_BACKEND=memory
export GATEWAY_MAX_CONCURRENT_UPSTREAM=128
export GATEWAY_QUEUE_MAX_DEPTH=512
export GATEWAY_LOG_LEVEL=WARNING

start_server() {
  python3 -m uvicorn gateway.app:app --host 127.0.0.1 --port "$PORT" \
      --log-level warning --no-access-log &
  SERVER_PID=$!
  for _ in $(seq 1 50); do
    curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && return 0
    sleep 0.2
  done
  echo "server failed to start" >&2; exit 1
}
stop_server() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap stop_server EXIT

echo "### baseline: cache bypassed"
start_server
python3 bench/loadgen.py --url "http://127.0.0.1:$PORT" --duration "$DURATION" \
  --concurrency "$CONCURRENCY" --unique-rate 0.50 --no-cache --label "baseline (cache bypassed)" \
  --json-out "$OUT/baseline.json"
stop_server

echo "### cached: exact + semantic tiers enabled"
start_server
python3 bench/loadgen.py --url "http://127.0.0.1:$PORT" --duration "$DURATION" \
  --concurrency "$CONCURRENCY" --unique-rate 0.50 --label "cached (exact + semantic)" \
  --json-out "$OUT/cached.json"
stop_server

python3 bench/report.py "$OUT/baseline.json" "$OUT/cached.json" | tee "$OUT/summary.md"
