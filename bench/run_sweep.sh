#!/usr/bin/env bash
# Cache sensitivity sweep.
#
# Hit rate is a property of the *workload*, not of the gateway, so quoting one
# number is close to meaningless. This sweeps the share of one-off prompts and
# reports hit rate and avoided spend at each point, which is the honest shape of
# the result.
#
#   ./bench/run_sweep.sh [DURATION] [CONCURRENCY]
set -euo pipefail
cd "$(dirname "$0")/.."

DURATION="${1:-20}"
CONCURRENCY="${2:-48}"
PORT="${PORT:-8081}"
OUT=bench/results/sweep
mkdir -p "$OUT"

export GATEWAY_MYSQL_ENABLED=false
export GATEWAY_MAX_CONCURRENT_UPSTREAM=128
export GATEWAY_QUEUE_MAX_DEPTH=512
export GATEWAY_LOG_LEVEL=WARNING

run_point() {
  local unique="$1" label="$2" extra="${3:-}"
  python3 -m uvicorn gateway.app:app --host 127.0.0.1 --port "$PORT" \
      --log-level warning --no-access-log &
  local pid=$!
  for _ in $(seq 1 50); do
    curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && break
    sleep 0.2
  done
  # shellcheck disable=SC2086
  python3 bench/loadgen.py --url "http://127.0.0.1:$PORT" --duration "$DURATION" \
    --concurrency "$CONCURRENCY" --unique-rate "$unique" --label "$label" \
    --json-out "$OUT/$(echo "$label" | tr -d '()' | tr ' .%' '___').json" $extra
  kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
}

run_point 1.0 "unique 100% (no reuse)"
run_point 0.8 "unique 80%"
run_point 0.5 "unique 50%"
run_point 0.2 "unique 20%"

python3 bench/sweep_report.py "$OUT"/*.json | tee "$OUT/summary.md"
