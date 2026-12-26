#!/usr/bin/env bash
# Narrated demo: break an upstream and watch failover and the breaker.
# Requires the gateway running on :8080 (make run).
set -euo pipefail
BASE="${BASE:-http://127.0.0.1:8080}"
KEY="${KEY:-demo-key-acme}"
# A per-run nonce, so a second run of this script exercises the upstream rather
# than being served from the first run's cache.
RUN="$(date +%s)-$$"

ask() {
  curl -s -D /tmp/h.$$ -o /dev/null -X POST "$BASE/v1/chat/completions" \
    -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
    -d "{\"model\":\"chat-default\",\"messages\":[{\"role\":\"user\",\"content\":\"run $RUN: $1\"}],\"cache\":false}"
  printf '  served by %-16s cache=%-8s attempts=%s degraded=%s\n' \
    "$(grep -i '^x-gateway-deployment' /tmp/h.$$ | tr -d '\r' | cut -d' ' -f2)" \
    "$(grep -i '^x-gateway-cache' /tmp/h.$$ | tr -d '\r' | cut -d' ' -f2)" \
    "$(grep -i '^x-gateway-attempts' /tmp/h.$$ | tr -d '\r' | cut -d' ' -f2)" \
    "$(grep -i '^x-gateway-degraded' /tmp/h.$$ | tr -d '\r' | cut -d' ' -f2 || echo false)"
  rm -f /tmp/h.$$
}

echo "1. Healthy: traffic goes to the policy's first choice."
for i in 1 2 3; do ask "healthy probe $i"; done

echo
echo "2. Breaking the primary upstream (100% failure rate)..."
curl -s -X POST "$BASE/admin/chaos?provider=mock-small&failure_rate=1.0" >/dev/null
for i in 1 2 3 4 5 6; do ask "degraded probe $i"; done

echo
echo "3. Breaker state:"
curl -s "$BASE/admin/stats" | python3 -c '
import json, sys
for b in json.load(sys.stdin)["breakers"]:
    print("   %-16s %-10s failures=%s retry_after=%ss"
          % (b["name"], b["state"], b["failures_in_window"], b["retry_after_s"]))
'

echo
echo "4. Repairing the upstream; the breaker half-opens and closes."
curl -s -X POST "$BASE/admin/chaos?provider=mock-small&failure_rate=0.0" >/dev/null
sleep 16
for i in 1 2 3; do ask "recovery probe $i"; done
curl -s "$BASE/admin/stats" | python3 -c '
import json, sys
for b in json.load(sys.stdin)["breakers"]:
    print("   %-16s %s" % (b["name"], b["state"]))
'
