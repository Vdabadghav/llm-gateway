-- Queries worth having ready when something goes wrong or someone asks where
-- the money went. Each one is answerable from an index, not a full scan.
USE llm_gateway;

-- 1. Cache effectiveness and money avoided, per tenant, last 7 days.
SELECT
  tenant_id,
  SUM(requests)                                        AS requests,
  SUM(cache_hits)                                      AS cache_hits,
  ROUND(SUM(cache_hits) / NULLIF(SUM(requests), 0), 4) AS hit_rate,
  ROUND(SUM(cost_micros)  / 1e6, 2)                    AS spent_usd,
  ROUND(SUM(saved_micros) / 1e6, 2)                    AS avoided_usd,
  ROUND(SUM(saved_micros) / NULLIF(SUM(cost_micros) + SUM(saved_micros), 0), 4)
                                                       AS pct_of_spend_avoided
FROM usage_hourly
WHERE hour_bucket >= NOW() - INTERVAL 7 DAY
GROUP BY tenant_id
ORDER BY spent_usd DESC;

-- 2. Latency percentiles per deployment (MySQL 8 window functions; no
--    PERCENTILE_CONT in MySQL, so we rank and pick).
WITH ranked AS (
  SELECT
    deployment_id,
    latency_ms,
    PERCENT_RANK() OVER (PARTITION BY deployment_id ORDER BY latency_ms) AS pr
  FROM requests
  WHERE created_at >= NOW() - INTERVAL 1 HOUR
    AND cache_tier = 'none'
    AND status_code = 200
)
SELECT
  deployment_id,
  MAX(CASE WHEN pr <= 0.50 THEN latency_ms END) AS p50_ms,
  MAX(CASE WHEN pr <= 0.95 THEN latency_ms END) AS p95_ms,
  MAX(CASE WHEN pr <= 0.99 THEN latency_ms END) AS p99_ms
FROM ranked
GROUP BY deployment_id;

-- 3. Tenants over 80% of their monthly budget: the alert that prevents a
--    surprise invoice.
SELECT
  k.tenant_id,
  k.id AS api_key_id,
  ROUND(k.monthly_budget_micros / 1e6, 2) AS budget_usd,
  ROUND(COALESCE(SUM(u.cost_micros), 0) / 1e6, 2) AS spent_usd,
  ROUND(COALESCE(SUM(u.cost_micros), 0) / NULLIF(k.monthly_budget_micros, 0), 4) AS pct_used
FROM api_keys k
LEFT JOIN usage_hourly u
  ON u.tenant_id = k.tenant_id
 AND u.hour_bucket >= DATE_FORMAT(CURDATE(), '%Y-%m-01')
WHERE k.monthly_budget_micros > 0
GROUP BY k.tenant_id, k.id, k.monthly_budget_micros
HAVING pct_used >= 0.8
ORDER BY pct_used DESC;

-- 4. Failover rate: how often the primary was not the deployment that served.
SELECT
  DATE_FORMAT(created_at, '%Y-%m-%d %H:00') AS hour,
  SUM(deployment_id <> 'primary-large') AS served_by_fallback,
  COUNT(*)                              AS total,
  ROUND(SUM(deployment_id <> 'primary-large') / COUNT(*), 4) AS fallback_rate
FROM requests
WHERE created_at >= NOW() - INTERVAL 24 HOUR
  AND cache_tier = 'none'
GROUP BY hour
ORDER BY hour DESC;

-- 5. Retry amplification: are we making an upstream problem worse?
SELECT
  deployment_id,
  COUNT(*)              AS requests,
  SUM(attempts)         AS upstream_attempts,
  ROUND(SUM(attempts) / COUNT(*), 3) AS amplification
FROM requests
WHERE created_at >= NOW() - INTERVAL 1 HOUR
  AND cache_tier = 'none'
GROUP BY deployment_id;
