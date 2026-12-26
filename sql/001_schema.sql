-- LLM Inference Gateway -- schema
--
-- Conventions
--   * money is stored as integer micro-dollars (1e-6 USD). Summing millions of
--     FLOAT rows for an invoice accumulates error; integers do not.
--   * every table a request touches is indexed on (tenant_id, created_at),
--     because every dashboard and billing query is "this tenant, this period".
--   * raw request rows are append-only and partitioned by month, so pruning
--     old data is a DROP PARTITION rather than a table-locking DELETE.

CREATE DATABASE IF NOT EXISTS llm_gateway
  CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE llm_gateway;

-- ---------------------------------------------------------------- tenants
CREATE TABLE IF NOT EXISTS tenants (
  id            VARCHAR(64)  NOT NULL,
  name          VARCHAR(128) NOT NULL,
  enabled       TINYINT(1)   NOT NULL DEFAULT 1,
  created_at    TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id)
) ENGINE=InnoDB;

-- ---------------------------------------------------------------- api keys
-- Only the SHA-256 hash is stored. key_prefix holds the first 8 characters of
-- the raw key so an operator can identify a key in the UI without it being
-- usable, the same pattern GitHub and Stripe use.
CREATE TABLE IF NOT EXISTS api_keys (
  id                    VARCHAR(64)  NOT NULL,
  tenant_id             VARCHAR(64)  NOT NULL,
  key_hash              CHAR(64)     NOT NULL,
  key_prefix            VARCHAR(16)  NOT NULL,
  label                 VARCHAR(128) NULL,
  rpm                   INT UNSIGNED NOT NULL DEFAULT 600,
  tpm                   INT UNSIGNED NOT NULL DEFAULT 120000,
  monthly_budget_micros BIGINT UNSIGNED NOT NULL DEFAULT 0,  -- 0 = unlimited
  enabled               TINYINT(1)   NOT NULL DEFAULT 1,
  created_at            TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  revoked_at            TIMESTAMP    NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uk_api_keys_hash (key_hash),
  KEY idx_api_keys_tenant (tenant_id),
  CONSTRAINT fk_api_keys_tenant FOREIGN KEY (tenant_id) REFERENCES tenants (id)
    ON DELETE CASCADE
) ENGINE=InnoDB;

-- ------------------------------------------------------- model deployments
CREATE TABLE IF NOT EXISTS model_deployments (
  id                      VARCHAR(64)  NOT NULL,
  provider                VARCHAR(64)  NOT NULL,
  model                   VARCHAR(128) NOT NULL,
  price_in_micros_per_1k  INT UNSIGNED NOT NULL,
  price_out_micros_per_1k INT UNSIGNED NOT NULL,
  quality_tier            TINYINT UNSIGNED NOT NULL DEFAULT 2,
  max_tokens              INT UNSIGNED NOT NULL DEFAULT 8192,
  enabled                 TINYINT(1)   NOT NULL DEFAULT 1,
  PRIMARY KEY (id)
) ENGINE=InnoDB;

-- Alias -> ordered deployment preference. position 0 is primary, the rest are
-- the failover chain.
CREATE TABLE IF NOT EXISTS model_aliases (
  alias         VARCHAR(64) NOT NULL,
  deployment_id VARCHAR(64) NOT NULL,
  position      TINYINT UNSIGNED NOT NULL,
  PRIMARY KEY (alias, deployment_id),
  KEY idx_alias_position (alias, position),
  CONSTRAINT fk_alias_deployment FOREIGN KEY (deployment_id)
    REFERENCES model_deployments (id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- --------------------------------------------------------------- requests
-- One row per request. Written by the background batch flusher, never on the
-- request path. Partitioned by month: retention becomes DROP PARTITION.
CREATE TABLE IF NOT EXISTS requests (
  id                 BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  request_id         CHAR(24)     NOT NULL,
  tenant_id          VARCHAR(64)  NOT NULL,
  api_key_id         VARCHAR(64)  NOT NULL,
  model_requested    VARCHAR(128) NOT NULL,
  deployment_id      VARCHAR(64)  NULL,
  provider           VARCHAR(64)  NULL,
  cache_tier         ENUM('none','exact','semantic') NOT NULL DEFAULT 'none',
  similarity         DECIMAL(6,4) NOT NULL DEFAULT 0,
  status_code        SMALLINT UNSIGNED NOT NULL,
  error_code         VARCHAR(64)  NULL,
  prompt_tokens      INT UNSIGNED NOT NULL DEFAULT 0,
  completion_tokens  INT UNSIGNED NOT NULL DEFAULT 0,
  cost_micros        BIGINT UNSIGNED NOT NULL DEFAULT 0,
  saved_micros       BIGINT UNSIGNED NOT NULL DEFAULT 0,
  latency_ms         DECIMAL(10,2) NOT NULL DEFAULT 0,
  upstream_latency_ms DECIMAL(10,2) NOT NULL DEFAULT 0,
  queue_wait_ms      DECIMAL(10,2) NOT NULL DEFAULT 0,
  attempts           TINYINT UNSIGNED NOT NULL DEFAULT 1,
  created_at         DATETIME     NOT NULL,
  PRIMARY KEY (id, created_at),
  KEY idx_requests_tenant_time (tenant_id, created_at),
  KEY idx_requests_request_id (request_id),
  KEY idx_requests_deployment_time (deployment_id, created_at),
  KEY idx_requests_cache_time (cache_tier, created_at)
) ENGINE=InnoDB
PARTITION BY RANGE (TO_DAYS(created_at)) (
  PARTITION p2026_12 VALUES LESS THAN (TO_DAYS('2027-01-01')),
  PARTITION p2027_01 VALUES LESS THAN (TO_DAYS('2027-02-01')),
  PARTITION p2027_02 VALUES LESS THAN (TO_DAYS('2027-03-01')),
  PARTITION pmax     VALUES LESS THAN MAXVALUE
);

-- ----------------------------------------------------------- hourly rollup
-- Maintained by INSERT ... ON DUPLICATE KEY UPDATE in the same flush that
-- writes raw rows. Dashboards and budget checks read only this table, so they
-- stay O(hours) instead of O(requests).
CREATE TABLE IF NOT EXISTS usage_hourly (
  tenant_id         VARCHAR(64) NOT NULL,
  hour_bucket       DATETIME    NOT NULL,
  requests          BIGINT UNSIGNED NOT NULL DEFAULT 0,
  cache_hits        BIGINT UNSIGNED NOT NULL DEFAULT 0,
  prompt_tokens     BIGINT UNSIGNED NOT NULL DEFAULT 0,
  completion_tokens BIGINT UNSIGNED NOT NULL DEFAULT 0,
  cost_micros       BIGINT UNSIGNED NOT NULL DEFAULT 0,
  saved_micros      BIGINT UNSIGNED NOT NULL DEFAULT 0,
  PRIMARY KEY (tenant_id, hour_bucket),
  KEY idx_usage_hour (hour_bucket)
) ENGINE=InnoDB;

-- --------------------------------------------------------------- views
CREATE OR REPLACE VIEW v_tenant_today AS
SELECT
  t.id   AS tenant_id,
  t.name AS tenant_name,
  COALESCE(SUM(u.requests), 0)      AS requests,
  COALESCE(SUM(u.cache_hits), 0)    AS cache_hits,
  ROUND(COALESCE(SUM(u.cache_hits) / NULLIF(SUM(u.requests), 0), 0), 4) AS hit_rate,
  COALESCE(SUM(u.cost_micros), 0)   AS cost_micros,
  COALESCE(SUM(u.saved_micros), 0)  AS saved_micros
FROM tenants t
LEFT JOIN usage_hourly u
  ON u.tenant_id = t.id AND u.hour_bucket >= CURDATE()
GROUP BY t.id, t.name;

-- Cost attribution per deployment over the last 24h, the query an on-call
-- engineer runs first when the bill spikes.
CREATE OR REPLACE VIEW v_deployment_cost_24h AS
SELECT
  deployment_id,
  provider,
  COUNT(*)                                   AS requests,
  SUM(cost_micros)                           AS cost_micros,
  ROUND(AVG(latency_ms), 1)                  AS avg_latency_ms,
  SUM(status_code >= 400)                    AS errors
FROM requests
WHERE created_at >= NOW() - INTERVAL 24 HOUR
  AND deployment_id IS NOT NULL
GROUP BY deployment_id, provider;
