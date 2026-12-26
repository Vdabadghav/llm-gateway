-- Demo data. The key hashes below are SHA-256 of the raw demo keys shipped in
-- gateway/bootstrap.py; regenerate with scripts/make_api_key.py before any
-- real deployment.
USE llm_gateway;

INSERT INTO tenants (id, name, enabled) VALUES
  ('acme',   'Acme Corp',     1),
  ('globex', 'Globex',        1),
  ('tiny',   'Tiny Startup',  1)
ON DUPLICATE KEY UPDATE name = VALUES(name);

-- SHA-256('demo-key-acme')   = 5f1f0a9b4d1f6e8c0e0e7f2a7c3e9a0b...  (see script)
INSERT INTO api_keys (id, tenant_id, key_hash, key_prefix, label, rpm, tpm, monthly_budget_micros)
VALUES
  ('key_acme',   'acme',
   SHA2('demo-key-acme', 256),   'demo-key', 'acme default',   100000, 50000000, 0),
  ('key_globex', 'globex',
   SHA2('demo-key-globex', 256), 'demo-key', 'globex default',    600,   120000, 50000000),
  ('key_tiny',   'tiny',
   SHA2('demo-key-tiny', 256),   'demo-key', 'tiny default',       10,     2000,  1000000)
ON DUPLICATE KEY UPDATE rpm = VALUES(rpm), tpm = VALUES(tpm);

INSERT INTO model_deployments
  (id, provider, model, price_in_micros_per_1k, price_out_micros_per_1k, quality_tier, max_tokens)
VALUES
  ('primary-large',   'mock-primary',   'gw-large',     3000, 15000, 1, 8192),
  ('secondary-large', 'mock-secondary', 'gw-large-alt', 2500, 12000, 1, 8192),
  ('small-fast',      'mock-small',     'gw-small',      250,  1250, 3, 8192)
ON DUPLICATE KEY UPDATE
  price_in_micros_per_1k = VALUES(price_in_micros_per_1k),
  price_out_micros_per_1k = VALUES(price_out_micros_per_1k);

INSERT INTO model_aliases (alias, deployment_id, position) VALUES
  ('chat-default', 'primary-large',   0),
  ('chat-default', 'secondary-large', 1),
  ('chat-default', 'small-fast',      2),
  ('chat-cheap',   'small-fast',      0)
ON DUPLICATE KEY UPDATE position = VALUES(position);
