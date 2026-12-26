// k6 smoke test with latency thresholds, suitable for a CI gate.
//
//   k6 run bench/k6_smoke.js
//   k6 run -e BASE_URL=http://gateway:8080 -e VUS=100 bench/k6_smoke.js
//
// Thresholds are the point: this fails the build when p95 regresses, rather
// than printing numbers nobody reads.
import http from 'k6/http';
import { check } from 'k6';
import { Rate, Trend } from 'k6/metrics';

const BASE_URL = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const API_KEY = __ENV.API_KEY || 'demo-key-acme';

const cacheHitRate = new Rate('gateway_cache_hits');
const gatewayLatency = new Trend('gateway_reported_latency_ms');

export const options = {
  scenarios: {
    ramp: {
      executor: 'ramping-vus',
      startVUs: 0,
      stages: [
        { duration: '10s', target: Number(__ENV.VUS || 50) },
        { duration: '30s', target: Number(__ENV.VUS || 50) },
        { duration: '5s', target: 0 },
      ],
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
    http_req_duration: ['p(95)<1500', 'p(99)<3000'],
    checks: ['rate>0.99'],
  },
};

const TOPICS = [
  'reset a forgotten password',
  'export invoices to CSV',
  'rotate an API key',
  'configure SSO with Okta',
];

export default function () {
  // 60% repeats, 40% one-off: the same mix the Python harness uses.
  const oneOff = Math.random() < 0.4;
  const prompt = oneOff
    ? `Ref ${Math.floor(Math.random() * 1e9)}: summarise the incident and suggest a mitigation.`
    : `How do I ${TOPICS[Math.floor(Math.random() * TOPICS.length)]}?`;

  const res = http.post(
    `${BASE_URL}/v1/chat/completions`,
    JSON.stringify({
      model: 'chat-default',
      messages: [{ role: 'user', content: prompt }],
      max_tokens: 256,
      temperature: 0.0,
    }),
    { headers: { 'Content-Type': 'application/json', 'X-API-Key': API_KEY } },
  );

  check(res, {
    'status is 200 or 429': (r) => r.status === 200 || r.status === 429,
    'has a request id': (r) => !!r.headers['X-Gateway-Request-Id'],
  });

  if (res.status === 200) {
    cacheHitRate.add(res.headers['X-Gateway-Cache'] !== 'none');
    gatewayLatency.add(Number(res.headers['X-Gateway-Latency-Ms'] || 0));
  }
}
