| Metric | Baseline (cache bypassed) | Cached (exact + semantic) |
|---|---:|---:|
| Throughput (req/s) | 224.3 | 254.4 |
| Throughput (req/min) | 13,461 | 15,264 |
| Requests completed | 6,768 | 7,749 |
| Success rate | 100.00% | 99.99% |
| Client p50 (ms) | 97.0 | 105.3 |
| Client p95 (ms) | 757.6 | 615.8 |
| Client p99 (ms) | 1,433.3 | 1,050.1 |
| Gateway p50 (ms) | 60.6 | 39.9 |
| Gateway p95 (ms) | 82.6 | 81.2 |
| Gateway p99 (ms) | 85.0 | 85.0 |
| Cache hit rate | 0.0% | 47.9% |
|   exact hits | 0 | 2,890 |
|   semantic hits | 0 | 824 |
| Upstream spend (USD) | $0.2404 | $0.1562 |
| Spend avoided | 0.0% | 43.2% |
| Requests shed | 0 | 0 |

Both runs: 30s at concurrency 48, prompt pool 200, Zipf 1.2, paraphrase rate 0.25, max_tokens 256.
