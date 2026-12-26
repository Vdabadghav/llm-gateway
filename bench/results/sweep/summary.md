| One-off prompts in traffic | Hit rate | Exact | Semantic | Upstream calls | Avoided spend | Throughput (req/s) | Gateway p95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 0.0% | 0 | 0 | 4,263 | 0.0% | 212 | 83.5 |
| 80% | 16.8% | 554 | 162 | 3,553 | 14.2% | 208 | 83.05 |
| 50% | 47.2% | 2,003 | 590 | 2,899 | 42.5% | 273 | 80.75 |
| 20% | 78.0% | 4,549 | 1,448 | 1,691 | 74.7% | 382 | 75.79 |

Each point: 20s at concurrency 48, prompt pool 200, Zipf 1.2, paraphrase rate 0.25. Only the one-off share varies.
