# Offline gate latency

Pure `Gate.check` timings on representative in-memory states; no network or ledger I/O.

| Domain | Calls | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Check errors |
|---|---:|---:|---:|---:|---:|---:|
| retail | 1000 | 0.0831 | 0.1116 | 0.2105 | 1.1378 | 0 |
| airline | 1000 | 0.0626 | 0.1194 | 0.2376 | 0.9724 | 0 |
