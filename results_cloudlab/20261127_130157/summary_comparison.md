# Disaggregated Inference over Emulated OCS — Hardware Benchmark Summary

- **Model:** `Qwen/Qwen2.5-3B-Instruct`
- **Requests per run:** `300` (prompt tokens `512-1024`, output tokens `4-8`)
- **Load tolerance (`ocs_smart`):** `2`

| Mode | Reconfig (ms) | Total Job Time (s) | Throughput (req/s) | Tok/s | Reconfigs | Mean TTFT (ms) | Mean KV Handoff (ms) | P95 KV Handoff (ms) | Mean First ITL (ms) | Mean TPOT (ms) | Mean E2E (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocs_naive` | 20.0 | **123.243** | 2.434 | 13.38 | 216 | 814.16 | 105.52 | 211.48 | 202.17 | 270.32 | 1920.14 |
| `ocs_smart` | 20.0 | **123.435** | 2.43 | 13.36 | 0 | 815.64 | 75.77 | 106.01 | 156.42 | 266.49 | 1903.57 |
| `ocs_naive` | 50.0 | **123.147** | 2.436 | 13.39 | 193 | 816.79 | 112.08 | 198.19 | 196.14 | 268.44 | 1910.37 |
| `ocs_smart` | 50.0 | **123.528** | 2.429 | 13.35 | 0 | 816.49 | 74.87 | 106.97 | 155.36 | 266.28 | 1904.97 |
| `ocs_naive` | 100.0 | **123.586** | 2.427 | 13.34 | 192 | 816.85 | 129.02 | 277.44 | 216.04 | 267.67 | 1914.15 |
| `ocs_smart` | 100.0 | **123.557** | 2.428 | 13.35 | 0 | 816.61 | 78.17 | 112.46 | 158.62 | 266.63 | 1905.41 |
