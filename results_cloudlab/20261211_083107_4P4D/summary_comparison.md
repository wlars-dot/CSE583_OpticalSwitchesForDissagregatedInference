# Disaggregated Inference (4P+4D) over Emulated OCS — Hardware Benchmark Summary

- **Topology:** `4P+4D` (Prefill ports `[0, 1, 2, 3]`, Decode ports `[4, 5, 6, 7]`)
- **Model:** `Qwen/Qwen2.5-3B-Instruct`
- **Requests per run:** `300` (prompt tokens `512-1024`, output tokens `4-8`)
- **Load tolerance (`ocs_smart`):** `2`

| Mode | Reconfig (ms) | Total Job Time (s) | Throughput (req/s) | Tok/s | Reconfigs | Proactive | Stalled Reqs | Mean TTFT (ms) | Mean KV Handoff (ms) | P95 KV Handoff (ms) | Mean First ITL (ms) | Mean TPOT (ms) | Mean E2E (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocs_naive` | 50.0 | **62.425** | 4.806 | 26.42 | 322 | 129 | 193 | 815.54 | 189.88 | 372.04 | 289.15 | 274.26 | 1924.13 |
| `ocs_smart` | 50.0 | **62.127** | 4.829 | 26.54 | 0 | 0 | 0 | 814.56 | 69.83 | 115.86 | 151.06 | 266.6 | 1896.86 |
| `eps` | 0.0 | **62.173** | 4.825 | 26.52 | 0 | 0 | 0 | 815.9 | 72.03 | 124.12 | 179.65 | 272.56 | 1929.85 |
