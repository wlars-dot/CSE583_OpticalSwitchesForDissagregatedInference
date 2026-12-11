# Disaggregated Inference (4P+2D) over Emulated OCS — Hardware Benchmark Summary

- **Topology:** `4P+2D` (Prefill ports `[0, 1, 2, 3]`, Decode ports `[4, 5]`)
- **Model:** `Qwen/Qwen2.5-3B-Instruct`
- **Requests per run:** `300` (prompt tokens `512-1024`, output tokens `4-8`)
- **Load tolerance (`ocs_smart`):** `2`

| Mode | Reconfig (ms) | Total Job Time (s) | Throughput (req/s) | Tok/s | Reconfigs | Proactive | Stalled Reqs | Mean TTFT (ms) | Mean KV Handoff (ms) | P95 KV Handoff (ms) | Mean First ITL (ms) | Mean TPOT (ms) | Mean E2E (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocs_naive` | 50.0 | **62.354** | 4.811 | 26.45 | 324 | 54 | 270 | 814.64 | 206.39 | 332.54 | 374.15 | 289.04 | 2002.7 |
| `ocs_smart` | 50.0 | **62.63** | 4.79 | 26.33 | 243 | 172 | 111 | 815.34 | 175.48 | 628.46 | 367.43 | 300.14 | 2044.79 |
| `eps` | 0.0 | **62.31** | 4.815 | 26.46 | 0 | 0 | 0 | 816.61 | 78.47 | 133.63 | 286.63 | 296.62 | 2044.77 |
