# Disaggregated Inference (2P+4D) over Emulated OCS — Hardware Benchmark Summary

- **Topology:** `2P+4D` (Prefill ports `[0, 1]`, Decode ports `[2, 3, 4, 5]`)
- **Model:** `Qwen/Qwen2.5-3B-Instruct`
- **Requests per run:** `200` (prompt tokens `512-1024`, output tokens `16-48`)
- **Load tolerance (`ocs_smart`):** `0`

| Mode | Reconfig (ms) | Total Job Time (s) | Throughput (req/s) | Tok/s | Reconfigs | Proactive | Stalled Reqs | Mean TTFT (ms) | Mean KV Handoff (ms) | P95 KV Handoff (ms) | Mean First ITL (ms) | Mean TPOT (ms) | Mean E2E (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocs_naive` | 50.0 | **86.116** | 2.322 | 65.08 | 284 | 120 | 164 | 808.39 | 172.08 | 274.75 | 1455.55 | 153.33 | 4401.86 |
| `ocs_smart` | 50.0 | **85.313** | 2.344 | 65.69 | 120 | 117 | 4 | 807.78 | 72.1 | 104.59 | 1383.66 | 149.46 | 4426.54 |
| `eps` | 0.0 | **85.796** | 2.331 | 65.32 | 0 | 0 | 0 | 808.74 | 70.68 | 115.68 | 1157.51 | 142.5 | 4194.06 |
