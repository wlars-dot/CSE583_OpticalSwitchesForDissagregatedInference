# Disaggregated Inference (2P+4D) over Emulated OCS — Hardware Benchmark Summary

- **Topology:** `2P+4D` (Prefill ports `[0, 1]`, Decode ports `[2, 3, 4, 5]`)
- **Model:** `Qwen/Qwen2.5-3B-Instruct`
- **Requests per run:** `200` (prompt tokens `512-1024`, output tokens `16-48`)
- **Load tolerance (`ocs_smart`):** `2`

| Mode | Reconfig (ms) | Total Job Time (s) | Throughput (req/s) | Tok/s | Reconfigs | Proactive | Stalled Reqs | Mean TTFT (ms) | Mean KV Handoff (ms) | P95 KV Handoff (ms) | Mean First ITL (ms) | Mean TPOT (ms) | Mean E2E (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocs_naive` | 50.0 | **90.793** | 2.203 | 61.72 | 262 | 103 | 159 | 806.61 | 184.24 | 298.12 | 2469.37 | 194.3 | 5490.55 |
| `ocs_smart` | 50.0 | **93.416** | 2.141 | 59.99 | 37 | 37 | 0 | 807.92 | 70.03 | 106.98 | 3633.18 | 245.7 | 6764.3 |
| `eps` | 0.0 | **87.663** | 2.281 | 63.93 | 0 | 0 | 0 | 808.78 | 67.11 | 105.55 | 1971.8 | 176.94 | 5071.17 |
