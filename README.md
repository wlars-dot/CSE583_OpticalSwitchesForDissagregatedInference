# CSE583_OpticalSwitchesForDissagregatedInference

## Simulator

The modified LLMServingSim used for the prefill/decode disaggregation
experiments lives in [mhtang613/OCSDisaggregatedPD](https://github.com/mhtang613/OCSDisaggregatedPD)
and is included here as the `LLMServingSim/` submodule. It carries ASTRA-Sim
as a nested submodule.

The simulator does not need a GPU. It replays per-layer latencies measured
on an RTX PRO 6000 Blackwell (committed under
`LLMServingSim/profiler/perf/RTXPRO6000/`). The OCS and EPS fabric models are
Python (`serving/core/ocs_model.py`). Only ASTRA-Sim, the C++ backend, needs
compiling.

### 1. Clone with submodules

```bash
git clone --recursive https://github.com/wlars-dot/CSE583_OpticalSwitchesForDissagregatedInference.git
cd CSE583_OpticalSwitchesForDissagregatedInference/LLMServingSim

# If you already cloned without --recursive:
git submodule update --init --recursive
```

### 2. Start the simulator container

You need Docker. The image `astrasim/tutorial-micro2024` has the compilers
and Python 3.10. The launcher installs the Python packages and mounts this
folder at `/app/LLMServingSim`.

```bash
./scripts/docker-sim.sh          # first time: creates the container "servingsim_docker" and opens a shell
```

Later sessions reuse the same container:

```bash
docker start -ai servingsim_docker                # reopen a shell in it
docker exec -it servingsim_docker bash            # or a second shell while it is running
```

The image is `linux/amd64`. On an Apple Silicon Mac, Docker Desktop runs it
under emulation. Expect a platform warning; the simulator still works.

### 3. Compile ASTRA-Sim and install Chakra (once)

Inside the container, from `/app/LLMServingSim`:

```bash
./scripts/compile.sh
```

This installs the Chakra graph converter into the container's Python and
builds the analytical ASTRA-Sim backend. Check that both worked:

```bash
ls astra-sim/build/astra_analytical/build/bin/    # AstraSim_Analytical_Congestion_Unaware (and _Aware)
python3 -c "import chakra"                          # no error
```

Re-run `compile.sh` only if you change `astra-sim/` or the container is
recreated. Edits under `serving/` or `experiments/` need no rebuild.

### 4. Example: 2 prefill + 2 decode, low load, OCS at 100 ms, circuit-aware

Each run needs a cluster config and a workload. Both are committed under
`experiments/generated/`; the commands below show how they were made.

**Cluster config.** Two prefill and two decode instances, each one
simulated RTX PRO 6000 running Llama-3.1-8B (bf16, TP=1). The OCS has one
port per instance, 50 GiB/s circuits, 100 ms reconfiguration, proactive
circuit setup and the non-preemptive `wait` port policy:

```bash
python3 experiments/gen_cluster.py --prefill 2 --decode 2 --reconfig-ms 100 \
    --fabric-bw 50 --ports 1 --policy wait \
    --out experiments/generated/configs/2p2d_r100_ports1_wait.json
```

**Workload.** The "medium" size (prompts 20 to 220 tokens, outputs 90 to
1,040). "Low" load is 5 requests/s per prefill instance, Poisson arrivals,
over 2 s. With 2 prefill instances that gives 20 requests:

```bash
python3 experiments/gen_workload.py --size medium --rate 5 --prefill 2 --duration 2 \
    --out experiments/generated/workloads/medium_low_2p.jsonl
```

**Run.** `--pd-transfer-model ocs` selects the optical switch.
`--request-routing-policy CIRCUIT` turns on circuit-aware routing: the decode
instance is the one the switch can reach most cheaply, among those within 10%
of the least loaded.

```bash
python3 -m serving \
    --cluster-config experiments/generated/configs/2p2d_r100_ports1_wait.json \
    --block-size 16 \
    --pd-transfer-model ocs \
    --request-routing-policy CIRCUIT \
    --dataset experiments/generated/workloads/medium_low_2p.jsonl \
    --num-reqs 20 \
    --output outputs/demo_2p2d_low_r100_wait_circuit.csv \
    2>&1 | tee outputs/demo_2p2d_low_r100_wait_circuit.log
```

It takes about 10 seconds. The end of the output reports per-instance
TTFT/TPOT/ITL and the fabric:

```text
Total requests:                                                     20
Total clocks (ns):                                                  14295555853
...
P/D transfer model: ocs
Transfers: 20, total KV shipped: 350.0 MiB
Fabric wait (ns)   mean 9393455  max 85774725
Transfer time (ns) mean 343797  max 539109
Handoff delay (ns) mean 9737252  max 86142936
Circuit reconfigurations: 2, reused circuits: 18
CIRCUIT routing: 20 decode picks, 6 differed from LOAD (tolerance 0.1)
```

The simulator is deterministic, so `Total clocks (ns)` should match
`14295555853` exactly. Only the first request through each prefill
instance pays for a circuit (86 ms after overlapping its prefill); the other
18 reuse a standing circuit, so the mean handoff is 9.7 ms. Two files land in
`LLMServingSim/outputs/`:

| File | One row per | Key columns |
|---|---|---|
| `demo_2p2d_low_r100_wait_circuit.csv` | request | `TTFT`, `TPOT`, `latency` (TTLT), per-token `ITL`, all in ns |
| `demo_2p2d_low_r100_wait_circuit_pd_transfer.csv` | KV transfer | prefill/decode instance, `kv_bytes`, `fabric_wait`, `transfer_time`, `handoff_delay`, `reconfigured` |

### 5. Variations

Change one flag or input at a time:

| To run | Change |
|---|---|
| EPS baseline (one shared 50 GiB/s packet link) | `--pd-transfer-model shared` and `--request-routing-policy LOAD` |
| OCS without circuit-aware routing | `--request-routing-policy LOAD` |
| Original greedy port policy | config generated with `--policy greedy` (file `2p2d_r100_ports1.json`) |
| Other reconfiguration time | `--reconfig-ms 10` (or 20, 50, ...) in `gen_cluster.py` |
| Mid / high load | `--rate 15` / `--rate 40` in `gen_workload.py`, and `--num-reqs` set to the workload's line count |
| Other cluster sizes | `--prefill N --decode M` in both generators (the workload's `--prefill` scales the arrival rate) |

`--num-reqs` must equal the number of lines in the workload file
(`wc -l <file>`). Otherwise the run simulates only part of the workload.

The full sweeps (`experiments/sweep.py`) and their aggregated tables are
described in [`LLMServingSim/experiments/README.md`](./LLMServingSim/experiments/README.md).
The cross-run tables and plots are in `LLMServingSim/experiments/out/`.

## CloudLab Hardware Testbed & Disaggregated P/D Inference (`2P+2D`, `4P+4D`, `2P+4D`, `4P+2D`)

The real-hardware CloudLab profile, emulated Layer-1 Optical Circuit Switch
(`optical_controller.py`), cluster setup/verification scripts, and the
`P`-Prefill + `D`-Decode LLM inference benchmark (`ocs_naive` vs. `ocs_smart`
vs. `eps`) live under [CloudLabScripts/](./CloudLabScripts/README.md).

1. In CloudLab, create a profile from `CloudLabScripts/optical_profile.py` and instantiate it at Wisconsin. Set `num_workers` to `4` (for a 5-node `2P+2D` cluster) or `8` (for a 9-node cluster supporting `4P+4D`, `2P+4D`, `4P+2D`, and `2P+2D`), with `c240g5` workers for P100 GPUs and a `c220g5` switch host running Open vSwitch. Wait for all nodes to become ready and confirm SSH access using your CloudLab account.
2. On the machine from which you will manage the reservation, open the code checkout and copy the host template.

   ```sh
   cp CloudLabScripts/cluster_hosts.env.example CloudLabScripts/cluster_hosts.env
   ```

   Fill in the SSH destinations from the experiment's List View (`SWITCH_HOST` and `NODE0_HOST`–`NODE3_HOST` for 5-node clusters, or `NODE0_HOST`–`NODE7_HOST` for 9-node clusters).

3. Install the controller, workers, drivers and model runtime on the reserved hosts. Verify the GPU and forwarding checks before starting inference.

   ```sh
   bash CloudLabScripts/setup_cluster.sh --env CloudLabScripts/cluster_hosts.env
   bash CloudLabScripts/verify_cluster.sh --env CloudLabScripts/cluster_hosts.env
   ```

4. Run the 300-request short-output workload (e.g., for the 1.5B model on `2P+2D`, or pass `--topology 4x4`, `4x2`, or `2x4` on an 8-worker cluster; use `CloudLabScripts/run_topology_suite.sh` to sweep multiple topologies back-to-back).

   ```sh
   bash CloudLabScripts/run_disagg_benchmark.sh \
     --env CloudLabScripts/cluster_hosts.env \
     --model Qwen/Qwen2.5-1.5B-Instruct \
     --reconfig-ms-list 1,5,10,20,50,100 \
     --num-requests 300 \
     --min-prompt-tokens 512 --max-prompt-tokens 1024 \
     --min-new-tokens 4 --max-new-tokens 8
   ```

5. Open the new timestamped directory in `results_cloudlab/`. Compare `requests_ocs_naive_100ms.csv`, `requests_ocs_smart_100ms.csv`, and `requests_eps_0ms.csv`. The corresponding archived 1.5B run is in `results_cloudlab/20261127_132712/`. Full provisioning and multi-topology details are in [CloudLabScripts/README.md](./CloudLabScripts/README.md).

### Archived CloudLab Benchmark Runs (`results_cloudlab/`)

| Topology | Model | Workload | Reconfig Sweep | Result Folder(s) |
|---|---|---|---|---|
| `2P+2D` | `Qwen/Qwen2.5-3B-Instruct` | 20 reqs (`16–48` out) | `1–100 ms` | `20261127_114549`, `20261127_115910` |
| `2P+2D` | `Qwen/Qwen2.5-3B-Instruct` | 50 / 100 / 300 reqs (`4–8` out) | `1–100 ms` | `20261127_120914` (50), `20261127_121401` (100), `20261127_122324` + `20261127_130157` (300) |
| `2P+2D` | `Qwen/Qwen2.5-1.5B-Instruct` | 20 / 50 / 100 / 300 reqs | `1–100 ms` | `20261127_131529` (20), `20261127_131930` (50), `20261127_132211` (100), `20261127_132712` (300) |
| `4P+4D` | `Qwen/Qwen2.5-3B-Instruct` | 300 reqs (`4–8` out, `tol=2`) | `50 ms` | `20261211_083107_4P4D` |
| `4P+2D` | `Qwen/Qwen2.5-3B-Instruct` | 300 reqs (`4–8` out, `tol=2`) | `50 ms` | `20261211_083527_4P2D` |
| `2P+4D` | `Qwen/Qwen2.5-3B-Instruct` | 200 reqs (`16–48` out, `tol=2` & `tol=0`) | `50 ms` | `20261211_084055_2P4D` (`tol=2`), `20261211_085409_2P4D` (`tol=0`) |

Results figures (`.png` + `.pdf`, generated via `python3 CloudLabScripts/plot_poster_figures.py`) and the merged 3B 300-request summary table are stored in [`results_cloudlab/poster_figures/`](./results_cloudlab/poster_figures/).
