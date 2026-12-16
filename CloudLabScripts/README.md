# CloudLab GPU Cluster & Optical Circuit Switch (OCS) Emulation Kit

This directory contains scripts, CloudLab profiles, and documentation for:
1. **Starting and verifying a basic 4-node switch experiment on CloudLab** (obtaining control & switch LAN IP addresses, verifying L2 switch forwarding, and comparing CPU vs. GPU nodes).
2. **Emulating an `N`-port Layer-1 Optical Circuit Switch (OCS)** on CloudLab (5-node `2P+2D` or 9-node `4P+4D` / `2P+4D` / `4P+2D`) and running real PyTorch disaggregated Prefill/Decode LLM inference benchmarks (`ocs_smart` / **OdisCS** vs. `ocs_naive` / **Greedy** vs. `eps`).
3. **Reference papers and open-source repositories** for reconfigurable optical data center networks.

---

## Files Included

* **[`check_cloudlab.sh`](./check_cloudlab.sh)**
  * Automated discovery and connectivity script for basic 4-node CloudLab experiments (`pytorch-cluster` or `small-lan`).
  * Discovers all node LAN IPs from `/etc/hosts`, tests node-to-node switch RTT via `ping`, prints the Layer-2 switch ARP/MAC forwarding table (`ip -4 neigh show`), and inventories each node's CPU/GPU hardware.
* **[`optical_profile.py`](./optical_profile.py)**
  * Custom CloudLab `geni-lib` profile (Python 2.7-compatible) that provisions **`N + 1` bare-metal nodes** in a star topology controlled by the `num_workers` parameter (default `4` for 5-node `2P+2D`; set `8` for 9-node `4P+4D` / `2P+4D` / `4P+2D`):
    * **`N` Worker/GPU Nodes** (`node0`–`node{N-1}`, default `c240g5`, given optical circuit IPs `10.10.1.1`–`10.10.1.N`)
    * **1 Central Optical Switch Node** (`optical-switch`, default `c220g5`, with `N` dedicated VLAN-multiplexed point-to-point fiber links and bridge IP `10.10.1.254`)
* **[`optical_controller.py`](./optical_controller.py)**
  * Runs on `optical-switch` to emulate physical 3D-MEMS optical cross-connects using Open vSwitch (`br-ocs`):
    * Auto-discovers all `N` attached optical ports (`--init`) and enforces exclusive 1-to-1 port permutation matchings (`A`, `B`, `C`, or custom pairs) or all-to-all EPS mode (`--eps`).
    * Supports **surgical per-circuit updates** (`apply_circuit_delta`) that clear and reprogram only the ports whose mirrors move—preserving uninterrupted line-rate job isolation on all other active circuits.
    * Emulates physical MEMS mirror reconfiguration blackout delay ($T_{\text{reconfig}}$, configurable in ms) and supports CLI, HTTP (`--serve`), and cyclic `--rotor` switching.
* **[`cluster_hosts.env.example`](./cluster_hosts.env.example)**
  * Template for saving your CloudLab `<username>@<hostname>` SSH targets from **List View** (`SWITCH_HOST` plus `NODE0_HOST`–`NODE3_HOST` for 5-node clusters, or `NODE0_HOST`–`NODE7_HOST` for 9-node clusters).
* **[`setup_cluster.sh`](./setup_cluster.sh)**
  * Automated setup script (run from the repository root; Bash 3.2+ / macOS compatible) for any `N`-worker CloudLab GPU + Optical Switch cluster.
  * Deploys and initializes `optical_controller.py` (`N` ports) on `optical-switch`, installs `nvidia-driver-535-server` (and reboots if needed) in parallel across `node0`–`node{N-1}`, configures `10.10.1.1`–`10.10.1.N` + `/etc/hosts`, and installs Pascal (`sm_60`) compatible `torch==2.5.1+cu121` + `transformers==4.48.3`.
* **[`verify_cluster.sh`](./verify_cluster.sh)**
  * Automated end-to-end verification script (Bash 3.2+ / macOS compatible) checking `optical-switch` `N`-port bridge health, worker optical IPs, `nvidia-smi`, PyTorch CUDA matmul, and live optical circuit switching across States A, B, and C.
* **[`run_disagg_benchmark.sh`](./run_disagg_benchmark.sh)**
  * Automated benchmark runner (run from the repository root) for **`P`-Prefill + `D`-Decode** disaggregated LLM inference over the emulated OCS (`--topology 2x2`, `4x4`, `2x4`, `4x2`, etc.), comparing `ocs_naive`, `ocs_smart`, and `eps` on `Qwen/Qwen2.5-3B-Instruct` (overridable via `--model`).
* **[`run_topology_suite.sh`](./run_topology_suite.sh)**
  * Multi-topology sweep wrapper around `run_disagg_benchmark.sh` that runs a list of symmetric and asymmetric topologies (default `--topologies 4x4,2x4,4x2`) back-to-back on a single 9-node CloudLab reservation while reusing warm workers.
* **[`plot_poster_figures.py`](./plot_poster_figures.py)**
  * Reproducible `matplotlib` plotting script that reads `results_cloudlab/` CSVs and generates 300-DPI `.png` and vector `.pdf` hardware evaluation charts under `results_cloudlab/poster_figures/`.
* **[`disagg_inference/`](./disagg_inference/)**
  * `common.py`: FP16 model loader (with SDPA-to-eager fallback for Pascal), `/mydata` HF cache placement, zero-pickle contiguous FP16 KV-cache packing/unpacking, and framed TCP transfer helpers.
  * `prefill_worker.py`: Prefill GPU server (`node0`–`node{P-1}`) generating token #1 + KV cache and streaming KV tensors over `10.10.1.x`.
  * `decode_worker.py`: Decode GPU server (`node{P}`–`node{P+D-1}`) receiving KV frames over `10.10.1.x` and executing pipelined single-stream GPU decode.
  * `coordinator.py`: Runs on `optical-switch`, supports arbitrary `P+D` topologies, runs OdisCS's non-preemptive background Circuit Controller (overlapping mirror reconfigurations with GPU prefill), and logs **Total Job Time**, **Total / Proactive / Stalled Reconfigurations**, **TTFT**, **KV Handoff Delay**, **First ITL**, **TPOT**, and **TTLT / E2E** into CSV and Markdown tables.

---

## Part 1: Step-by-Step Process to Create & Verify the 4-Node Experiment on CloudLab

### 1. Start the Experiment from a Profile
1. Log into the [CloudLab Dashboard](https://www.cloudlab.us).
2. Click **Experiments** (upper-left corner) $\rightarrow$ **Start Experiment**.
3. Click **Change Profile** and select your profile:
   * For the class setup: select **`pytorch-cluster`** under the **`Michigan-BigData`** project (or **`small-lan`** for a bare Ubuntu LAN).
   * Click **Next**.

### 2. Configure Profile Parameters
On the **Parameter Configuration** step, set:
* **Number of Nodes:** `4`
* **Select OS Image:** Keep default (pre-configured Ubuntu / CUDA / PyTorch image).
* **Optional Physical Node Type:**
  * **For quick CPU/network testing (Utah cluster):** `m510` (Intel Xeon D-1548, 64 GB RAM, dual 10Gb NICs — high availability, fast boot, no GPU).
  * **For actual GPU nodes (x86_64):**
    * **Wisconsin cluster:** `c240g5` (1× NVIDIA P100 12 GB per server), `c4130` (4× NVIDIA V100 16 GB per server), or `d7525` (1× NVIDIA A30 24 GB per server)
    * **Clemson cluster:** `r7525` (2× NVIDIA GPUs per server)
    * *(Note: `xl170` and `c6525` at Utah are CPU-only nodes.)*
  * *(Check real-time free node counts first under **Status $\rightarrow$ Resource Availability**).*
* **Use XEN VMs:** Keep **Unchecked (`False`)** so bare-metal machines (`RawPC`) are allocated.

### 3. Name, Cluster & Schedule
1. **Name:** `<uniqueName>-A1` (to avoid confusion in the shared `Michigan-BigData` project experiment list).
2. **Project:** `Michigan-BigData`
3. **Cluster:** Select the cluster matching your chosen hardware type (e.g., **Utah** for `m510`/`xl170`, **Wisconsin** for `c240g5`).
4. **Schedule:** Leave the **Start Time blank / Immediate** so CloudLab provisions the nodes right away instead of queuing it for a future time. Pick a short duration (e.g., 2–4 hours) for testing.
5. Click **Finish**.

### 4. Wait for Provisioning & Connect
* Watch the experiment page status transition from `scheduled` $\rightarrow$ `provisioning / changing` (yellow) $\rightarrow$ **`ready` (solid green)** (~5–15 minutes).
* **Wait until ALL 4 nodes show status `Ready` (green)** before connecting.
* Connect either via:
  * **CloudLab Browser Shell:** Click any node in the **Topology View** $\rightarrow$ select **Shell** (no local SSH key setup needed).
  * **Local Terminal SSH:** Look at the **List View** tab for the `ssh <username>@<hostname>` command (requires your `~/.ssh/id_ed25519.pub` or `~/.ssh/id_rsa.pub` uploaded under **Username $\rightarrow$ Manage SSH Keys**).

### 5. Verify Switch Connectivity & Obtain All Node IPs
Inside any one of the nodes (or by running `bash check_cloudlab.sh <user>@<node0-host>` from your laptop), run:

```bash
# 1. List the internal switch LAN IPs of all 4 nodes
grep -E '^(10\.|192\.168\.)' /etc/hosts

# 2. Ping all 4 nodes across the experiment switch
for ip in $(awk '/^(10\.|192\.168\.)/ {print $1}' /etc/hosts); do ping -c 2 "$ip"; done

# 3. Inspect the live Layer-2 Switch Neighbor / ARP Table
ip -4 neigh show
```

#### Interpreting the Output:
```text
10.10.1.2 dev eno1d1 lladdr 14:58:d0:58:fe:a3 REACHABLE
128.110.216.1 dev eno1 lladdr 40:a6:b7:c3:4e:11 REACHABLE
10.10.1.1 dev eno1d1 lladdr ec:b1:d7:85:2a:e3 REACHABLE
10.10.1.4 dev eno1d1 lladdr ec:b1:d7:85:7a:93 REACHABLE
```
* **`10.10.1.1` – `10.10.1.4` (`dev eno1d1`):** The private **Experiment Data-Plane IPs** wired through the experiment switch. (`REACHABLE` confirms the switch is forwarding frames between all 4 nodes; the missing IP `10.10.1.3` is the local node where the command was run, verifiable via `ip -4 -br addr show eno1d1`).
* **`128.110.216.1` (`dev eno1`):** The **CloudLab Control Network Gateway Router** (public management network used for external SSH access and internet connectivity).
* **Always click `Terminate`** on the CloudLab experiment page when done testing so hardware resources are returned to the shared pool.

---

## Part 2: Emulating a Layer-1 Optical Circuit Switch (OCS) on CloudLab

Unlike an electrical Layer-2 Ethernet switch (which allows all-to-all packet switching at any time), a **Layer-1 Optical Circuit Switch (OCS)** reflects physical light beams between pairs of ports:
1. **Exclusive 1-to-1 Port Permutation Matchings:** At any given instant, each input port is physically cross-connected to only *one* output port.
2. **Physical Mirror Reconfiguration Delay ($T_{\text{reconfig}}$):** Changing the matching requires rotating MEMS mirrors or tuning lasers, causing a temporary blackout ($10\,\mu\text{s}$ to $10\text{ ms}$) on the reconfiguring ports.

### Step 1: Create & Instantiate `optical_profile.py`
1. In CloudLab, go to **Experiments $\rightarrow$ Create Experiment Profile** (or **Edit Source** on an existing profile).
2. Paste the contents of [`optical_profile.py`](./optical_profile.py) and save the profile.
3. Click **Instantiate** and configure the parameters:
   * **`num_workers`:** `4` for a 5-node `2P+2D` cluster, or `8` for a 9-node cluster supporting `4P+4D`, `2P+4D`, `4P+2D`, and `2P+2D`.
   * **`worker_hw_type`:** `c240g5` (Wisconsin Tesla P100 12 GB GPU nodes)
   * **`switch_hw_type`:** `c220g5` (Wisconsin CPU switch/coordinator node)

### Automated Setup & Verification (From Your Laptop)
Once all `N + 1` nodes are **Ready (Green)** and your SSH key is registered under **Username $\rightarrow$ Manage SSH Keys** in CloudLab, you can automate the entire switch + GPU driver + PyTorch (`2.5.1+cu121` for Pascal `sm_60`) setup and verification from the **repository root**:

* **Where to find `<username>` and `<hostname>`:** Open your running CloudLab experiment page $\rightarrow$ click the **List View** tab $\rightarrow$ look at the **SSH command** column (`ssh <username>@<hostname>`). Copy the `<username>@<hostname>` part for `optical-switch` and `node0`–`node{N-1}` (`node0`–`node3` for 5-node clusters; `node0`–`node7` for 9-node clusters).

1. **Option A — Pass SSH targets directly in `<username>@<hostname>` format** (in exact order `switch node0 ... node{N-1}`):
   ```bash
   bash CloudLabScripts/setup_cluster.sh \
       <username>@<switch-hostname> \
       <username>@<node0-hostname> \
       <username>@<node1-hostname> \
       <username>@<node2-hostname> \
       <username>@<node3-hostname>

   bash CloudLabScripts/verify_cluster.sh \
       <username>@<switch-hostname> \
       <username>@<node0-hostname> \
       <username>@<node1-hostname> \
       <username>@<node2-hostname> \
       <username>@<node3-hostname>
   ```

2. **Option B — Save your hosts in an env file** (using [`cluster_hosts.env.example`](./cluster_hosts.env.example)):
   ```bash
   cp CloudLabScripts/cluster_hosts.env.example CloudLabScripts/cluster_hosts.env
   # Edit CloudLabScripts/cluster_hosts.env with your 5 (or 9) <username>@<hostname> strings from List View
   bash CloudLabScripts/setup_cluster.sh --env CloudLabScripts/cluster_hosts.env
   bash CloudLabScripts/verify_cluster.sh --env CloudLabScripts/cluster_hosts.env
   ```

*(If you prefer doing the switch and ping steps manually, follow Steps 2–3 below.)*

### Step 2: Initialize the Optical Switch (`optical-switch` node)
Once all 5 nodes are **Ready (Green)**, copy [`optical_controller.py`](./optical_controller.py) from the **repository root** onto `optical-switch` (using `<username>@<switch-hostname>` from the **List View** tab):

```bash
scp CloudLabScripts/optical_controller.py <username>@<switch-hostname>:~/
```

Then open a shell on **`optical-switch`** and run:

```bash
python3 ~/optical_controller.py --init
```

This creates the Open vSwitch optical bridge (`br-ocs`), assigns `10.10.1.254` to the switch, and sets **State A**:
* `node0 (10.10.1.1) <-> node1 (10.10.1.2)`
* `node2 (10.10.1.3) <-> node3 (10.10.1.4)`

### Step 3: Test Dynamic Optical Circuit Reconfiguration
1. On **`node0`** (`10.10.1.1`), test reachability in **State A**:
   ```bash
   ping -c 2 10.10.1.2   # PASS (Circuit active in State A)
   ping -c 2 10.10.1.3   # FAIL (No circuit between node0 and node2 in State A)
   ```
2. On **`optical-switch`**, switch the optical mirrors to **State B** (`node0 <-> node2` and `node1 <-> node3`) with a `5 ms` mirror reconfiguration delay:
   ```bash
   python3 optical_controller.py --state B --reconfig-ms 5.0
   ```
3. Back on **`node0`**, test again:
   ```bash
   ping -c 2 10.10.1.3   # PASS (Circuit now connects node0 <-> node2!)
   ping -c 2 10.10.1.2   # FAIL (Circuit disconnected)
   ```

### Optional Controller Modes
* **RotorNet Cyclic Mode** (continuously cycles matchings $A \rightarrow B \rightarrow C$ every `1000 ms`):
  ```bash
  python3 optical_controller.py --rotor --slot-ms 1000 --reconfig-ms 5.0
  ```
* **HTTP Control Plane Server** (allows worker nodes or an inference scheduler to trigger reconfigurations over HTTP):
  ```bash
  python3 optical_controller.py --serve --port 8080
  # From any worker node:
  curl "http://10.10.1.254:8080/reconfigure?state=C&reconfig_ms=5"
  ```

---

## Part 3: Real Disaggregated Prefill/Decode Inference Benchmark (`P + D` GPUs)

Once `setup_cluster.sh` and `verify_cluster.sh` pass, you can run real **`P`-Prefill + `D`-Decode** LLM inference workloads (`2P+2D`, `4P+4D`, `2P+4D`, `4P+2D`) across your GPU nodes (`node0`–`node{P-1}` = Prefill; `node{P}`–`node{P+D-1}` = Decode) and compare **Total Job Time**, **Total / Proactive / Stalled Reconfigurations**, **KV Handoff Delay**, **First ITL**, **TTFT**, **TPOT**, and **TTLT / E2E** across `ocs_naive`, `ocs_smart`, and `eps`.

### Architecture & Isolation
* **Control Plane (`eno1` management IPs):** `coordinator.py` runs on `optical-switch` (stdlib Python only, no GPU libs needed), dispatches tokenized prompts to Prefill workers (`node0`–`node{P-1}`), tracks Decode loads across `node{P}`–`node{P+D-1}`, and programs OVS `br-ocs`.
* **Optical Data Plane (`10.10.1.1`–`10.10.1.{P+D}` over `br-ocs`):** `prefill_worker.py` stacks all FP16 `past_key_values` tensors into a contiguous buffer and streams raw bytes directly over TCP to `decode_worker.py`, physically traversing `optical-switch`. Surgical per-port OpenFlow updates (`apply_circuit_delta`) ensure reconfiguring one `(P, D)` pair never drops packets on other active circuits.
* **Policies Compared:**
  * **`ocs_naive` (`LOAD` + `greedy`, "Greedy"):** Picks the strictly least-loaded Decode GPU (round-robin tie-break, ignoring optical circuit state) and greedily flips ports whenever idle—exposing mirror thrashing and handoff stalls.
  * **`ocs_smart` (`CIRCUIT` + `wait`, "OdisCS"):** Reuses active or already-reserved optical circuits whenever `load[d] <= min_load + load_tolerance` (default `2`; configurable via `--load-tolerance`, e.g., `0` for decode-heavy `2P+4D` runs) and uses a non-preemptive background Circuit Controller to execute mirror rotations **during GPU prefill** without interrupting active or earlier-reserved circuits.
  * **`eps` (Electrical Packet Switch Baseline):** Sets OVS `br-ocs` to all-to-all `actions=NORMAL` (`0 ms` mirror delay) and routes to the least-loaded Decode worker.

### Hardware Safeguards for Wisconsin `c240g5` (12 GB Tesla P100, Pascal `sm_60`)
* Runs in **`torch.float16`** (`sm_60` lacks native `bfloat16`) inside `torch.inference_mode()`.
* Uses a **single-stream GPU Decode queue** per Decode worker (decoupled from the optical TCP receiver thread) so 12 GB VRAM never OOMs while keeping Prefill, KV transfer, and Decode pipelined.
* Automatically mounts CloudLab's spare storage at `/mydata` (`mkextrafs.pl /mydata`) when root `/` has `< 20 GB` free and sets `HF_HOME=/mydata/hf_cache` so downloading the default **`Qwen/Qwen2.5-3B-Instruct`** (~6.2 GB FP16) never fills the 16 GB root partition.

### Running the Benchmark (From the Repository Root)

1. **Default run (`Qwen/Qwen2.5-3B-Instruct`, `50 ms` reconfig, 20 requests per mode):**
   ```bash
   bash CloudLabScripts/run_disagg_benchmark.sh --env CloudLabScripts/cluster_hosts.env
   ```
   *(Or pass the 5 `<username>@<hostname>` targets positionally in order `switch node0 node1 node2 node3`, just like `setup_cluster.sh`.)*

2. **Override the model, sweep multiple `reconfig_ms` values, or keep workers warm between runs:**
   ```bash
   # Use a smaller model (1.5B) and sweep 10, 20, 50, 100 ms mirror delays
   bash CloudLabScripts/run_disagg_benchmark.sh \
       --env CloudLabScripts/cluster_hosts.env \
       --model Qwen/Qwen2.5-1.5B-Instruct \
       --reconfig-ms-list 10,20,50,100 \
       --num-requests 20 \
       --keep-workers

   # Stop background worker processes when finished (--keep-workers leaves them loaded)
   bash CloudLabScripts/run_disagg_benchmark.sh \
       --env CloudLabScripts/cluster_hosts.env \
       --stop-workers
   ```

3. **Running 4P+4D and Asymmetric Ratios (`2P+4D`, `4P+2D`) on an 8-Worker (9-Node) Cluster:**
   * When instantiating [`optical_profile.py`](./optical_profile.py) on CloudLab, set `num_workers = 8` (1 `c220g5` switch + 8 `c240g5` GPU workers) and list `NODE0_HOST`–`NODE7_HOST` in `CloudLabScripts/cluster_hosts.env`.
   * Run `setup_cluster.sh` and `verify_cluster.sh` once; then run any symmetric or asymmetric `P+D` ratio on the same booted cluster via `--topology <PxD>` (or `--num-prefill P --num-decode D`):
   ```bash
   # Single topology run (e.g., 4P+4D, 2P+4D, 4P+2D, or 2P+2D)
   bash CloudLabScripts/run_disagg_benchmark.sh \
       --env CloudLabScripts/cluster_hosts.env \
       --topology 4x4 \
       --model Qwen/Qwen2.5-3B-Instruct \
       --num-requests 300 --min-new-tokens 4 --max-new-tokens 8 \
       --reconfig-ms-list 1,5,10,20,50,100

   # Or run an entire multi-topology suite (4P+4D, 2P+4D, 4P+2D) back-to-back
   bash CloudLabScripts/run_topology_suite.sh \
       --env CloudLabScripts/cluster_hosts.env \
       --topologies 4x4,2x4,4x2 \
       --model Qwen/Qwen2.5-3B-Instruct \
       --num-requests 300 --min-new-tokens 4 --max-new-tokens 8 \
       --reconfig-ms-list 1,5,10,20,50,100
   ```

4. **Outputs & Results Figure Generation:**
   * Benchmark runs are automatically downloaded to `results_cloudlab/<timestamp>_<P>P<D>D/` (`summary_comparison.md`, `summary_comparison.csv`, and per-request `requests_<mode>_<reconfig>ms.csv`).
   * To regenerate the hardware results figures (`results_cloudlab/poster_figures/*.png` and `*.pdf`):
     ```bash
     python3 CloudLabScripts/plot_poster_figures.py
     ```

---

## Part 4: Key References, Papers & Open-Source Codebases

Below are the foundational research projects and open-source repositories that simulate or emulate reconfigurable optical switches for data centers and ML systems:

### 1. **OpenOptics** *(Plug-and-Play Optical DCN Emulation Framework)*
* **Repositories:**
  * [`https://github.com/mpi-ncs/openoptics`](https://github.com/mpi-ncs/openoptics)
  * [`https://github.com/MachineLearningSystem/25SIGCOMM-openoptics`](https://github.com/MachineLearningSystem/25SIGCOMM-openoptics)
* **What it contains:**
  * A complete Python + P4 (BMv2 / Mininet and Intel Tofino) framework for emulating optical data center networks.
  * Lets you define time-sliced or demand-driven optical circuit schedules in ~10 lines of Python, complete with a prebuilt Docker container (`ymlei/openoptics:latest`), routing modes (direct vs. multi-hop), and a web monitoring dashboard.

### 2. **TopoOpt** *(USENIX NSDI 2023 — MIT & Microsoft Research)*
* **Paper:** *"TopoOpt: Co-optimizing Network Topology and Parallelization Strategy for Distributed Training Jobs"* ([NSDI '23 Paper](https://www.usenix.org/conference/nsdi23/presentation/wang-weiyang))
* **Repository:** [`https://github.com/TopoOpt/TopoOpt`](https://github.com/TopoOpt/TopoOpt)
* **What it contains:**
  * Algorithms (`Totient`) that jointly optimize ML parallelization (data, tensor, and pipeline parallelism) and the underlying optical circuit switch permutation matchings.
  * Testbed scripts showing how to emulate an Optical Circuit Switch on electrical/programmable switches by enforcing 1-to-1 port matchings and injecting a configurable reconfiguration blackout delay ($15\,\mu\text{s}$ to $10\text{ ms}$) when switching topologies.

### 3. **RotorNet & Opera** *(UC San Diego — ACM SIGCOMM 2017 & USENIX NSDI 2020)*
* **Papers:**
  * *"RotorNet: A Scalable, Low-complexity, Optical Datacenter Network"* (SIGCOMM '17)
  * *"Opera: Expanding across time to deliver bandwidth efficiency and low latency"* (NSDI '20)
* **Repositories:**
  * [`https://github.com/TritonNetworking/opera-sim`](https://github.com/TritonNetworking/opera-sim)
  * [`https://github.com/TritonNetworking/rotornet`](https://github.com/TritonNetworking/rotornet)
* **What they contain:**
  * Flow- and packet-level simulators (`htsim`-based) for cyclic time-division optical switches that rotate continuously through predefined permutation matchings without waiting for centralized demand calculation.
  * Shows how low-latency packets can route over multi-hop instantaneous expander graphs while bulk data waits for direct single-hop optical circuits.

### 4. **Google Jupiter Evolve (Palomar OCS) & TPU v4 Optical Supercomputer** *(ACM SIGCOMM 2022 & ISCA 2023)*
* **Papers:**
  * *"Jupiter Evolve: Transforming Google's Datacenter Network via Optical Circuit Switches and Software-Defined Networking"* (SIGCOMM '22)
  * *"TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings"* (ISCA '23)
* **What they contain:**
  * Production architecture details of how Google replaces static spine switches with custom 3D MEMS Optical Circuit Switches ($136 \times 136$ ports) to dynamically reconfigure topologies between ML slices and handle disaggregated/pipeline traffic at scale.
