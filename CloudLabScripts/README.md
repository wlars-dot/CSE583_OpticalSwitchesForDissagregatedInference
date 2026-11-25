# CloudLab 4-Node Switch & Optical Circuit Switch (OCS) Emulation Kit

This directory contains scripts, CloudLab profiles, and documentation for:
1. **Starting and verifying a 4-node switch experiment on CloudLab** (obtaining control & switch LAN IP addresses, verifying L2 switch forwarding, and comparing CPU vs. GPU nodes).
2. **Emulating a Layer-1 Optical Circuit Switch (OCS)** on CloudLab for disaggregated inference and distributed ML workloads.
3. **Reference papers and open-source repositories** for reconfigurable optical data center networks.

---

## Files Included

* **[`check_cloudlab.sh`](./check_cloudlab.sh)**
  * Automated discovery and connectivity script for 4-node CloudLab experiments (`pytorch-cluster` or `small-lan`).
  * Discovers all node LAN IPs from `/etc/hosts`, tests node-to-node switch RTT via `ping`, prints the Layer-2 switch ARP/MAC forwarding table (`ip -4 neigh show`), and inventories each node's CPU/GPU hardware.
* **[`setup_cluster.sh`](./setup_cluster.sh)**
  * Automated setup script (run from your laptop; Bash 3.2+ / macOS compatible) for the 5-node CloudLab GPU + Optical Switch topology.
  * Deploys and initializes `optical_controller.py` on `optical-switch`, installs `nvidia-driver-535-server` (and reboots if needed) on `node0`–`node3`, configures `10.10.1.1`–`10.10.1.4` + `/etc/hosts`, and installs Pascal (`sm_60`) compatible `torch==2.5.1` (`cu121`) + `transformers`.
* **[`verify_cluster.sh`](./verify_cluster.sh)**
  * Automated end-to-end verification script (run from your laptop; Bash 3.2+ / macOS compatible) checking `optical-switch` health, worker optical IPs, `nvidia-smi`, PyTorch CUDA matmul, and live optical circuit switching across States A, B, and C.
* **[`cluster_hosts.env.example`](./cluster_hosts.env.example)**
  * Template for saving your 5 CloudLab `<username>@<hostname>` targets from **List View** so you can run `setup_cluster.sh` and `verify_cluster.sh` with `--env cluster_hosts.env`.
* **[`optical_profile.py`](./optical_profile.py)**
  * Custom CloudLab `geni-lib` profile that provisions **5 bare-metal nodes** in a star topology:
    * **4 Worker/GPU Nodes** (`node0`–`node3`, given optical circuit IPs `10.10.1.1`–`10.10.1.4`)
    * **1 Central Optical Switch Node** (`optical-switch`, with 4 dedicated point-to-point fiber links and its own IP `10.10.1.254`)
* **[`optical_controller.py`](./optical_controller.py)**
  * Runs on the `optical-switch` node to emulate physical optical cross-connects using Open vSwitch (`br-ocs`):
    * Enforces exclusive 1-to-1 port permutation matchings (`A`, `B`, `C`, or custom pairs).
    * Emulates physical MEMS mirror reconfiguration blackout delay ($T_{\text{reconfig}}$, default `5.0 ms`).
    * Supports **On-Demand CLI/HTTP switching** (*TopoOpt*-style) and **Cyclic Rotor Switching** (*RotorNet*-style).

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
1. In CloudLab, go to **Experiments $\rightarrow$ Create Experiment Profile**.
2. Click **Edit Source**, paste the contents of [`optical_profile.py`](./optical_profile.py), and save the profile.
3. Click **Instantiate** to launch the 5-node star topology (`node0`–`node3` wired via 4 point-to-point links into `optical-switch`).

### Automated Setup & Verification (From Your Laptop)
Once all 5 nodes are **Ready (Green)** and your SSH key is registered under **Username $\rightarrow$ Manage SSH Keys** in CloudLab, you can automate the entire switch + GPU driver + PyTorch (`2.5.1+cu121` for Pascal `sm_60`) setup and verification from the **repository root**:

* **Where to find `<username>` and `<hostname>`:** Open your running CloudLab experiment page $\rightarrow$ click the **List View** tab $\rightarrow$ look at the **SSH command** column (`ssh <username>@<hostname>`). Copy the `<username>@<hostname>` part for `optical-switch` and `node0`–`node3`.

1. **Option A — Pass all 5 SSH targets directly in `<username>@<hostname>` format** (in exact order `switch node0 node1 node2 node3`):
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
   # Edit CloudLabScripts/cluster_hosts.env with your 5 <username>@<hostname> strings from List View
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

## Part 3: Key References, Papers & Open-Source Codebases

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
