# CloudLab 4-Node Switch & Optical Circuit Switch (OCS) Emulation Kit

This directory contains tools for testing 4-node GPU/CPU clusters on CloudLab and emulating a reconfigurable **Layer-1 Optical Circuit Switch (OCS)** for disaggregated inference and distributed ML (inspired by *TopoOpt*, *RotorNet*, and *Opera*).

---

## Files Included

1. **[`check_cloudlab.sh`](./check_cloudlab.sh)**
   * Automated discovery and connectivity script for standard 4-node CloudLab experiments (e.g., `pytorch-cluster` or `small-lan`).
   * Discovers all node LAN IPs, tests node-to-node switch RTT via `ping`, prints the Layer-2 switch ARP/MAC table, and checks CPU/GPU hardware.
2. **[`optical_profile.py`](./optical_profile.py)**
   * Custom CloudLab `geni-lib` profile that provisions **5 bare-metal nodes** in a star topology:
     * **4 Worker/GPU Nodes** (`node0`–`node3`, given optical circuit IPs `10.10.1.1`–`10.10.1.4`)
     * **1 Central Optical Switch Node** (`optical-switch`, with 4 dedicated point-to-point links and its own IP `10.10.1.254`)
3. **[`optical_controller.py`](./optical_controller.py)**
   * Runs on the `optical-switch` node to emulate physical optical cross-connects using Open vSwitch (`br-ocs`):
     * Enforces exclusive 1-to-1 port permutation matchings (`A`, `B`, `C`, or custom pairs).
     * Emulates physical MEMS mirror reconfiguration blackout delay ($T_{\text{reconfig}}$, default `5.0 ms`).
     * Supports **On-Demand CLI/HTTP switching** (*TopoOpt*-style) and **Cyclic Rotor Switching** (*RotorNet*-style).

---

## Quick Start: Emulating the Optical Switch on CloudLab

### Step 1: Create & Instantiate the Optical Switch Profile
1. On CloudLab, go to **Experiments → Create Experiment Profile**.
2. Click **Edit Source** and paste the contents of [`optical_profile.py`](./optical_profile.py).
3. Save and click **Instantiate** (choose `m510` in Utah for CPU testing, or `c240g5` in Wisconsin / `xl170` in Utah for GPUs).

### Step 2: Initialize the Optical Switch (`optical-switch` node)
Once all 5 nodes turn **Green (Ready)**, open a shell on **`optical-switch`**, copy [`optical_controller.py`](./optical_controller.py) onto it, and run:

```bash
python3 optical_controller.py --init
```

This initializes the 4 optical ports and activates **State A**:
* `node0 (10.10.1.1) <-> node1 (10.10.1.2)`
* `node2 (10.10.1.3) <-> node3 (10.10.1.4)`

### Step 3: Watch the Optical Circuits Switch Live!
1. Open a shell on **`node0`** (`10.10.1.1`) and run two pings:
   ```bash
   ping -c 2 10.10.1.2   # Succeeds! (Connected in State A)
   ping -c 2 10.10.1.3   # Fails! (No optical circuit between node0 and node2 in State A)
   ```
2. Now, on **`optical-switch`**, rotate the optical mirrors to **State B** (`node0 <-> node2` and `node1 <-> node3`) with a `5 ms` mirror switching delay:
   ```bash
   python3 optical_controller.py --state B --reconfig-ms 5.0
   ```
3. Back on **`node0`**, test again:
   ```bash
   ping -c 2 10.10.1.3   # Now Succeeds! (Optical circuit now connects node0 <-> node2)
   ping -c 2 10.10.1.2   # Now Fails!
   ```

### Optional Modes on `optical-switch`
* **RotorNet Cyclic Mode** (rotates through matchings $A \rightarrow B \rightarrow C$ every `1000 ms`):
  ```bash
  python3 optical_controller.py --rotor --slot-ms 1000 --reconfig-ms 5.0
  ```
* **HTTP Control Plane Server** (lets worker nodes request topology changes via the switch's IP):
  ```bash
  python3 optical_controller.py --serve --port 8080
  # From any worker node or controller:
  curl "http://optical-switch:8080/reconfigure?state=C&reconfig_ms=5"
  ```
