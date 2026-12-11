#!/usr/bin/env python3
"""
Optical Circuit Switch (OCS) Emulator Controller for CloudLab
==============================================================
Runs on the `optical-switch` node (central node in the star topology).

Supports arbitrary N-port star topologies (e.g., 4 ports for 2P+2D, 6 ports for
2P+4D / 4P+2D, 8 ports for 4P+4D, up to 32 ports).

Emulates a Layer-1 Optical Circuit Switch using Open vSwitch (OVS) direct
port-to-port cross-connect flows:
  1. Exclusive 1-to-1 Port Matchings (Permutation Matrix):
     - Named states A, B, C automatically adapt to N ports (for N=4:
       A=(0<->1, 2<->3), B=(0<->2, 1<->3), C=(0<->3, 1<->2); for N=8:
       A=(0<->1, 2<->3, 4<->5, 6<->7), B=(0<->4, 1<->5, 2<->6, 3<->7),
       C=(0<->5, 1<->6, 2<->7, 3<->4)).
     - Surgical per-circuit reconfiguration (`apply_circuit_delta`) updates only
       the ports whose mirrors actually move, preserving job isolation on all
       other active circuits without packet loss.
  2. Physical Reconfiguration Delay (T_reconfig):
     - Drops moved optical paths for `reconfig_ms` while mirrors rotate.
  3. Supports:
     - Auto-discovering all attached worker ports (`--init`)
     - One-shot CLI state switching (`--state A|B|C`)
     - Custom port pairs (`--match 0-4,1-5,2-6,3-7`)
     - Electrical Packet Switch baseline (`--eps`, `actions=NORMAL`)
     - RotorNet cyclic time-division switching (`--rotor`)
     - Control-plane HTTP REST API (`--serve`)
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlparse

BRIDGE = "br-ocs"
OVS_LOCK = threading.Lock()

# Default 4-port dictionary kept for backwards compatibility; dynamically scaled
# matchings for any even port count N are computed via `get_named_matching()`.
MATCHING_STATES = {
    "A": [(0, 1), (2, 3)],  # node0 <-> node1, node2 <-> node3
    "B": [(0, 2), (1, 3)],  # node0 <-> node2, node1 <-> node3
    "C": [(0, 3), (1, 2)],  # node0 <-> node3, node1 <-> node2
}

CURRENT_STATE = {"name": "NONE", "pairs": [], "reconfig_ms": 5.0, "num_ports": 4}


def run_cmd(cmd: str, check: bool = True, input_text: str = None) -> str:
    result = subprocess.run(
        cmd, shell=True, check=check, text=True, input=input_text, capture_output=True
    )
    return result.stdout.strip()


def discover_switch_interfaces(expected_ports: int = 0) -> list[str]:
    """
    Auto-discovers experiment interfaces on `optical-switch` matching
    `192.168.<idx>.1/` (`idx = 1..N`, connected to `node0 .. node{N-1}`).
    """
    out = run_cmd("ip -o -4 addr show", check=False)
    found_by_idx: dict[int, str] = {}
    pattern = re.compile(r"\binet\s+192\.168\.(\d+)\.1/")
    for line in out.splitlines():
        m = pattern.search(line)
        if m:
            idx = int(m.group(1))
            parts = line.split()
            if len(parts) >= 2:
                found_by_idx[idx] = parts[1]

    if expected_ports > 0:
        target_count = expected_ports
    else:
        target_count = 0
        while (target_count + 1) in found_by_idx:
            target_count += 1

    if target_count < 2:
        raise RuntimeError(
            f"Discovered only {target_count} optical interfaces (need >= 2).\n"
            f"Current interfaces:\n{out}"
        )

    ifaces = []
    for port_idx in range(1, target_count + 1):
        if port_idx not in found_by_idx:
            raise RuntimeError(
                f"Missing switch interface for 192.168.{port_idx}.1/ (port {port_idx - 1}).\n"
                f"Found indices: {sorted(found_by_idx.keys())}\nCurrent interfaces:\n{out}"
            )
        ifaces.append(found_by_idx[port_idx])
    return ifaces


def get_bridge_port_count() -> int:
    """Returns number of OpenFlow ports currently attached to `br-ocs` (fallback 4)."""
    out = run_cmd(f"sudo ovs-vsctl list-ports {BRIDGE}", check=False)
    ports = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(ports) >= 2:
        return len(ports)
    try:
        return len(discover_switch_interfaces())
    except Exception:
        return 4


def get_named_matching(state: str, num_ports: int = 0) -> list[tuple[int, int]]:
    """
    Returns named permutation matching A, B, or C for `num_ports` (even N >= 2).
    For N=4, this produces the exact classic 4-port states A, B, C.
    For N=8 (4P+4D), B connects (0<->4, 1<->5, 2<->6, 3<->7) and C shifts by 1.
    """
    state = state.upper()
    if num_ports <= 0:
        num_ports = get_bridge_port_count()
    half = num_ports // 2
    if half < 1:
        return []

    if state == "A":
        return [(2 * i, 2 * i + 1) for i in range(half)]
    if state == "B":
        return [(i, i + half) for i in range(half)]
    if state == "C":
        if half == 1:
            return [(0, 1)]
        return [(i, half + ((i + 1) % half)) for i in range(half)]
    raise ValueError(f"Unknown matching state '{state}'. Expected A, B, or C.")


def init_optical_switch(expected_ports: int = 0) -> None:
    """
    Installs Open vSwitch if needed, creates `br-ocs`, attaches all N fiber
    interfaces as OpenFlow ports 1..N, and assigns control IP 10.10.1.254/24
    to the optical switch bridge.
    """
    print("[OCS-Init] Checking Open vSwitch installation...")
    if run_cmd("which ovs-vsctl", check=False) == "":
        print("[OCS-Init] Installing openvswitch-switch...")
        run_cmd(
            "sudo DEBIAN_FRONTEND=noninteractive apt-get update && "
            "sudo DEBIAN_FRONTEND=noninteractive apt-get install -y openvswitch-switch"
        )

    ifaces = discover_switch_interfaces(expected_ports=expected_ports)
    num_ports = len(ifaces)
    print(f"[OCS-Init] Discovered {num_ports} optical ports (node0..node{num_ports - 1}): {ifaces}")

    with OVS_LOCK:
        run_cmd(f"sudo ovs-vsctl --if-exists del-br {BRIDGE}")
        run_cmd(f"sudo ovs-vsctl add-br {BRIDGE}")
        run_cmd(f"sudo ovs-vsctl set-fail-mode {BRIDGE} secure")

        for idx, iface in enumerate(ifaces):
            ofport = idx + 1
            run_cmd(
                f"sudo ovs-vsctl add-port {BRIDGE} {iface} -- "
                f"set Interface {iface} ofport_request={ofport}"
            )
            run_cmd(f"sudo ip link set {iface} up")
            run_cmd(f"sudo ip link set {iface} promisc on")
            print(f"  -> Port {idx} (node{idx}) bound to {iface} (OpenFlow port {ofport})")

        # Ensure underlying physical experiment NIC(s) have promiscuous mode enabled
        # so VLAN-multiplexed unicast frames between worker MACs are never filtered.
        link_out = run_cmd("ip -o link show", check=False)
        for line in link_out.splitlines():
            if "@" in line:
                parent_dev = line.split(":")[1].strip().split("@")[1]
                run_cmd(f"sudo ip link set {parent_dev} up promisc on", check=False)

        run_cmd(f"sudo ip link set {BRIDGE} up")
        run_cmd(f"sudo ip addr add 10.10.1.254/24 dev {BRIDGE} 2>/dev/null || true")

    CURRENT_STATE["num_ports"] = num_ports
    initial_pairs = get_named_matching("A", num_ports=num_ports)
    apply_matching(initial_pairs, reconfig_ms=0.0, state_name="A")
    print(f"[OCS-Init] Optical switch initialized with {num_ports} ports! Switch IP: 10.10.1.254")


def apply_matching(
    pairs: list[tuple[int, int]], reconfig_ms: float = 5.0, state_name: str = "CUSTOM"
) -> None:
    """
    Full-switch Optical Circuit Switch reconfiguration:
      1. Clears active cross-connects (simulating mirror blackout during rotation).
      2. Sleeps for the remaining `reconfig_ms` budget (subtracting `del-flows` overhead).
      3. Installs bidirectional Layer-1 port cross-connect rules in a single `add-flows` call.
    """
    t0 = time.perf_counter()

    t_del_start = time.perf_counter()
    with OVS_LOCK:
        run_cmd(f"sudo ovs-ofctl del-flows {BRIDGE}")
    elapsed_del_s = time.perf_counter() - t_del_start

    if reconfig_ms > 0:
        remaining_s = max(0.0, (reconfig_ms / 1000.0) - elapsed_del_s)
        if remaining_s > 0:
            time.sleep(remaining_s)

    flow_lines = []
    for p_a, p_b in pairs:
        of_a = p_a + 1
        of_b = p_b + 1
        flow_lines.append(f"priority=100,in_port={of_a},actions=output:{of_b}")
        flow_lines.append(f"priority=100,in_port={of_b},actions=output:{of_a}")

    with OVS_LOCK:
        if flow_lines:
            run_cmd(f"sudo ovs-ofctl add-flows {BRIDGE} -", input_text="\n".join(flow_lines) + "\n")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    CURRENT_STATE["name"] = state_name
    CURRENT_STATE["pairs"] = list(pairs)
    CURRENT_STATE["reconfig_ms"] = reconfig_ms

    pair_str = ", ".join(f"node{a}<->node{b}" for a, b in pairs)
    print(
        f"[OCS-Switch] State={state_name} | Circuits: [{pair_str}] "
        f"| Mirror Delay={reconfig_ms:.2f}ms (Total={elapsed_ms:.2f}ms)"
    )


def apply_circuit_delta(
    removed_ports: list[int],
    new_pairs: list[tuple[int, int]],
    full_pairs: list[tuple[int, int]] = None,
    reconfig_ms: float = 5.0,
    state_name: str = "DYNAMIC",
) -> float:
    """
    Surgical per-circuit 3D-MEMS reconfiguration:
      1. Deletes OpenFlow cross-connect rules ONLY on `removed_ports` (ports whose
         mirrors actually tilt), preserving uninterrupted line-rate traffic on all
         other active optical circuits (job isolation).
      2. Sleeps for the remaining `reconfig_ms` budget outside `OVS_LOCK`.
      3. Installs bidirectional OpenFlow cross-connects for `new_pairs`.
    Returns elapsed wall-clock milliseconds.
    """
    t0 = time.perf_counter()

    ports_to_clear = set(removed_ports)
    for p_a, p_b in new_pairs:
        ports_to_clear.add(p_a)
        ports_to_clear.add(p_b)

    t_del_start = time.perf_counter()
    if ports_to_clear:
        del_cmd = " && ".join(
            f"ovs-ofctl del-flows {BRIDGE} in_port={p + 1}"
            for p in sorted(ports_to_clear)
        )
        with OVS_LOCK:
            run_cmd(f"sudo sh -c '{del_cmd}'")
    elapsed_del_s = time.perf_counter() - t_del_start

    if reconfig_ms > 0:
        remaining_s = max(0.0, (reconfig_ms / 1000.0) - elapsed_del_s)
        if remaining_s > 0:
            time.sleep(remaining_s)

    flow_lines = []
    for p_a, p_b in new_pairs:
        of_a = p_a + 1
        of_b = p_b + 1
        flow_lines.append(f"priority=100,in_port={of_a},actions=output:{of_b}")
        flow_lines.append(f"priority=100,in_port={of_b},actions=output:{of_a}")

    if flow_lines:
        with OVS_LOCK:
            run_cmd(f"sudo ovs-ofctl add-flows {BRIDGE} -", input_text="\n".join(flow_lines) + "\n")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    CURRENT_STATE["name"] = state_name
    if full_pairs is not None:
        CURRENT_STATE["pairs"] = list(full_pairs)
    CURRENT_STATE["reconfig_ms"] = reconfig_ms

    delta_str = ", ".join(f"node{a}<->node{b}" for a, b in new_pairs)
    print(
        f"[OCS-Delta] State={state_name} | Updated: [{delta_str}] "
        f"| Mirror Delay={reconfig_ms:.2f}ms (Total={elapsed_ms:.2f}ms)"
    )
    return elapsed_ms


def apply_eps_mode() -> None:
    """
    Switches `br-ocs` to standard all-to-all Electrical Packet Switch (EPS) L2
    forwarding (`actions=NORMAL`) with 0 ms reconfiguration delay.
    """
    t0 = time.perf_counter()
    with OVS_LOCK:
        run_cmd(f"sudo ovs-ofctl del-flows {BRIDGE}")
        run_cmd(f"sudo ovs-ofctl add-flow {BRIDGE} 'priority=100,actions=NORMAL'")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    n = get_bridge_port_count()
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    CURRENT_STATE["name"] = "EPS"
    CURRENT_STATE["pairs"] = all_pairs
    CURRENT_STATE["reconfig_ms"] = 0.0
    CURRENT_STATE["num_ports"] = n
    print(f"[OCS-Switch] State=EPS (All-to-all NORMAL L2 switching across {n} ports, Total={elapsed_ms:.2f}ms)")


def parse_custom_match(match_str: str) -> list[tuple[int, int]]:
    pairs = []
    used_ports = set()
    for item in match_str.split(","):
        if not item.strip():
            continue
        a_str, b_str = item.strip().split("-")
        a, b = int(a_str), int(b_str)
        if a in used_ports or b in used_ports or a == b:
            raise ValueError(
                f"Invalid optical matching '{match_str}': each port can only connect to ONE peer at a time!"
            )
        used_ports.add(a)
        used_ports.add(b)
        pairs.append((a, b))
    return pairs


def run_rotor_loop(slot_ms: float, reconfig_ms: float) -> None:
    """
    Emulates a RotorNet / Opera cyclic optical switch that continuously rotates
    through matchings A -> B -> C -> A ...
    """
    cycle = ["A", "B", "C"]
    num_ports = get_bridge_port_count()
    print(
        f"[RotorNet] Starting cyclic optical switching ({num_ports} ports): "
        f"Slot={slot_ms}ms, Reconfig={reconfig_ms}ms (Ctrl+C to stop)"
    )
    idx = 0
    try:
        while True:
            state = cycle[idx % len(cycle)]
            pairs = get_named_matching(state, num_ports=num_ports)
            apply_matching(pairs, reconfig_ms=reconfig_ms, state_name=state)
            time.sleep(slot_ms / 1000.0)
            idx += 1
    except KeyboardInterrupt:
        print("\n[RotorNet] Stopped.")


class OCSRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/status":
            self._send_json(200, CURRENT_STATE)
            return

        if parsed.path == "/reconfigure":
            mode = params.get("mode", [""])[0].lower()
            if mode == "eps":
                apply_eps_mode()
                self._send_json(200, CURRENT_STATE)
                return
            reconfig_ms = float(params.get("reconfig_ms", [CURRENT_STATE["reconfig_ms"]])[0])
            if "state" in params:
                state = params["state"][0].upper()
                try:
                    pairs = get_named_matching(state)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                apply_matching(pairs, reconfig_ms=reconfig_ms, state_name=state)
                self._send_json(200, CURRENT_STATE)
                return
            elif "match" in params:
                try:
                    pairs = parse_custom_match(params["match"][0])
                    apply_matching(pairs, reconfig_ms=reconfig_ms, state_name="CUSTOM")
                    self._send_json(200, CURRENT_STATE)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

        self._send_json(
            404,
            {
                "endpoints": [
                    "/status",
                    "/reconfigure?mode=eps",
                    "/reconfigure?state=A&reconfig_ms=5",
                    "/reconfigure?match=0-4,1-5,2-6,3-7&reconfig_ms=5",
                ]
            },
        )

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description="CloudLab Optical Circuit Switch Emulator")
    parser.add_argument("--init", action="store_true", help="Initialize OVS optical bridge on switch node")
    parser.add_argument("--num-ports", type=int, default=0, help="Expected number of optical ports (0 = auto-discover)")
    parser.add_argument("--eps", action="store_true", help="Switch bridge to all-to-all EPS L2 NORMAL mode")
    parser.add_argument("--state", choices=["A", "B", "C"], help="Switch to predefined matching A, B, or C")
    parser.add_argument("--match", type=str, help="Custom port matching, e.g., '0-4,1-5,2-6,3-7'")
    parser.add_argument("--reconfig-ms", type=float, default=5.0, help="Mirror reconfiguration delay in ms (default: 5.0)")
    parser.add_argument("--rotor", action="store_true", help="Run RotorNet cyclic optical switching loop")
    parser.add_argument("--slot-ms", type=float, default=1000.0, help="Hold time per matching in RotorNet mode (ms)")
    parser.add_argument("--serve", action="store_true", help="Start HTTP control plane server on port 8080")
    parser.add_argument("--port", type=int, default=8080, help="HTTP control plane port (default: 8080)")

    args = parser.parse_args()

    if args.init:
        init_optical_switch(expected_ports=args.num_ports)

    if args.eps:
        apply_eps_mode()
    elif args.state:
        pairs = get_named_matching(args.state, num_ports=args.num_ports)
        apply_matching(pairs, reconfig_ms=args.reconfig_ms, state_name=args.state)
    elif args.match:
        pairs = parse_custom_match(args.match)
        apply_matching(pairs, reconfig_ms=args.reconfig_ms, state_name="CUSTOM")

    if args.rotor:
        run_rotor_loop(slot_ms=args.slot_ms, reconfig_ms=args.reconfig_ms)
    elif args.serve:
        print(f"[OCS-ControlPlane] Listening on http://0.0.0.0:{args.port} ...")
        HTTPServer(("0.0.0.0", args.port), OCSRequestHandler).serve_forever()

    if not any([args.init, args.eps, args.state, args.match, args.rotor, args.serve]):
        parser.print_help()


if __name__ == "__main__":
    main()
