#!/usr/bin/env python3
"""
Optical Circuit Switch (OCS) Emulator Controller for CloudLab
==============================================================
Runs on the `optical-switch` node (5th node in the star topology).

Emulates a Layer-1 Optical Circuit Switch using Open vSwitch (OVS) direct
port-to-port cross-connect flows:
  1. Exclusive 1-to-1 Port Matchings (Permutation Matrix):
     - State A: (Port 0 <-> Port 1) and (Port 2 <-> Port 3)
     - State B: (Port 0 <-> Port 2) and (Port 1 <-> Port 3)
     - State C: (Port 0 <-> Port 3) and (Port 1 <-> Port 2)
  2. Physical Reconfiguration Delay (T_reconfig):
     - Drops all optical paths for `reconfig_ms` (e.g., 5 ms) while mirrors
       rotate to the new permutation matching.
  3. Supports:
     - One-shot CLI state switching (`--state A`)
     - Custom port pairs (`--match 0-1,2-3`)
     - RotorNet cyclic time-division switching (`--rotor`)
     - Control-plane HTTP REST API (`--serve`) so worker nodes can trigger
       topology reconfigurations over the switch's IP address.
"""

import argparse
import json
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

BRIDGE = "br-ocs"

# Standard 4-Port Optical Permutation Matchings (0-indexed ports: 0..3 -> OVS ports 1..4)
MATCHING_STATES = {
    "A": [(0, 1), (2, 3)],  # node0 <-> node1, node2 <-> node3
    "B": [(0, 2), (1, 3)],  # node0 <-> node2, node1 <-> node3
    "C": [(0, 3), (1, 2)],  # node0 <-> node3, node1 <-> node2
}

CURRENT_STATE = {"name": "NONE", "pairs": [], "reconfig_ms": 5.0}


def run_cmd(cmd: str, check: bool = True, input_text: str = None) -> str:
    result = subprocess.run(
        cmd, shell=True, check=check, text=True, input=input_text, capture_output=True
    )
    return result.stdout.strip()


def discover_switch_interfaces() -> list[str]:
    """
    Discovers the 4 experiment interfaces on optical-switch corresponding to
    192.168.1.1 .. 192.168.4.1 (connected to node0 .. node3).
    """
    ifaces = []
    out = run_cmd("ip -o -4 addr show", check=False)
    for port_idx in range(1, 5):
        target_ip = f"192.168.{port_idx}.1/"
        matched_iface = None
        for line in out.splitlines():
            if target_ip in line:
                parts = line.split()
                matched_iface = parts[1]
                break
        if not matched_iface:
            raise RuntimeError(
                f"Could not find switch interface for {target_ip} (port {port_idx - 1}).\n"
                f"Current interfaces:\n{out}"
            )
        ifaces.append(matched_iface)
    return ifaces


def init_optical_switch() -> None:
    """
    Installs Open vSwitch if needed, creates `br-ocs`, attaches the 4 fiber
    interfaces as OpenFlow ports 1..4, and assigns control IP 10.10.1.254/24
    to the optical switch bridge.
    """
    print("[OCS-Init] Checking Open vSwitch installation...")
    if run_cmd("which ovs-vsctl", check=False) == "":
        print("[OCS-Init] Installing openvswitch-switch...")
        run_cmd("sudo apt-get update && sudo apt-get install -y openvswitch-switch")

    ifaces = discover_switch_interfaces()
    print(f"[OCS-Init] Discovered 4 optical ports (node0..node3): {ifaces}")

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

    # Also ensure the underlying physical experiment NIC(s) have promiscuous mode
    # enabled so VLAN-multiplexed unicast frames between worker MACs are never filtered.
    link_out = run_cmd("ip -o link show", check=False)
    for line in link_out.splitlines():
        if "@" in line:
            parent_dev = line.split(":")[1].strip().split("@")[1]
            run_cmd(f"sudo ip link set {parent_dev} up promisc on", check=False)

    # Give the optical switch bridge its own IP address on the 10.10.1.0/24 subnet
    run_cmd(f"sudo ip link set {BRIDGE} up")
    run_cmd(f"sudo ip addr add 10.10.1.254/24 dev {BRIDGE} 2>/dev/null || true")

    # Apply initial Matching State A
    apply_matching(MATCHING_STATES["A"], reconfig_ms=0.0, state_name="A")
    print("[OCS-Init] Optical switch initialized! Switch IP: 10.10.1.254")


def apply_matching(
    pairs: list[tuple[int, int]], reconfig_ms: float = 5.0, state_name: str = "CUSTOM"
) -> None:
    """
    Emulates an Optical Circuit Switch reconfiguration:
      1. Clears active cross-connects (simulating mirror blackout during rotation).
      2. Sleeps for the remaining `reconfig_ms` budget (subtracting `del-flows` overhead).
      3. Installs bidirectional Layer-1 port cross-connect rules in a single `add-flows` call.
    """
    t0 = time.perf_counter()

    # Step 1: Blackout active circuits while "mirrors rotate"
    t_del_start = time.perf_counter()
    run_cmd(f"sudo ovs-ofctl del-flows {BRIDGE}")
    elapsed_del_s = time.perf_counter() - t_del_start

    # Step 2: Physical mirror reconfiguration delay
    if reconfig_ms > 0:
        remaining_s = max(0.0, (reconfig_ms / 1000.0) - elapsed_del_s)
        if remaining_s > 0:
            time.sleep(remaining_s)

    # Step 3: Program bidirectional port-to-port cross-connects in one call
    flow_lines = []
    for p_a, p_b in pairs:
        of_a = p_a + 1
        of_b = p_b + 1
        flow_lines.append(f"priority=100,in_port={of_a},actions=output:{of_b}")
        flow_lines.append(f"priority=100,in_port={of_b},actions=output:{of_a}")

    if flow_lines:
        run_cmd(f"sudo ovs-ofctl add-flows {BRIDGE} -", input_text="\n".join(flow_lines) + "\n")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    CURRENT_STATE["name"] = state_name
    CURRENT_STATE["pairs"] = pairs
    CURRENT_STATE["reconfig_ms"] = reconfig_ms

    pair_str = ", ".join(f"node{a}<->node{b}" for a, b in pairs)
    print(
        f"[OCS-Switch] State={state_name} | Circuits: [{pair_str}] "
        f"| Mirror Delay={reconfig_ms:.2f}ms (Total={elapsed_ms:.2f}ms)"
    )


def apply_eps_mode() -> None:
    """
    Switches `br-ocs` to standard all-to-all Electrical Packet Switch (EPS) L2
    forwarding (`actions=NORMAL`) with 0 ms reconfiguration delay.
    """
    t0 = time.perf_counter()
    run_cmd(f"sudo ovs-ofctl del-flows {BRIDGE}")
    run_cmd(f"sudo ovs-ofctl add-flow {BRIDGE} 'priority=100,actions=NORMAL'")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    all_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    CURRENT_STATE["name"] = "EPS"
    CURRENT_STATE["pairs"] = all_pairs
    CURRENT_STATE["reconfig_ms"] = 0.0
    print(f"[OCS-Switch] State=EPS (All-to-all NORMAL L2 switching, Total={elapsed_ms:.2f}ms)")


def parse_custom_match(match_str: str) -> list[tuple[int, int]]:
    pairs = []
    used_ports = set()
    for item in match_str.split(","):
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
    print(
        f"[RotorNet] Starting cyclic optical switching: Slot={slot_ms}ms, Reconfig={reconfig_ms}ms (Ctrl+C to stop)"
    )
    idx = 0
    try:
        while True:
            state = cycle[idx % len(cycle)]
            apply_matching(MATCHING_STATES[state], reconfig_ms=reconfig_ms, state_name=state)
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
                if state not in MATCHING_STATES:
                    self._send_json(400, {"error": f"Unknown state {state}. Choose A, B, or C."})
                    return
                apply_matching(MATCHING_STATES[state], reconfig_ms=reconfig_ms, state_name=state)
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
                    "/reconfigure?match=0-2,1-3&reconfig_ms=5",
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
    parser.add_argument("--eps", action="store_true", help="Switch bridge to all-to-all EPS L2 NORMAL mode")
    parser.add_argument("--state", choices=["A", "B", "C"], help="Switch to predefined matching A, B, or C")
    parser.add_argument("--match", type=str, help="Custom port matching, e.g., '0-1,2-3'")
    parser.add_argument("--reconfig-ms", type=float, default=5.0, help="Mirror reconfiguration delay in ms (default: 5.0)")
    parser.add_argument("--rotor", action="store_true", help="Run RotorNet cyclic optical switching loop")
    parser.add_argument("--slot-ms", type=float, default=1000.0, help="Hold time per matching in RotorNet mode (ms)")
    parser.add_argument("--serve", action="store_true", help="Start HTTP control plane server on port 8080")
    parser.add_argument("--port", type=int, default=8080, help="HTTP control plane port (default: 8080)")

    args = parser.parse_args()

    if args.init:
        init_optical_switch()

    if args.eps:
        apply_eps_mode()
    elif args.state:
        apply_matching(MATCHING_STATES[args.state], reconfig_ms=args.reconfig_ms, state_name=args.state)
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
