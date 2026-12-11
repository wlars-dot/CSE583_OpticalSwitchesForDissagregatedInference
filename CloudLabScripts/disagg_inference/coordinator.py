#!/usr/bin/env python3
"""
Coordinator & Workload Driver for P-Prefill + D-Decode Disaggregated Inference over OCS
=======================================================================================
Runs on the `optical-switch` node using Python 3 stdlib + `optical_controller`
(no GPU/PyTorch packages required on the switch node).

Supports arbitrary `P` Prefill + `D` Decode topologies:
  - Symmetric:  `2P+2D` (default 5-node cluster), `4P+4D` (9-node cluster)
  - Asymmetric: `2P+4D`, `4P+2D`, or any `P >= 1, D >= 1`

Compares up to three fabrics/controllers on identical tokenized workloads:
  - `ocs_naive`: LOAD routing (strictly least-loaded Decode worker, round-robin
    tie-break, oblivious to switch state) + greedy port switching (preempts
    untransferred circuits whenever ports are idle).
  - `ocs_smart` (OdisCS): CIRCUIT-aware routing (reuses active/reserved optical
    circuit within `--load-tolerance`, coalesces asymmetric bursts) +
    non-preemptive `wait` reservation controller that overlaps mirror rotations
    with GPU prefill without disrupting active or earlier-reserved circuits.
  - `eps`: Electrical Packet Switch baseline (`actions=NORMAL`, 0 ms reconfig).
"""

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
import random
import statistics
import sys
import threading
import time
from typing import Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
for p in (SCRIPT_DIR, PARENT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import http_get_json, http_post_json, read_json_body, send_json_response
import optical_controller

SAMPLE_PROMPTS = [
    (
        "Explain how optical circuit switches work in modern AI data center "
        "networks, focusing on MEMS mirrors, reconfiguration latency, and "
        "why prefill/decode disaggregation benefits from circuit reuse. "
    ),
    (
        "Compare tensor parallelism, pipeline parallelism, and prefill-decode "
        "disaggregation for serving large language models across multiple GPUs "
        "connected over a high-bandwidth fabric. "
    ),
    (
        "Analyze the tradeoff between electrical packet switches and optical "
        "circuit switches when transferring gigabytes of key-value cache state "
        "between compute nodes under heavy concurrent request arrival rates. "
    ),
    (
        "Describe how non-preemptive port scheduling and load-tolerant circuit "
        "routing prevent mirror thrashing and reduce tail inter-token latency "
        "in disaggregated LLM inference clusters. "
    ),
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


class DisaggCoordinator:
    def __init__(
        self,
        coord_url: str,
        prefill_urls: list[str],
        decode_urls: list[str],
        decode_optical_ips: list[str],
        decode_optical_port: int,
        prefill_ports: Optional[list[int]] = None,
        decode_ports: Optional[list[int]] = None,
        load_tolerance: int = 2,
        prefill_concurrency: int = 2,
        dry_run_switch: bool = False,
    ) -> None:
        self.coord_url = coord_url.rstrip("/")
        self.prefill_urls = [u.rstrip("/") for u in prefill_urls]
        self.decode_urls = [u.rstrip("/") for u in decode_urls]
        self.decode_optical_ips = list(decode_optical_ips)
        self.decode_optical_port = int(decode_optical_port)

        self.num_prefill = len(self.prefill_urls)
        self.num_decode = len(self.decode_urls)
        if self.num_prefill < 1 or self.num_decode < 1:
            raise ValueError("Must provide at least 1 Prefill URL and 1 Decode URL.")
        if len(self.decode_optical_ips) != self.num_decode:
            raise ValueError(
                f"Expected {self.num_decode} decode optical IPs, got {len(self.decode_optical_ips)}."
            )

        if prefill_ports is None:
            self.prefill_ports = list(range(self.num_prefill))
        else:
            self.prefill_ports = [int(x) for x in prefill_ports]

        if decode_ports is None:
            self.decode_ports = list(
                range(self.num_prefill, self.num_prefill + self.num_decode)
            )
        else:
            self.decode_ports = [int(x) for x in decode_ports]

        if len(self.prefill_ports) != self.num_prefill:
            raise ValueError("prefill_ports length must match prefill_urls length.")
        if len(self.decode_ports) != self.num_decode:
            raise ValueError("decode_ports length must match decode_urls length.")
        if set(self.prefill_ports) & set(self.decode_ports):
            raise ValueError(
                f"prefill_ports {self.prefill_ports} and decode_ports {self.decode_ports} overlap!"
            )

        self.load_tolerance = int(load_tolerance)
        self.prefill_concurrency = int(prefill_concurrency)
        self.dry_run_switch = bool(dry_run_switch)

        self.cond = threading.Condition()
        self.mode = "ocs_smart"
        self.reconfig_ms = 50.0
        self.reconfig_count = 0
        self.proactive_reconfig_count = 0

        # Active physical OCS circuit state: prefill_conn[p] == d <=> decode_conn[d] == p
        self.prefill_conn: list[Optional[int]] = [None] * self.num_prefill
        self.decode_conn: list[Optional[int]] = [None] * self.num_decode

        self.port_transferring_p: list[bool] = [False] * self.num_prefill
        self.port_transferring_d: list[bool] = [False] * self.num_decode
        self.port_reconfiguring_p: list[bool] = [False] * self.num_prefill
        self.port_reconfiguring_d: list[bool] = [False] * self.num_decode

        # Ordered non-preemptive reservations for ocs_smart
        self.next_seq: int = 1
        self.reservations: list[dict] = []
        self.reservations_by_req: dict[str, dict] = {}

        self.decode_load: list[int] = [0] * self.num_decode
        self.rr_counter: int = 0

        self.req_records: dict[str, dict] = {}
        self.expected_requests = 0
        self.completed_requests = 0
        self.all_done_event = threading.Event()
        self.last_all_done_ts = 0.0

        self._shutdown = False
        self._res_daemon = threading.Thread(
            target=self._reservation_controller_loop, daemon=True
        )
        self._res_daemon.start()

    def shutdown(self) -> None:
        with self.cond:
            self._shutdown = True
            self.cond.notify_all()

    def _current_ovs_pairs_locked(self) -> list[tuple[int, int]]:
        pairs = []
        for p, d in enumerate(self.prefill_conn):
            if d is not None:
                pairs.append((self.prefill_ports[p], self.decode_ports[d]))
        return pairs

    def _format_circuit_summary_locked(self) -> str:
        if self.mode == "eps":
            return "EPS"
        parts = [
            f"P{p}<->D{d}"
            for p, d in enumerate(self.prefill_conn)
            if d is not None
        ]
        return ",".join(parts) if parts else "NONE"

    def _apply_full_fabric(
        self, is_eps: bool, ovs_pairs: list[tuple[int, int]], reconfig_ms: float
    ) -> float:
        t0 = time.perf_counter()
        if self.dry_run_switch:
            if not is_eps and reconfig_ms > 0:
                time.sleep(reconfig_ms / 1000.0)
        else:
            if is_eps:
                optical_controller.apply_eps_mode()
            else:
                optical_controller.apply_matching(
                    ovs_pairs, reconfig_ms=reconfig_ms, state_name="INIT"
                )
        return (time.perf_counter() - t0) * 1000.0

    def _apply_delta_fabric(
        self,
        removed_ovs_ports: list[int],
        new_ovs_pairs: list[tuple[int, int]],
        full_ovs_pairs: list[tuple[int, int]],
        reconfig_ms: float,
    ) -> float:
        t0 = time.perf_counter()
        if self.dry_run_switch:
            if reconfig_ms > 0:
                time.sleep(reconfig_ms / 1000.0)
        else:
            optical_controller.apply_circuit_delta(
                removed_ports=removed_ovs_ports,
                new_pairs=new_ovs_pairs,
                full_pairs=full_ovs_pairs,
                reconfig_ms=reconfig_ms,
                state_name=f"{self.num_prefill}P+{self.num_decode}D",
            )
        return (time.perf_counter() - t0) * 1000.0

    def reset_for_mode(self, mode: str, reconfig_ms: float, expected_requests: int) -> None:
        """Resets coordinator state and initializes switch fabric before a benchmark run."""
        for d_url in self.decode_urls:
            http_post_json(f"{d_url}/reset", {}, timeout=30.0)

        with self.cond:
            while any(self.port_reconfiguring_p) or any(self.port_reconfiguring_d):
                self.cond.wait(timeout=0.1)

            self.mode = mode
            self.reconfig_ms = float(reconfig_ms)
            self.reconfig_count = 0
            self.proactive_reconfig_count = 0
            self.port_transferring_p = [False] * self.num_prefill
            self.port_transferring_d = [False] * self.num_decode
            self.port_reconfiguring_p = [False] * self.num_prefill
            self.port_reconfiguring_d = [False] * self.num_decode
            self.next_seq = 1
            self.reservations = []
            self.reservations_by_req = {}
            self.decode_load = [0] * self.num_decode
            self.rr_counter = 0
            self.req_records = {}
            self.expected_requests = expected_requests
            self.completed_requests = 0
            self.all_done_event.clear()
            self.last_all_done_ts = 0.0

            if mode == "eps":
                self.prefill_conn = [None] * self.num_prefill
                self.decode_conn = [None] * self.num_decode
                self._apply_full_fabric(is_eps=True, ovs_pairs=[], reconfig_ms=0.0)
            else:
                k = min(self.num_prefill, self.num_decode)
                self.prefill_conn = [i if i < k else None for i in range(self.num_prefill)]
                self.decode_conn = [i if i < k else None for i in range(self.num_decode)]
                init_pairs = self._current_ovs_pairs_locked()
                self._apply_full_fabric(is_eps=False, ovs_pairs=init_pairs, reconfig_ms=0.0)

            self.cond.notify_all()

    def _select_least_loaded_decode_locked(self) -> int:
        """Circuit-oblivious LOAD selection with round-robin tie-breaking across all D workers."""
        min_l = min(self.decode_load)
        start = self.rr_counter % self.num_decode
        self.rr_counter += 1
        for offset in range(self.num_decode):
            cand = (start + offset) % self.num_decode
            if self.decode_load[cand] == min_l:
                return cand
        return 0

    def _effective_prefill_owner_of_decode_locked(self, d: int) -> Optional[int]:
        """Returns which Prefill worker will own Decode port `d` after queued reservations."""
        for res in reversed(self.reservations):
            if res["d"] == d:
                return res["p"]
        return self.decode_conn[d]

    def _effective_decode_target_of_prefill_locked(self, p: int) -> Optional[int]:
        """Returns Decode worker most recently reserved by `p`, or its active physical circuit."""
        for res in reversed(self.reservations):
            if res["p"] == p:
                return res["d"]
        return self.prefill_conn[p]

    def _select_smart_decode_locked(self, prefill_id: int) -> int:
        """
        OdisCS circuit-aware Decode selection across symmetric & asymmetric P+D pools:
          1. Reuse active or already-reserved `(prefill_id, d)` circuit if `prefill_id`
             is still the scheduled owner of `d` and `decode_load[d] <= min_load + load_tolerance`.
          2. Otherwise, among Decode workers within `min_load + load_tolerance`, prefer:
             - Unconnected Decode ports with zero pending reservations (e.g., free D2/D3 in 2P+4D)
             - Fewest pending reservations on `d`, then lowest `decode_load[d]`, with round-robin tie-break.
        """
        min_l = min(self.decode_load)
        max_allowed = min_l + self.load_tolerance

        preferred_d = self._effective_decode_target_of_prefill_locked(prefill_id)
        if (
            preferred_d is not None
            and self.decode_load[preferred_d] <= max_allowed
            and self._effective_prefill_owner_of_decode_locked(preferred_d) == prefill_id
        ):
            self.rr_counter += 1
            return preferred_d

        pending_on_d = [0] * self.num_decode
        for res in self.reservations:
            pending_on_d[res["d"]] += 1

        start = self.rr_counter % self.num_decode
        self.rr_counter += 1

        best_d = 0
        best_key = None
        for offset in range(self.num_decode):
            d = (start + offset) % self.num_decode
            load_d = self.decode_load[d]
            over_tol = 0 if load_d <= max_allowed else 1
            # Tier 0: completely unattached & unreserved Decode port (zero disruption to other Prefills)
            is_free_port = 0 if (self.decode_conn[d] is None and pending_on_d[d] == 0) else 1
            key = (over_tol, is_free_port, load_d, pending_on_d[d], offset)
            if best_key is None or key < best_key:
                best_key = key
                best_d = d
        return best_d

    def _affected_ports_locked(
        self, p: int, d: int
    ) -> tuple[set[int], set[int], list[tuple[int, int]]]:
        """
        Computes affected Prefill/Decode port indices and new logical (p, d) pairs
        when reconfiguring the OCS to connect `p <-> d`.
        If both `p` had an old partner `old_d` and `d` had an old partner `old_p`,
        cross-pairs `(old_p, old_d)` in the same mirror rotation to maintain a
        maximal `min(P, D)` circuit matching (identical to State B <-> C on 2P+2D).
        """
        old_d = self.prefill_conn[p]
        old_p = self.decode_conn[d]
        aff_p = {p}
        aff_d = {d}
        if old_p is not None:
            aff_p.add(old_p)
        if old_d is not None:
            aff_d.add(old_d)

        new_pairs = [(p, d)]
        if old_p is not None and old_d is not None and old_p != p and old_d != d:
            new_pairs.append((old_p, old_d))
        return aff_p, aff_d, new_pairs

    def _ports_idle_locked(self, aff_p: set[int], aff_d: set[int]) -> bool:
        for ap in aff_p:
            if self.port_transferring_p[ap] or self.port_reconfiguring_p[ap]:
                return False
        for ad in aff_d:
            if self.port_transferring_d[ad] or self.port_reconfiguring_d[ad]:
                return False
        return True

    def _begin_reconfig_locked(
        self, aff_p: set[int], aff_d: set[int], new_logical_pairs: list[tuple[int, int]]
    ) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
        """
        Marks `aff_p` and `aff_d` as reconfiguring, detaches their old logical links,
        and returns `(removed_ovs_ports, new_ovs_pairs, projected_full_ovs_pairs)`.
        Caller must hold `self.cond`.
        """
        for ap in aff_p:
            self.port_reconfiguring_p[ap] = True
            od = self.prefill_conn[ap]
            if od is not None:
                self.prefill_conn[ap] = None
                self.decode_conn[od] = None
        for ad in aff_d:
            self.port_reconfiguring_d[ad] = True
            op = self.decode_conn[ad]
            if op is not None:
                self.decode_conn[ad] = None
                self.prefill_conn[op] = None

        removed_ovs = [self.prefill_ports[ap] for ap in aff_p] + [
            self.decode_ports[ad] for ad in aff_d
        ]
        new_ovs = [
            (self.prefill_ports[pa], self.decode_ports[db])
            for pa, db in new_logical_pairs
        ]

        projected_full = list(self._current_ovs_pairs_locked()) + list(new_ovs)
        return removed_ovs, new_ovs, projected_full

    def _finish_reconfig_locked(
        self,
        aff_p: set[int],
        aff_d: set[int],
        new_logical_pairs: list[tuple[int, int]],
        proactive: bool,
    ) -> None:
        for pa, db in new_logical_pairs:
            self.prefill_conn[pa] = db
            self.decode_conn[db] = pa
        for ap in aff_p:
            self.port_reconfiguring_p[ap] = False
        for ad in aff_d:
            self.port_reconfiguring_d[ad] = False
        self.reconfig_count += 1
        if proactive:
            self.proactive_reconfig_count += 1
        self.cond.notify_all()

    def _run_async_reconfig(
        self,
        aff_p: set[int],
        aff_d: set[int],
        new_logical_pairs: list[tuple[int, int]],
        removed_ovs: list[int],
        new_ovs: list[tuple[int, int]],
        projected_full: list[tuple[int, int]],
        reconfig_ms: float,
        proactive: bool,
    ) -> None:
        try:
            self._apply_delta_fabric(removed_ovs, new_ovs, projected_full, reconfig_ms)
        finally:
            with self.cond:
                self._finish_reconfig_locked(aff_p, aff_d, new_logical_pairs, proactive=proactive)

    def _reservation_controller_loop(self) -> None:
        """
        Background non-preemptive Circuit Controller for `ocs_smart` (OdisCS).
        Whenever a reservation `(p, d)` needs a mirror rotation and all older
        reservations (`seq < cand.seq`) on the affected ports have completed and
        released their circuits, launches the mirror rotation immediately—overlapping
        reconfiguration latency with ongoing GPU prefill computation.
        """
        while True:
            to_launch = []
            with self.cond:
                while not self._shutdown:
                    if self.mode == "ocs_smart":
                        to_launch = self._find_ready_reservations_locked()
                        if to_launch:
                            break
                    self.cond.wait(timeout=0.2)

                if self._shutdown:
                    return

                reconf_ms = self.reconfig_ms
                launched_specs = []
                for aff_p, aff_d, new_pairs, proactive in to_launch:
                    removed_ovs, new_ovs, proj_full = self._begin_reconfig_locked(
                        aff_p, aff_d, new_pairs
                    )
                    launched_specs.append(
                        (aff_p, aff_d, new_pairs, removed_ovs, new_ovs, proj_full, proactive)
                    )

            for aff_p, aff_d, new_pairs, removed_ovs, new_ovs, proj_full, proactive in launched_specs:
                threading.Thread(
                    target=self._run_async_reconfig,
                    args=(
                        aff_p,
                        aff_d,
                        new_pairs,
                        removed_ovs,
                        new_ovs,
                        proj_full,
                        reconf_ms,
                        proactive,
                    ),
                    daemon=True,
                ).start()

    def _find_ready_reservations_locked(self) -> list[tuple[set[int], set[int], list[tuple[int, int]], bool]]:
        """
        Scans `self.reservations` in strict FIFO `seq` order and identifies any
        disjoint mirror rotations that can safely start right now without
        preempting active transfers or older reservations.
        """
        ready = []
        reserved_p_in_batch: set[int] = set()
        reserved_d_in_batch: set[int] = set()

        for idx, cand in enumerate(self.reservations):
            p = cand["p"]
            d = cand["d"]
            if self.prefill_conn[p] == d:
                continue
            if self.port_reconfiguring_p[p] or self.port_reconfiguring_d[d]:
                continue

            aff_p, aff_d, new_pairs = self._affected_ports_locked(p, d)
            if (aff_p & reserved_p_in_batch) or (aff_d & reserved_d_in_batch):
                continue
            if not self._ports_idle_locked(aff_p, aff_d):
                continue

            # Non-preemptive check: no older reservation may still rely on any port in aff_p / aff_d
            blocked_by_older = False
            for older in self.reservations[:idx]:
                if older["p"] in aff_p or older["d"] in aff_d:
                    blocked_by_older = True
                    break
            if blocked_by_older:
                continue

            proactive = not cand["at_handoff"]
            ready.append((aff_p, aff_d, new_pairs, proactive))
            reserved_p_in_batch |= aff_p
            reserved_d_in_batch |= aff_d

        return ready

    def _admit_request(self, req_id: str, prefill_id: int, spec: dict) -> int:
        """Selects target Decode worker and triggers reservation / greedy switch."""
        greedy_launch = None
        with self.cond:
            t_admitted = time.perf_counter()
            if self.mode == "eps":
                d = self._select_least_loaded_decode_locked()
                self.decode_load[d] += 1

            elif self.mode == "ocs_naive":
                d = self._select_least_loaded_decode_locked()
                self.decode_load[d] += 1

                if self.prefill_conn[prefill_id] != d:
                    aff_p, aff_d, new_pairs = self._affected_ports_locked(prefill_id, d)
                    if self._ports_idle_locked(aff_p, aff_d):
                        removed_ovs, new_ovs, proj_full = self._begin_reconfig_locked(
                            aff_p, aff_d, new_pairs
                        )
                        greedy_launch = (
                            aff_p,
                            aff_d,
                            new_pairs,
                            removed_ovs,
                            new_ovs,
                            proj_full,
                            self.reconfig_ms,
                        )

            elif self.mode == "ocs_smart":
                d = self._select_smart_decode_locked(prefill_id)
                self.decode_load[d] += 1
                res = {
                    "seq": self.next_seq,
                    "req_id": req_id,
                    "p": prefill_id,
                    "d": d,
                    "at_handoff": False,
                }
                self.next_seq += 1
                self.reservations.append(res)
                self.reservations_by_req[req_id] = res
                self.cond.notify_all()
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")

            self.req_records[req_id] = {
                "req_id": req_id,
                "mode": self.mode,
                "reconfig_ms_cfg": self.reconfig_ms,
                "prefill_id": prefill_id,
                "decode_id": d,
                "prompt_tokens": len(spec["input_ids"]),
                "max_new_tokens": spec["max_new_tokens"],
                "t_admitted": t_admitted,
            }

        if greedy_launch is not None:
            aff_p, aff_d, new_pairs, removed_ovs, new_ovs, proj_full, r_ms = greedy_launch
            self._run_async_reconfig(
                aff_p,
                aff_d,
                new_pairs,
                removed_ovs,
                new_ovs,
                proj_full,
                r_ms,
                proactive=True,
            )

        return d

    def _has_older_conflicting_reservation_locked(self, my_res: dict) -> bool:
        my_seq = my_res["seq"]
        p = my_res["p"]
        d = my_res["d"]
        for other in self.reservations:
            if other["seq"] >= my_seq:
                break
            if (other["p"] == p or other["d"] == d) and (other["p"], other["d"]) != (p, d):
                return True
        return False

    def acquire_circuit(self, req_id: str, prefill_id: int, decode_id: int) -> dict:
        """Called by Prefill worker right before opening the optical TCP socket."""
        if self.mode == "eps":
            return {
                "granted": True,
                "reconfigured": False,
                "reconfig_ms_actual": 0.0,
                "state": "EPS",
            }

        t_enter = time.perf_counter()
        reconfigured = False
        reconfig_ms_actual = 0.0

        with self.cond:
            if self.mode == "ocs_naive":
                while True:
                    if self.prefill_conn[prefill_id] == decode_id:
                        if (
                            not self.port_transferring_p[prefill_id]
                            and not self.port_transferring_d[decode_id]
                            and not self.port_reconfiguring_p[prefill_id]
                            and not self.port_reconfiguring_d[decode_id]
                        ):
                            break
                        self.cond.wait(timeout=0.2)
                    else:
                        aff_p, aff_d, new_pairs = self._affected_ports_locked(
                            prefill_id, decode_id
                        )
                        if self._ports_idle_locked(aff_p, aff_d):
                            removed_ovs, new_ovs, proj_full = self._begin_reconfig_locked(
                                aff_p, aff_d, new_pairs
                            )
                            r_ms = self.reconfig_ms
                            self.cond.release()
                            try:
                                reconfig_ms_actual = self._apply_delta_fabric(
                                    removed_ovs, new_ovs, proj_full, r_ms
                                )
                            finally:
                                self.cond.acquire()
                                self._finish_reconfig_locked(
                                    aff_p, aff_d, new_pairs, proactive=False
                                )
                                reconfigured = True
                        else:
                            self.cond.wait(timeout=0.2)

            else:  # ocs_smart (OdisCS)
                my_res = self.reservations_by_req.get(req_id)
                if my_res is not None:
                    my_res["at_handoff"] = True
                if (
                    self.prefill_conn[prefill_id] != decode_id
                    or self.port_reconfiguring_p[prefill_id]
                    or self.port_reconfiguring_d[decode_id]
                ):
                    reconfigured = True
                self.cond.notify_all()

                while True:
                    circuit_ready = (
                        self.prefill_conn[prefill_id] == decode_id
                        and not self.port_transferring_p[prefill_id]
                        and not self.port_transferring_d[decode_id]
                        and not self.port_reconfiguring_p[prefill_id]
                        and not self.port_reconfiguring_d[decode_id]
                        and (
                            my_res is None
                            or not self._has_older_conflicting_reservation_locked(my_res)
                        )
                    )
                    if circuit_ready:
                        break
                    if (
                        self.prefill_conn[prefill_id] != decode_id
                        or self.port_reconfiguring_p[prefill_id]
                        or self.port_reconfiguring_d[decode_id]
                    ):
                        reconfigured = True
                    self.cond.wait(timeout=0.2)

                if reconfigured:
                    reconfig_ms_actual = (time.perf_counter() - t_enter) * 1000.0

            self.port_transferring_p[prefill_id] = True
            self.port_transferring_d[decode_id] = True
            state_str = self._format_circuit_summary_locked()

        return {
            "granted": True,
            "reconfigured": reconfigured,
            "reconfig_ms_actual": reconfig_ms_actual,
            "state": state_str,
        }

    def _remove_reservation_locked(self, req_id: Optional[str]) -> None:
        if not req_id:
            return
        res = self.reservations_by_req.pop(req_id, None)
        if res is not None:
            try:
                self.reservations.remove(res)
            except ValueError:
                pass

    def release_circuit(
        self, prefill_id: int, decode_id: int, req_id: Optional[str] = None
    ) -> dict:
        if self.mode == "eps":
            return {"ok": True}
        with self.cond:
            self.port_transferring_p[prefill_id] = False
            self.port_transferring_d[decode_id] = False
            if self.mode == "ocs_smart":
                self._remove_reservation_locked(req_id)
            self.cond.notify_all()
        return {"ok": True}

    def handle_decode_complete(self, payload: dict) -> dict:
        req_id = payload["req_id"]
        t_done = time.perf_counter()
        with self.cond:
            rec = self.req_records.get(req_id)
            if rec is not None and "t_decode_done" not in rec:
                decode_id = int(rec["decode_id"])
                self.decode_load[decode_id] = max(0, self.decode_load[decode_id] - 1)
                rec["decode_result"] = payload
                rec["t_decode_done"] = t_done
                self.completed_requests += 1
                if self.completed_requests >= self.expected_requests:
                    self.last_all_done_ts = t_done
                    self.all_done_event.set()
                self.cond.notify_all()
        return {"ok": True}

    def _prefill_feeder(
        self, prefill_id: int, work_q: queue.Queue, errors: list[str]
    ) -> None:
        prefill_url = self.prefill_urls[prefill_id]
        while True:
            try:
                spec = work_q.get_nowait()
            except queue.Empty:
                return

            req_id = spec["req_id"]
            decode_id = self._admit_request(req_id, prefill_id, spec)
            try:
                prefill_res = http_post_json(
                    f"{prefill_url}/run_prefill",
                    {
                        "req_id": req_id,
                        "input_ids": spec["input_ids"],
                        "max_new_tokens": spec["max_new_tokens"],
                        "decode_id": decode_id,
                        "decode_optical_ip": self.decode_optical_ips[decode_id],
                        "decode_optical_port": self.decode_optical_port,
                        "coord_url": self.coord_url,
                    },
                    timeout=180.0,
                )
                with self.cond:
                    self.req_records[req_id]["prefill_result"] = prefill_res
            except Exception as exc:
                msg = f"Prefill-{prefill_id} failed on {req_id}: {exc}"
                errors.append(msg)
                with self.cond:
                    rec = self.req_records.get(req_id)
                    if rec is not None:
                        self.decode_load[decode_id] = max(0, self.decode_load[decode_id] - 1)
                        if self.mode == "ocs_smart":
                            self._remove_reservation_locked(req_id)
                        if "t_decode_done" not in rec:
                            rec["t_decode_done"] = time.perf_counter()
                            self.completed_requests += 1
                            if self.completed_requests >= self.expected_requests:
                                self.last_all_done_ts = rec["t_decode_done"]
                                self.all_done_event.set()
                    self.cond.notify_all()
            finally:
                work_q.task_done()

    def run_benchmark_mode(
        self, mode: str, reconfig_ms: float, workload: list[dict]
    ) -> tuple[dict, list[dict]]:
        self.reset_for_mode(mode, reconfig_ms, len(workload))
        work_q: queue.Queue = queue.Queue()
        for item in workload:
            work_q.put(item)

        errors: list[str] = []
        threads: list[threading.Thread] = []

        t_job_start = time.perf_counter()
        for prefill_id in range(self.num_prefill):
            for _ in range(self.prefill_concurrency):
                t = threading.Thread(
                    target=self._prefill_feeder,
                    args=(prefill_id, work_q, errors),
                    daemon=True,
                )
                t.start()
                threads.append(t)

        for t in threads:
            t.join()

        if not self.all_done_event.wait(timeout=900.0):
            raise TimeoutError(
                f"Timed out waiting for decode completions ({self.completed_requests}/{self.expected_requests})."
            )

        if errors:
            raise RuntimeError("Errors during run:\n" + "\n".join(errors))

        total_job_time_s = self.last_all_done_ts - t_job_start
        rows: list[dict] = []
        total_output_tokens = 0

        for item in workload:
            rec = self.req_records[item["req_id"]]
            p = rec["prefill_result"]
            d = rec["decode_result"]
            if "error" in d:
                raise RuntimeError(f"Decode error on {item['req_id']}: {d['error']}")

            e2e_latency_ms = (rec["t_decode_done"] - rec["t_admitted"]) * 1000.0
            ttft_ms = float(p["ttft_ms"])
            handoff_delay_ms = float(p["handoff_delay_ms"])
            decode_queue_wait_ms = float(d["decode_queue_wait_ms"])
            first_decode_step_ms = float(d["first_decode_step_ms"])
            first_itl_ms = handoff_delay_ms + decode_queue_wait_ms + first_decode_step_ms
            output_tokens = int(d["output_tokens"])
            total_output_tokens += output_tokens
            tpot_ms = (
                (e2e_latency_ms - ttft_ms) / max(1, output_tokens - 1)
                if output_tokens > 1
                else 0.0
            )

            rows.append(
                {
                    "req_id": item["req_id"],
                    "mode": mode,
                    "reconfig_ms_cfg": reconfig_ms,
                    "prefill_id": rec["prefill_id"],
                    "decode_id": rec["decode_id"],
                    "prompt_tokens": rec["prompt_tokens"],
                    "output_tokens": output_tokens,
                    "kv_bytes": p["kv_bytes"],
                    "ttft_ms": round(ttft_ms, 3),
                    "fabric_wait_ms": round(float(p["fabric_wait_ms"]), 3),
                    "kv_wire_ms": round(float(p["kv_wire_ms"]), 3),
                    "handoff_delay_ms": round(handoff_delay_ms, 3),
                    "decode_queue_wait_ms": round(decode_queue_wait_ms, 3),
                    "first_decode_step_ms": round(first_decode_step_ms, 3),
                    "first_itl_ms": round(first_itl_ms, 3),
                    "tpot_ms": round(tpot_ms, 3),
                    "e2e_latency_ms": round(e2e_latency_ms, 3),
                    "reconfigured": p["reconfigured"],
                    "reconfig_ms_actual": round(float(p["reconfig_ms_actual"]), 3),
                }
            )

        handoffs = [r["handoff_delay_ms"] for r in rows]
        stalled_reqs = sum(1 for r in rows if bool(r["reconfigured"]))
        summary = {
            "topology": f"{self.num_prefill}P+{self.num_decode}D",
            "mode": mode,
            "reconfig_ms_cfg": reconfig_ms,
            "num_requests": len(rows),
            "total_job_time_s": round(total_job_time_s, 3),
            "req_per_s": round(len(rows) / max(1e-6, total_job_time_s), 3),
            "tok_per_s": round(total_output_tokens / max(1e-6, total_job_time_s), 2),
            "reconfigurations": self.reconfig_count,
            "proactive_reconfigs": self.proactive_reconfig_count,
            "stalled_reconfig_reqs": stalled_reqs,
            "mean_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in rows), 2),
            "mean_handoff_ms": round(statistics.mean(handoffs), 2),
            "p95_handoff_ms": round(percentile(handoffs, 95.0), 2),
            "max_handoff_ms": round(max(handoffs), 2),
            "mean_first_itl_ms": round(statistics.mean(r["first_itl_ms"] for r in rows), 2),
            "mean_tpot_ms": round(statistics.mean(r["tpot_ms"] for r in rows), 2),
            "mean_e2e_ms": round(statistics.mean(r["e2e_latency_ms"] for r in rows), 2),
        }
        return summary, rows


def make_coord_handler(coord: DisaggCoordinator):
    class CoordHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/status":
                with coord.cond:
                    send_json_response(
                        self,
                        200,
                        {
                            "topology": f"{coord.num_prefill}P+{coord.num_decode}D",
                            "mode": coord.mode,
                            "state": coord._format_circuit_summary_locked(),
                            "reconfig_count": coord.reconfig_count,
                            "proactive_reconfig_count": coord.proactive_reconfig_count,
                            "decode_load": coord.decode_load,
                            "completed": coord.completed_requests,
                        },
                    )
                return
            send_json_response(self, 404, {"error": "Not found"})

        def do_POST(self):
            try:
                body = read_json_body(self)
                if self.path == "/acquire_circuit":
                    res = coord.acquire_circuit(
                        body["req_id"], int(body["prefill_id"]), int(body["decode_id"])
                    )
                    send_json_response(self, 200, res)
                    return
                if self.path == "/release_circuit":
                    res = coord.release_circuit(
                        int(body["prefill_id"]),
                        int(body["decode_id"]),
                        req_id=body.get("req_id"),
                    )
                    send_json_response(self, 200, res)
                    return
                if self.path == "/decode_complete":
                    res = coord.handle_decode_complete(body)
                    send_json_response(self, 200, res)
                    return
                send_json_response(self, 404, {"error": "Not found"})
            except Exception as exc:
                send_json_response(self, 500, {"error": str(exc)})

    return CoordHandler


def build_workload(
    prefill0_url: str,
    num_requests: int,
    min_prompt_tokens: int,
    max_prompt_tokens: int,
    min_new_tokens: int,
    max_new_tokens: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    raw_prompts = []
    target_lengths = []
    out_lengths = []

    for i in range(num_requests):
        raw_prompts.append(SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)])
        target_lengths.append(rng.randint(min_prompt_tokens, max_prompt_tokens))
        # Alternate shorter/longer output lengths so Decode GPU queue depths diverge naturally
        if i % 2 == 0:
            out_lengths.append(min_new_tokens)
        else:
            out_lengths.append(rng.randint((min_new_tokens + max_new_tokens) // 2, max_new_tokens))

    resp = http_post_json(
        f"{prefill0_url.rstrip('/')}/tokenize_prompts",
        {"prompts": raw_prompts, "target_lengths": target_lengths},
        timeout=60.0,
    )
    input_ids_list = resp["input_ids_list"]

    return [
        {
            "req_id": f"req_{i:03d}",
            "input_ids": input_ids_list[i],
            "max_new_tokens": out_lengths[i],
        }
        for i in range(num_requests)
    ]


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_markdown_summary(summaries: list[dict], meta: dict) -> str:
    lines = [
        f"# Disaggregated Inference ({meta['topology']}) over Emulated OCS — Hardware Benchmark Summary",
        "",
        f"- **Topology:** `{meta['topology']}` (Prefill ports `{meta['prefill_ports']}`, Decode ports `{meta['decode_ports']}`)",
        f"- **Model:** `{meta['model']}`",
        f"- **Requests per run:** `{meta['num_requests']}` (prompt tokens `{meta['prompt_range']}`, output tokens `{meta['output_range']}`)",
        f"- **Load tolerance (`ocs_smart`):** `{meta['load_tolerance']}`",
        "",
        "| Mode | Reconfig (ms) | Total Job Time (s) | Throughput (req/s) | Tok/s | Reconfigs | Proactive | Stalled Reqs | Mean TTFT (ms) | Mean KV Handoff (ms) | P95 KV Handoff (ms) | Mean First ITL (ms) | Mean TPOT (ms) | Mean E2E (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['mode']}` | {s['reconfig_ms_cfg']} | **{s['total_job_time_s']}** | "
            f"{s['req_per_s']} | {s['tok_per_s']} | {s['reconfigurations']} | "
            f"{s['proactive_reconfigs']} | {s['stalled_reconfig_reqs']} | "
            f"{s['mean_ttft_ms']} | {s['mean_handoff_ms']} | {s['p95_handoff_ms']} | "
            f"{s['mean_first_itl_ms']} | {s['mean_tpot_ms']} | {s['mean_e2e_ms']} |"
        )
    lines.append("")
    return "\n".join(lines)


def print_console_table(summaries: list[dict], topology: str) -> None:
    print("\n" + "=" * 130)
    print(f" DISAGGREGATED INFERENCE BENCHMARK SUMMARY ({topology} over Emulated OCS)")
    print("=" * 130)
    hdr = (
        f"{'Mode':<12} {'Reconf(ms)':>10} {'JobTime(s)':>11} {'Req/s':>7} "
        f"{'Reconfigs':>9} {'Proact':>7} {'Stalled':>7} {'TTFT(ms)':>10} "
        f"{'Handoff(ms)':>12} {'P95Hand(ms)':>12} {'1stITL(ms)':>11} {'E2E(ms)':>10}"
    )
    print(hdr)
    print("-" * 130)
    for s in summaries:
        print(
            f"{s['mode']:<12} {s['reconfig_ms_cfg']:>10.1f} {s['total_job_time_s']:>11.3f} "
            f"{s['req_per_s']:>7.2f} {s['reconfigurations']:>9d} "
            f"{s['proactive_reconfigs']:>7d} {s['stalled_reconfig_reqs']:>7d} "
            f"{s['mean_ttft_ms']:>10.2f} {s['mean_handoff_ms']:>12.2f} "
            f"{s['p95_handoff_ms']:>12.2f} {s['mean_first_itl_ms']:>11.2f} "
            f"{s['mean_e2e_ms']:>10.2f}"
        )
    print("=" * 130 + "\n")


def main():
    parser = argparse.ArgumentParser(description="CloudLab P+D Disaggregated Inference Coordinator")
    parser.add_argument("--coord-control-ip", type=str, required=True, help="Switch control IP reachable by workers")
    parser.add_argument("--coord-port", type=int, default=8200, help="Coordinator HTTP port (default: 8200)")
    parser.add_argument("--prefill-urls", type=str, required=True, help="Comma-separated P Prefill control URLs")
    parser.add_argument("--decode-urls", type=str, required=True, help="Comma-separated D Decode control URLs")
    parser.add_argument("--decode-optical-ips", type=str, required=True, help="Comma-separated D Decode optical IPs")
    parser.add_argument("--prefill-ports", type=str, default="", help="Optional CSV 0-indexed OVS ports for Prefill workers")
    parser.add_argument("--decode-ports", type=str, default="", help="Optional CSV 0-indexed OVS ports for Decode workers")
    parser.add_argument("--decode-optical-port", type=int, default=5000, help="Decode optical TCP port")
    parser.add_argument("--modes", type=str, default="ocs_naive,ocs_smart,eps", help="Comma-separated modes")
    parser.add_argument("--reconfig-ms", type=float, default=50.0, help="OCS reconfiguration delay in ms")
    parser.add_argument("--reconfig-ms-list", type=str, default="", help="Optional CSV list of reconfig_ms values")
    parser.add_argument("--num-requests", type=int, default=20, help="Requests per mode run")
    parser.add_argument("--min-prompt-tokens", type=int, default=512)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--min-new-tokens", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--load-tolerance", type=int, default=2, help="Load tolerance for ocs_smart")
    parser.add_argument("--prefill-concurrency", type=int, default=2, help="Concurrent feeders per Prefill GPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=os.path.expanduser("~/disagg_results"))
    parser.add_argument("--dry-run-switch", action="store_true", help="Simulate switch sleep without OVS calls")
    args = parser.parse_args()

    prefill_urls = [u.strip() for u in args.prefill_urls.split(",") if u.strip()]
    decode_urls = [u.strip() for u in args.decode_urls.split(",") if u.strip()]
    decode_optical_ips = [ip.strip() for ip in args.decode_optical_ips.split(",") if ip.strip()]
    prefill_ports = (
        [int(x.strip()) for x in args.prefill_ports.split(",") if x.strip()]
        if args.prefill_ports.strip()
        else None
    )
    decode_ports = (
        [int(x.strip()) for x in args.decode_ports.split(",") if x.strip()]
        if args.decode_ports.strip()
        else None
    )
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.reconfig_ms_list.strip():
        reconfig_list = [float(x.strip()) for x in args.reconfig_ms_list.split(",") if x.strip()]
    else:
        reconfig_list = [float(args.reconfig_ms)]

    os.makedirs(args.output_dir, exist_ok=True)
    coord_url = f"http://{args.coord_control_ip}:{args.coord_port}"

    coord = DisaggCoordinator(
        coord_url=coord_url,
        prefill_urls=prefill_urls,
        decode_urls=decode_urls,
        decode_optical_ips=decode_optical_ips,
        decode_optical_port=args.decode_optical_port,
        prefill_ports=prefill_ports,
        decode_ports=decode_ports,
        load_tolerance=args.load_tolerance,
        prefill_concurrency=args.prefill_concurrency,
        dry_run_switch=args.dry_run_switch,
    )
    topo_str = f"{coord.num_prefill}P+{coord.num_decode}D"

    server = ThreadingHTTPServer(("0.0.0.0", args.coord_port), make_coord_handler(coord))
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    print(
        f"[Coordinator] Control server listening on {coord_url} | Topology={topo_str} "
        f"(Prefill ports={coord.prefill_ports}, Decode ports={coord.decode_ports})"
    )

    model_name = "unknown"
    for url in prefill_urls + decode_urls:
        info = http_get_json(f"{url}/health", timeout=30.0)
        if info.get("status") != "ready":
            raise RuntimeError(f"Worker {url} not ready: {info}")
        model_name = info.get("model", model_name)
        print(f"  -> Healthy {info['role']}-{info['worker_id']} ({url}) model={model_name}")

    workload = build_workload(
        prefill0_url=prefill_urls[0],
        num_requests=args.num_requests,
        min_prompt_tokens=args.min_prompt_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        min_new_tokens=args.min_new_tokens,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    print(
        f"[Coordinator] Built deterministic workload: {len(workload)} requests "
        f"(prompts {args.min_prompt_tokens}-{args.max_prompt_tokens} tok, "
        f"decode {args.min_new_tokens}-{args.max_new_tokens} tok)"
    )

    all_summaries: list[dict] = []
    eps_already_ran = False

    try:
        for reconf_ms in reconfig_list:
            for mode in modes:
                if mode == "eps" and eps_already_ran:
                    continue
                run_reconf = 0.0 if mode == "eps" else reconf_ms
                print(f"\n[Coordinator] [{topo_str}] Running mode={mode} (reconfig_ms={run_reconf}) ...")
                summary, rows = coord.run_benchmark_mode(mode, run_reconf, workload)
                all_summaries.append(summary)
                if mode == "eps":
                    eps_already_ran = True

                csv_name = f"requests_{mode}_{int(round(run_reconf))}ms.csv"
                write_csv(os.path.join(args.output_dir, csv_name), rows)
                print(
                    f"[Coordinator] Finished {mode}: TotalJobTime={summary['total_job_time_s']}s | "
                    f"Reconfigs={summary['reconfigurations']} (proactive={summary['proactive_reconfigs']}, "
                    f"stalled_reqs={summary['stalled_reconfig_reqs']}) | "
                    f"MeanHandoff={summary['mean_handoff_ms']}ms"
                )

        write_csv(os.path.join(args.output_dir, "summary_comparison.csv"), all_summaries)
        md_text = format_markdown_summary(
            all_summaries,
            {
                "topology": topo_str,
                "prefill_ports": coord.prefill_ports,
                "decode_ports": coord.decode_ports,
                "model": model_name,
                "num_requests": args.num_requests,
                "prompt_range": f"{args.min_prompt_tokens}-{args.max_prompt_tokens}",
                "output_range": f"{args.min_new_tokens}-{args.max_new_tokens}",
                "load_tolerance": args.load_tolerance,
            },
        )
        with open(os.path.join(args.output_dir, "summary_comparison.md"), "w", encoding="utf-8") as f:
            f.write(md_text)

        print_console_table(all_summaries, topo_str)
        print(f"[Coordinator] Results written to: {args.output_dir}")
    finally:
        coord.shutdown()
        server.shutdown()


if __name__ == "__main__":
    main()
