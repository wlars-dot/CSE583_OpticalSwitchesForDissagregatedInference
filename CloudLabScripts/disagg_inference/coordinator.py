#!/usr/bin/env python3
"""
Coordinator & Workload Driver for 2P+2D Disaggregated Inference over OCS
=========================================================================
Runs on the `optical-switch` node using Python 3 stdlib + `optical_controller`
(no GPU/PyTorch packages required on the switch node).

Compares up to three fabrics/controllers on identical tokenized workloads:
  - `ocs_naive`: LOAD routing (strictly least-loaded Decode worker, round-robin
    tie-break, oblivious to switch state) + proactive/greedy port policy.
  - `ocs_smart`: CIRCUIT-aware routing (reuses active optical circuit within
    `--load-tolerance`) + non-preemptive `wait` port policy.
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


def required_state(prefill_id: int, decode_id: int) -> str:
    """
    Maps a (prefill_id, decode_id) pair in a 2P+2D cluster to the OVS OCS state:
      - State B: node0 <-> node2 (P0<->D0) and node1 <-> node3 (P1<->D1)
      - State C: node0 <-> node3 (P0<->D1) and node1 <-> node2 (P1<->D0)
    """
    return "B" if prefill_id == decode_id else "C"


def connected_decode_in_state(prefill_id: int, state: str) -> int:
    """Returns which Decode worker (`0` or `1`) `prefill_id` reaches in `state`."""
    if state == "B":
        return prefill_id
    if state == "C":
        return 1 - prefill_id
    return prefill_id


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
        load_tolerance: int = 2,
        prefill_concurrency: int = 2,
        dry_run_switch: bool = False,
    ) -> None:
        self.coord_url = coord_url.rstrip("/")
        self.prefill_urls = [u.rstrip("/") for u in prefill_urls]
        self.decode_urls = [u.rstrip("/") for u in decode_urls]
        self.decode_optical_ips = decode_optical_ips
        self.decode_optical_port = int(decode_optical_port)
        self.load_tolerance = int(load_tolerance)
        self.prefill_concurrency = int(prefill_concurrency)
        self.dry_run_switch = bool(dry_run_switch)

        self.cond = threading.Condition()
        self.mode = "ocs_smart"
        self.reconfig_ms = 50.0
        self.current_state = "B"
        self.reconfig_count = 0
        self.reconfiguring = False
        self.active_transfers = 0
        self.port_in_use_prefill = [False, False]
        self.port_in_use_decode = [False, False]
        self.pending_by_state = {"B": 0, "C": 0}
        self.decode_load = [0, 0]
        self.rr_counter = 0

        self.req_records: dict[str, dict] = {}
        self.expected_requests = 0
        self.completed_requests = 0
        self.all_done_event = threading.Event()
        self.last_all_done_ts = 0.0

    def _switch_to(self, target_state: str, reconfig_ms: float) -> float:
        """Applies OVS state change (or sleep in dry-run mode). Returns elapsed ms."""
        t0 = time.perf_counter()
        if self.dry_run_switch:
            if target_state != "EPS" and reconfig_ms > 0:
                time.sleep(reconfig_ms / 1000.0)
        else:
            if target_state == "EPS":
                optical_controller.apply_eps_mode()
            else:
                optical_controller.apply_matching(
                    optical_controller.MATCHING_STATES[target_state],
                    reconfig_ms=reconfig_ms,
                    state_name=target_state,
                )
        return (time.perf_counter() - t0) * 1000.0

    def reset_for_mode(self, mode: str, reconfig_ms: float, expected_requests: int) -> None:
        """Resets coordinator state and initializes switch fabric before a benchmark run."""
        for d_url in self.decode_urls:
            http_post_json(f"{d_url}/reset", {}, timeout=30.0)

        with self.cond:
            self.mode = mode
            self.reconfig_ms = float(reconfig_ms)
            self.reconfig_count = 0
            self.reconfiguring = False
            self.active_transfers = 0
            self.port_in_use_prefill = [False, False]
            self.port_in_use_decode = [False, False]
            self.pending_by_state = {"B": 0, "C": 0}
            self.decode_load = [0, 0]
            self.rr_counter = 0
            self.req_records = {}
            self.expected_requests = expected_requests
            self.completed_requests = 0
            self.all_done_event.clear()
            self.last_all_done_ts = 0.0

            if mode == "eps":
                self._switch_to("EPS", 0.0)
                self.current_state = "EPS"
            else:
                self._switch_to("B", 0.0)
                self.current_state = "B"

    def _admit_request(self, req_id: str, prefill_id: int, spec: dict) -> int:
        """Selects target Decode worker and handles proactive greedy reconfig if naive."""
        do_proactive_switch_to = None
        with self.cond:
            t_admitted = time.perf_counter()
            if self.mode == "eps":
                if self.decode_load[0] < self.decode_load[1]:
                    d = 0
                elif self.decode_load[1] < self.decode_load[0]:
                    d = 1
                else:
                    d = self.rr_counter % 2
                self.rr_counter += 1
                self.decode_load[d] += 1

            elif self.mode == "ocs_naive":
                if self.decode_load[0] < self.decode_load[1]:
                    d = 0
                elif self.decode_load[1] < self.decode_load[0]:
                    d = 1
                else:
                    d = self.rr_counter % 2
                self.rr_counter += 1
                self.decode_load[d] += 1

                needed_state = required_state(prefill_id, d)
                if (
                    self.current_state != needed_state
                    and self.active_transfers == 0
                    and not self.reconfiguring
                ):
                    self.reconfiguring = True
                    do_proactive_switch_to = needed_state

            elif self.mode == "ocs_smart":
                connected_d = connected_decode_in_state(prefill_id, self.current_state)
                other_d = 1 - connected_d
                if self.decode_load[connected_d] <= self.decode_load[other_d] + self.load_tolerance:
                    d = connected_d
                else:
                    d = other_d
                self.decode_load[d] += 1
                self.pending_by_state[required_state(prefill_id, d)] += 1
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

        if do_proactive_switch_to is not None:
            try:
                self._switch_to(do_proactive_switch_to, self.reconfig_ms)
                with self.cond:
                    self.current_state = do_proactive_switch_to
                    self.reconfig_count += 1
            finally:
                with self.cond:
                    self.reconfiguring = False
                    self.cond.notify_all()

        return d

    def acquire_circuit(self, req_id: str, prefill_id: int, decode_id: int) -> dict:
        """Called by Prefill worker right before opening the optical TCP socket."""
        if self.mode == "eps":
            return {"granted": True, "reconfigured": False, "reconfig_ms_actual": 0.0}

        needed_state = required_state(prefill_id, decode_id)
        reconfigured = False
        reconfig_ms_actual = 0.0

        with self.cond:
            while True:
                ports_busy = (
                    self.port_in_use_prefill[prefill_id]
                    or self.port_in_use_decode[decode_id]
                )
                if self.mode == "ocs_naive":
                    must_wait = (
                        ports_busy
                        or self.reconfiguring
                        or (self.current_state != needed_state and self.active_transfers > 0)
                    )
                else:  # ocs_smart (wait non-preemptive)
                    must_wait = (
                        ports_busy
                        or self.reconfiguring
                        or (
                            self.current_state != needed_state
                            and (
                                self.active_transfers > 0
                                or self.pending_by_state[self.current_state] > 0
                            )
                        )
                    )

                if not must_wait:
                    break
                self.cond.wait(timeout=0.5)

            if self.current_state != needed_state:
                self.reconfiguring = True
                self.cond.release()
                try:
                    reconfig_ms_actual = self._switch_to(needed_state, self.reconfig_ms)
                finally:
                    self.cond.acquire()
                    self.current_state = needed_state
                    self.reconfig_count += 1
                    self.reconfiguring = False
                    reconfigured = True
                    self.cond.notify_all()
                # Re-check port lock after reacquiring cond
                while (
                    self.port_in_use_prefill[prefill_id]
                    or self.port_in_use_decode[decode_id]
                ):
                    self.cond.wait(timeout=0.5)

            if self.mode == "ocs_smart":
                self.pending_by_state[needed_state] = max(
                    0, self.pending_by_state[needed_state] - 1
                )

            self.active_transfers += 1
            self.port_in_use_prefill[prefill_id] = True
            self.port_in_use_decode[decode_id] = True

        return {
            "granted": True,
            "reconfigured": reconfigured,
            "reconfig_ms_actual": reconfig_ms_actual,
            "state": needed_state,
        }

    def release_circuit(self, prefill_id: int, decode_id: int) -> dict:
        if self.mode == "eps":
            return {"ok": True}
        with self.cond:
            self.active_transfers = max(0, self.active_transfers - 1)
            self.port_in_use_prefill[prefill_id] = False
            self.port_in_use_decode[decode_id] = False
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
                            st = required_state(prefill_id, decode_id)
                            self.pending_by_state[st] = max(0, self.pending_by_state[st] - 1)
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
        for prefill_id in range(len(self.prefill_urls)):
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

        if not self.all_done_event.wait(timeout=600.0):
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
        summary = {
            "mode": mode,
            "reconfig_ms_cfg": reconfig_ms,
            "num_requests": len(rows),
            "total_job_time_s": round(total_job_time_s, 3),
            "req_per_s": round(len(rows) / max(1e-6, total_job_time_s), 3),
            "tok_per_s": round(total_output_tokens / max(1e-6, total_job_time_s), 2),
            "reconfigurations": self.reconfig_count,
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
                            "mode": coord.mode,
                            "state": coord.current_state,
                            "reconfig_count": coord.reconfig_count,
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
                        int(body["prefill_id"]), int(body["decode_id"])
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
        "# Disaggregated Inference over Emulated OCS — Hardware Benchmark Summary",
        "",
        f"- **Model:** `{meta['model']}`",
        f"- **Requests per run:** `{meta['num_requests']}` (prompt tokens `{meta['prompt_range']}`, output tokens `{meta['output_range']}`)",
        f"- **Load tolerance (`ocs_smart`):** `{meta['load_tolerance']}`",
        "",
        "| Mode | Reconfig (ms) | Total Job Time (s) | Throughput (req/s) | Tok/s | Reconfigs | Mean TTFT (ms) | Mean KV Handoff (ms) | P95 KV Handoff (ms) | Mean First ITL (ms) | Mean TPOT (ms) | Mean E2E (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['mode']}` | {s['reconfig_ms_cfg']} | **{s['total_job_time_s']}** | "
            f"{s['req_per_s']} | {s['tok_per_s']} | {s['reconfigurations']} | "
            f"{s['mean_ttft_ms']} | {s['mean_handoff_ms']} | {s['p95_handoff_ms']} | "
            f"{s['mean_first_itl_ms']} | {s['mean_tpot_ms']} | {s['mean_e2e_ms']} |"
        )
    lines.append("")
    return "\n".join(lines)


def print_console_table(summaries: list[dict]) -> None:
    print("\n" + "=" * 118)
    print(" DISAGGREGATED INFERENCE BENCHMARK SUMMARY (2 Prefill + 2 Decode over Emulated OCS)")
    print("=" * 118)
    hdr = (
        f"{'Mode':<12} {'Reconf(ms)':>10} {'JobTime(s)':>11} {'Req/s':>7} "
        f"{'Reconfigs':>9} {'TTFT(ms)':>10} {'Handoff(ms)':>12} {'P95Hand(ms)':>12} "
        f"{'1stITL(ms)':>11} {'TPOT(ms)':>9} {'E2E(ms)':>10}"
    )
    print(hdr)
    print("-" * 118)
    for s in summaries:
        print(
            f"{s['mode']:<12} {s['reconfig_ms_cfg']:>10.1f} {s['total_job_time_s']:>11.3f} "
            f"{s['req_per_s']:>7.2f} {s['reconfigurations']:>9d} {s['mean_ttft_ms']:>10.2f} "
            f"{s['mean_handoff_ms']:>12.2f} {s['p95_handoff_ms']:>12.2f} "
            f"{s['mean_first_itl_ms']:>11.2f} {s['mean_tpot_ms']:>9.2f} {s['mean_e2e_ms']:>10.2f}"
        )
    print("=" * 118 + "\n")


def main():
    parser = argparse.ArgumentParser(description="CloudLab 2P+2D Disaggregated Inference Coordinator")
    parser.add_argument("--coord-control-ip", type=str, required=True, help="Switch control IP reachable by workers")
    parser.add_argument("--coord-port", type=int, default=8200, help="Coordinator HTTP port (default: 8200)")
    parser.add_argument("--prefill-urls", type=str, required=True, help="Comma-separated 2 Prefill control URLs")
    parser.add_argument("--decode-urls", type=str, required=True, help="Comma-separated 2 Decode control URLs")
    parser.add_argument("--decode-optical-ips", type=str, default="10.10.1.3,10.10.1.4", help="Decode optical IPs")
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
        load_tolerance=args.load_tolerance,
        prefill_concurrency=args.prefill_concurrency,
        dry_run_switch=args.dry_run_switch,
    )

    server = ThreadingHTTPServer(("0.0.0.0", args.coord_port), make_coord_handler(coord))
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    print(f"[Coordinator] Control server listening on {coord_url}")

    # Query worker health & model name
    model_name = "unknown"
    for idx, url in enumerate(prefill_urls + decode_urls):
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

    for reconf_ms in reconfig_list:
        for mode in modes:
            if mode == "eps" and eps_already_ran:
                continue
            run_reconf = 0.0 if mode == "eps" else reconf_ms
            print(f"\n[Coordinator] Running mode={mode} (reconfig_ms={run_reconf}) ...")
            summary, rows = coord.run_benchmark_mode(mode, run_reconf, workload)
            all_summaries.append(summary)
            if mode == "eps":
                eps_already_ran = True

            csv_name = f"requests_{mode}_{int(round(run_reconf))}ms.csv"
            write_csv(os.path.join(args.output_dir, csv_name), rows)
            print(
                f"[Coordinator] Finished {mode}: TotalJobTime={summary['total_job_time_s']}s | "
                f"Reconfigs={summary['reconfigurations']} | MeanHandoff={summary['mean_handoff_ms']}ms"
            )

    write_csv(os.path.join(args.output_dir, "summary_comparison.csv"), all_summaries)
    md_text = format_markdown_summary(
        all_summaries,
        {
            "model": model_name,
            "num_requests": args.num_requests,
            "prompt_range": f"{args.min_prompt_tokens}-{args.max_prompt_tokens}",
            "output_range": f"{args.min_new_tokens}-{args.max_new_tokens}",
            "load_tolerance": args.load_tolerance,
        },
    )
    with open(os.path.join(args.output_dir, "summary_comparison.md"), "w", encoding="utf-8") as f:
        f.write(md_text)

    print_console_table(all_summaries)
    print(f"[Coordinator] Results written to: {args.output_dir}")
    server.shutdown()


if __name__ == "__main__":
    main()
