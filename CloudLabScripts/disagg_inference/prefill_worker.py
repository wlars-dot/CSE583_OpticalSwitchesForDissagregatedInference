#!/usr/bin/env python3
"""
Prefill Worker Server for 2P+2D Disaggregated Inference over OCS
=================================================================
Runs on Prefill GPU nodes (`node0` -> worker_id 0, `node1` -> worker_id 1).

Workflow per request (`/run_prefill`):
  1. Acquires `gpu_lock` and runs real FP16 forward prefill on the P100 GPU to
     generate token #1 (`first_token_id`) and the `past_key_values` KV cache.
  2. Stacks all layer KV tensors into one contiguous FP16 CPU numpy buffer and
     releases `gpu_lock` immediately so VRAM is free for the next request.
  3. Calls Coordinator's `/acquire_circuit` (waits if optical port is busy or
     if mirrors must rotate by `reconfig_ms`).
  4. Streams raw KV bytes strictly over the `10.10.1.x` optical data plane to
     the chosen Decode worker (`node2` or `node3`).
  5. Calls `/release_circuit` in `finally` and returns prefill + handoff timings.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import sys
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common import (
    DEFAULT_MODEL,
    ensure_hf_cache_dir,
    http_post_json,
    load_model_and_tokenizer,
    pack_kv_to_numpy,
    read_json_body,
    send_json_response,
    send_kv_over_optical,
)


class PrefillEngine:
    def __init__(
        self,
        worker_id: int,
        model_name: str,
        optical_ip: str,
        device: str = "cuda",
    ) -> None:
        self.worker_id = worker_id
        self.model_name = model_name
        self.optical_ip = optical_ip
        self.device = device
        self.gpu_lock = threading.Lock()

        ensure_hf_cache_dir()
        import torch

        self.torch = torch
        print(f"[Prefill-{worker_id}] Loading {model_name} (FP16) onto {device}...")
        self.model, self.tokenizer = load_model_and_tokenizer(model_name, device=device)
        self._warmup()
        self.ready = True
        print(f"[Prefill-{worker_id}] Ready! Optical source IP={optical_ip}")

    def _sync(self) -> None:
        if self.device.startswith("cuda") and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def _warmup(self) -> None:
        with self.gpu_lock, self.torch.inference_mode():
            prompt_ids = self.torch.randint(
                10, 1000, (1, 16), device=self.device, dtype=self.torch.long
            )
            out = self.model(input_ids=prompt_ids, use_cache=True)
            _ = pack_kv_to_numpy(out.past_key_values)
            del out
            self._sync()
        print(f"[Prefill-{self.worker_id}] Warmup complete.")

    def tokenize_prompts(self, prompts: list[str], target_lengths: list[int]) -> list[list[int]]:
        """Encodes prompts and pads/repeats or slices to exact `target_lengths`."""
        results = []
        for prompt, tgt_len in zip(prompts, target_lengths):
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if not ids:
                ids = [100, 200, 300]
            repeated = []
            while len(repeated) < tgt_len:
                repeated.extend(ids)
            results.append(repeated[:tgt_len])
        return results

    def run_prefill(self, req: dict) -> dict:
        req_id = req["req_id"]
        input_ids = req["input_ids"]
        max_new_tokens = int(req["max_new_tokens"])
        decode_id = int(req["decode_id"])
        decode_optical_ip = req["decode_optical_ip"]
        decode_optical_port = int(req["decode_optical_port"])
        coord_url = req["coord_url"].rstrip("/")

        # 1. Real GPU Prefill (holds gpu_lock only for GPU computation)
        with self.gpu_lock, self.torch.inference_mode():
            self._sync()
            t_prefill_start = time.perf_counter()
            tensor_ids = self.torch.tensor(
                [input_ids], device=self.device, dtype=self.torch.long
            )
            out = self.model(input_ids=tensor_ids, use_cache=True)
            first_token_id = int(out.logits[0, -1].argmax().item())
            kv_meta, kv_np = pack_kv_to_numpy(out.past_key_values)
            del out, tensor_ids
            self._sync()
            t_prefill_end = time.perf_counter()

        ttft_ms = (t_prefill_end - t_prefill_start) * 1000.0

        # 2. Acquire optical circuit from Coordinator
        t_wait_start = time.perf_counter()
        grant = http_post_json(
            f"{coord_url}/acquire_circuit",
            {
                "req_id": req_id,
                "prefill_id": self.worker_id,
                "decode_id": decode_id,
            },
            timeout=120.0,
        )
        t_circuit_ready = time.perf_counter()
        fabric_wait_ms = (t_circuit_ready - t_wait_start) * 1000.0

        # 3. Stream raw FP16 KV cache over the 10.10.1.x optical link
        kv_ack = {}
        try:
            frame_header = {
                "req_id": req_id,
                "prefill_id": self.worker_id,
                "decode_id": decode_id,
                "first_token_id": first_token_id,
                "max_new_tokens": max_new_tokens,
                "coord_callback_url": coord_url,
                "kv_meta": kv_meta,
            }
            kv_ack = send_kv_over_optical(
                src_optical_ip=self.optical_ip,
                dst_optical_ip=decode_optical_ip,
                dst_port=decode_optical_port,
                header=frame_header,
                payload_mv=memoryview(kv_np).cast("B"),
                timeout=60.0,
            )
            t_wire_end = time.perf_counter()
        finally:
            try:
                http_post_json(
                    f"{coord_url}/release_circuit",
                    {
                        "req_id": req_id,
                        "prefill_id": self.worker_id,
                        "decode_id": decode_id,
                    },
                    timeout=30.0,
                )
            except Exception as exc:
                print(
                    f"[Prefill-{self.worker_id}] Warning: release_circuit failed for {req_id}: {exc}",
                    flush=True,
                )

        kv_wire_ms = (t_wire_end - t_circuit_ready) * 1000.0
        del kv_np

        return {
            "req_id": req_id,
            "prefill_id": self.worker_id,
            "decode_id": decode_id,
            "prompt_tokens": len(input_ids),
            "first_token_id": first_token_id,
            "kv_bytes": kv_meta["nbytes"],
            "ttft_ms": ttft_ms,
            "fabric_wait_ms": fabric_wait_ms,
            "kv_wire_ms": kv_wire_ms,
            "kv_recv_ms": kv_ack.get("recv_ms", kv_wire_ms),
            "handoff_delay_ms": fabric_wait_ms + kv_wire_ms,
            "reconfigured": bool(grant.get("reconfigured", False)),
            "reconfig_ms_actual": float(grant.get("reconfig_ms_actual", 0.0)),
        }


def make_handler(engine: PrefillEngine):
    class PrefillHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                send_json_response(
                    self,
                    200,
                    {
                        "status": "ready" if engine.ready else "starting",
                        "role": "prefill",
                        "worker_id": engine.worker_id,
                        "model": engine.model_name,
                        "optical_ip": engine.optical_ip,
                    },
                )
                return
            send_json_response(self, 404, {"error": "Not found"})

        def do_POST(self):
            try:
                body = read_json_body(self)
                if self.path == "/tokenize_prompts":
                    ids_list = engine.tokenize_prompts(
                        body["prompts"], body["target_lengths"]
                    )
                    send_json_response(self, 200, {"input_ids_list": ids_list})
                    return

                if self.path == "/run_prefill":
                    res = engine.run_prefill(body)
                    send_json_response(self, 200, res)
                    return

                send_json_response(self, 404, {"error": "Not found"})
            except Exception as exc:
                send_json_response(self, 500, {"error": str(exc)})

    return PrefillHTTPHandler


def main():
    parser = argparse.ArgumentParser(description="CloudLab Disaggregated Prefill Worker")
    parser.add_argument("--worker-id", type=int, required=True, help="Prefill ID (0 or 1)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Hugging Face model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--control-host", type=str, default="0.0.0.0", help="Control HTTP bind IP")
    parser.add_argument("--control-port", type=int, default=8100, help="Control HTTP port")
    parser.add_argument("--optical-ip", type=str, required=True, help="Optical data-plane IP (e.g., 10.10.1.1)")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    args = parser.parse_args()

    engine = PrefillEngine(
        worker_id=args.worker_id,
        model_name=args.model,
        optical_ip=args.optical_ip,
        device=args.device,
    )
    server = ThreadingHTTPServer(
        (args.control_host, args.control_port), make_handler(engine)
    )
    print(
        f"[Prefill-{args.worker_id}] Control HTTP listening on {args.control_host}:{args.control_port}"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
