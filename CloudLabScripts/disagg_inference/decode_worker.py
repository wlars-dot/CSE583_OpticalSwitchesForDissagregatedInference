#!/usr/bin/env python3
"""
Decode Worker Server for 2P+2D Disaggregated Inference over OCS
================================================================
Runs on Decode GPU nodes (`node2` -> worker_id 0, `node3` -> worker_id 1).

Architecture:
  1. Optical TCP Receiver Thread (listens on `--optical-ip`:`--optical-port`):
     Receives contiguous FP16 KV-cache tensors streamed over the 10.10.1.x
     optical data plane into CPU RAM, immediately sends an ACK so the optical
     port is freed, and enqueues the request for GPU decoding.
  2. Single-Thread GPU Decode Engine:
     Pops queued requests one at a time onto the 12 GB Tesla P100 GPU (so VRAM
     never OOMs), unpacks the KV cache into a DynamicCache, runs autoregressive
     decoding in FP16 `torch.inference_mode()`, and notifies the Coordinator.
  3. Control-Plane ThreadingHTTPServer (listens on `--control-host`:`--control-port`):
     Exposes `/health`, `/result/<req_id>`, and `/reset` over CloudLab's eno1
     management network.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import queue
import socket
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
    recv_kv_frame,
    send_json_response,
    send_kv_ack,
    unpack_bytes_to_cache,
)


class DecodeEngine:
    def __init__(
        self,
        worker_id: int,
        model_name: str,
        optical_ip: str,
        optical_port: int,
        device: str = "cuda",
    ) -> None:
        self.worker_id = worker_id
        self.model_name = model_name
        self.optical_ip = optical_ip
        self.optical_port = optical_port
        self.device = device

        ensure_hf_cache_dir()
        import torch

        self.torch = torch
        print(f"[Decode-{worker_id}] Loading {model_name} (FP16) onto {device}...")
        self.model, self.tokenizer = load_model_and_tokenizer(model_name, device=device)
        self._warmup()

        self.decode_queue: queue.Queue = queue.Queue()
        self.completed: dict[str, dict] = {}
        self.completed_lock = threading.Lock()
        self.ready = True

        self._gpu_thread = threading.Thread(target=self._gpu_decode_loop, daemon=True)
        self._gpu_thread.start()

        self._tcp_thread = threading.Thread(target=self._optical_tcp_server, daemon=True)
        self._tcp_thread.start()
        print(
            f"[Decode-{worker_id}] Ready! Optical listener={optical_ip}:{optical_port}"
        )

    def _sync(self) -> None:
        if self.device.startswith("cuda") and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def _warmup(self) -> None:
        with self.torch.inference_mode():
            prompt_ids = self.torch.randint(
                10, 1000, (1, 16), device=self.device, dtype=self.torch.long
            )
            out = self.model(input_ids=prompt_ids, use_cache=True)
            meta, arr = pack_kv_to_numpy(out.past_key_values)
            del out
            cache = unpack_bytes_to_cache(meta, memoryview(arr).cast("B"), device=self.device)
            cur = self.torch.tensor([[42]], device=self.device, dtype=self.torch.long)
            for pos in range(16, 18):
                pos_ids = self.torch.tensor([[pos]], device=self.device, dtype=self.torch.long)
                step_out = self.model(
                    input_ids=cur,
                    position_ids=pos_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = step_out.past_key_values
                cur = step_out.logits[:, -1].argmax(dim=-1, keepdim=True)
            del cache
            self._sync()
        print(f"[Decode-{self.worker_id}] Warmup complete.")

    def _handle_tcp_conn(self, conn: socket.socket) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            t_recv_start = time.perf_counter()
            header, raw_buf = recv_kv_frame(conn)
            t_recv_end = time.perf_counter()
            recv_ms = (t_recv_end - t_recv_start) * 1000.0
            send_kv_ack(conn, {"ok": True, "recv_ms": recv_ms})
            self.decode_queue.put((header, raw_buf, t_recv_end, recv_ms))
        except Exception as exc:
            print(f"[Decode-{self.worker_id}] Optical TCP error: {exc}", flush=True)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _optical_tcp_server(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.optical_ip, self.optical_port))
        srv.listen(64)
        while True:
            conn, _ = srv.accept()
            t = threading.Thread(
                target=self._handle_tcp_conn, args=(conn,), daemon=True
            )
            t.start()

    def _gpu_decode_loop(self) -> None:
        while True:
            header, raw_buf, t_recv_end, kv_recv_ms = self.decode_queue.get()
            req_id = header["req_id"]
            try:
                t_decode_start = time.perf_counter()
                decode_queue_wait_ms = (t_decode_start - t_recv_end) * 1000.0

                kv_meta = header["kv_meta"]
                first_token_id = int(header["first_token_id"])
                max_new_tokens = int(header["max_new_tokens"])
                decode_steps = max(0, max_new_tokens - 1)
                generated_tokens = [first_token_id]
                decode_steps_ms: list[float] = []

                with self.torch.inference_mode():
                    cache = unpack_bytes_to_cache(kv_meta, raw_buf, device=self.device)
                    del raw_buf

                    if decode_steps == 0:
                        self._sync()
                        first_decode_step_ms = 0.0
                        t_decode_end = time.perf_counter()
                    else:
                        cur_token = first_token_id
                        cur_pos = int(kv_meta["seq_len"])
                        first_decode_step_ms = 0.0

                        for step in range(decode_steps):
                            t_step = time.perf_counter()
                            step_ids = self.torch.tensor(
                                [[cur_token]], device=self.device, dtype=self.torch.long
                            )
                            pos_ids = self.torch.tensor(
                                [[cur_pos]], device=self.device, dtype=self.torch.long
                            )
                            out = self.model(
                                input_ids=step_ids,
                                position_ids=pos_ids,
                                past_key_values=cache,
                                use_cache=True,
                            )
                            cur_token = int(out.logits[0, -1].argmax().item())
                            cache = out.past_key_values
                            del out
                            self._sync()
                            step_ms = (time.perf_counter() - t_step) * 1000.0
                            decode_steps_ms.append(step_ms)
                            if step == 0:
                                first_decode_step_ms = (
                                    time.perf_counter() - t_decode_start
                                ) * 1000.0
                            generated_tokens.append(cur_token)
                            cur_pos += 1
                        t_decode_end = time.perf_counter()

                    del cache
                    self._sync()

                result = {
                    "req_id": req_id,
                    "decode_worker_id": self.worker_id,
                    "kv_recv_ms": kv_recv_ms,
                    "decode_queue_wait_ms": decode_queue_wait_ms,
                    "first_decode_step_ms": first_decode_step_ms,
                    "decode_compute_ms": (t_decode_end - t_decode_start) * 1000.0,
                    "decode_steps_ms": decode_steps_ms,
                    "output_tokens": len(generated_tokens),
                    "generated_tokens": generated_tokens,
                }
            except Exception as exc:
                result = {
                    "req_id": req_id,
                    "decode_worker_id": self.worker_id,
                    "error": str(exc),
                }
                print(
                    f"[Decode-{self.worker_id}] Error decoding {req_id}: {exc}",
                    flush=True,
                )

            with self.completed_lock:
                self.completed[req_id] = result

            callback_url = header.get("coord_callback_url")
            if callback_url:
                try:
                    http_post_json(
                        f"{callback_url.rstrip('/')}/decode_complete",
                        result,
                        timeout=30.0,
                    )
                except Exception as exc:
                    print(
                        f"[Decode-{self.worker_id}] Callback failed for {req_id}: {exc}",
                        flush=True,
                    )

            self.decode_queue.task_done()


def make_handler(engine: DecodeEngine):
    class DecodeHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                send_json_response(
                    self,
                    200,
                    {
                        "status": "ready" if engine.ready else "starting",
                        "role": "decode",
                        "worker_id": engine.worker_id,
                        "model": engine.model_name,
                        "optical_ip": engine.optical_ip,
                        "optical_port": engine.optical_port,
                        "queue_len": engine.decode_queue.qsize(),
                    },
                )
                return

            if self.path.startswith("/result/"):
                req_id = self.path[len("/result/"):]
                with engine.completed_lock:
                    res = engine.completed.get(req_id)
                if res is None:
                    send_json_response(self, 404, {"error": f"{req_id} not ready"})
                else:
                    send_json_response(self, 200, res)
                return

            send_json_response(self, 404, {"error": "Not found"})

        def do_POST(self):
            if self.path == "/reset":
                _ = read_json_body(self)
                with engine.completed_lock:
                    engine.completed.clear()
                send_json_response(self, 200, {"ok": True})
                return
            send_json_response(self, 404, {"error": "Not found"})

    return DecodeHTTPHandler


def main():
    parser = argparse.ArgumentParser(description="CloudLab Disaggregated Decode Worker")
    parser.add_argument("--worker-id", type=int, required=True, help="Decode ID (0 or 1)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Hugging Face model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--control-host", type=str, default="0.0.0.0", help="Control HTTP bind IP")
    parser.add_argument("--control-port", type=int, default=8100, help="Control HTTP port")
    parser.add_argument("--optical-ip", type=str, required=True, help="Optical data-plane IP (e.g., 10.10.1.3)")
    parser.add_argument("--optical-port", type=int, default=5000, help="Optical data-plane TCP port")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    args = parser.parse_args()

    engine = DecodeEngine(
        worker_id=args.worker_id,
        model_name=args.model,
        optical_ip=args.optical_ip,
        optical_port=args.optical_port,
        device=args.device,
    )
    server = ThreadingHTTPServer(
        (args.control_host, args.control_port), make_handler(engine)
    )
    print(
        f"[Decode-{args.worker_id}] Control HTTP listening on {args.control_host}:{args.control_port}"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
