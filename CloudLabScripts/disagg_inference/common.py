#!/usr/bin/env python3
"""
Shared utilities for 2-Prefill + 2-Decode disaggregated LLM inference over an
emulated Optical Circuit Switch (OCS).

Includes:
  - Hugging Face cache placement on /mydata when root/home disk space is tight
  - FP16 model & tokenizer loading for Pascal (sm_60) Tesla P100 GPUs
  - Zero-pickle contiguous FP16 KV-cache packing/unpacking
  - Framed TCP KV-cache transfer over the 10.10.1.x optical data plane
  - Stdlib HTTP/JSON client & handler helpers for the eno1 control plane
"""

import json
import os
import shutil
import socket
import struct
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
KV_MAGIC = b"OCSK"


def ensure_hf_cache_dir(min_home_free_gb: float = 18.0) -> str:
    """
    Redirects HF_HOME / HUGGINGFACE_HUB_CACHE to /mydata/hf_cache when the user's
    home filesystem has less than `min_home_free_gb` free and /mydata has more
    space available (prevents filling CloudLab's 16 GB root partition).
    """
    if os.environ.get("HF_HOME"):
        os.makedirs(os.environ["HF_HOME"], exist_ok=True)
        return os.environ["HF_HOME"]

    home_dir = os.path.expanduser("~")
    home_free = shutil.disk_usage(home_dir).free
    mydata_dir = "/mydata"

    if home_free < int(min_home_free_gb * (1024 ** 3)) and os.path.isdir(mydata_dir):
        mydata_free = shutil.disk_usage(mydata_dir).free
        if mydata_free > home_free and os.access(mydata_dir, os.W_OK):
            hf_dir = os.path.join(mydata_dir, "hf_cache")
            os.makedirs(hf_dir, exist_ok=True)
            os.environ["HF_HOME"] = hf_dir
            os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(hf_dir, "hub")
            return hf_dir

    default_cache = os.path.join(home_dir, ".cache", "huggingface")
    os.makedirs(default_cache, exist_ok=True)
    return default_cache


def load_model_and_tokenizer(model_name: str, device: str = "cuda"):
    """Loads tokenizer and FP16 model onto `device` in eval mode."""
    ensure_hf_cache_dir()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model = model.to(device=device, dtype=torch.float16)
    model.eval()

    # Verify default attention backend works on Pascal (sm_60); fall back to eager if needed.
    try:
        with torch.inference_mode():
            test_ids = torch.randint(10, 1000, (1, 4), device=device, dtype=torch.long)
            _ = model(input_ids=test_ids, use_cache=True)
    except RuntimeError:
        del model
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        )
        model = model.to(device=device, dtype=torch.float16)
        model.eval()

    return model, tokenizer


def extract_kv_pairs(past_key_values: Any) -> list[tuple[Any, Any]]:
    """
    Normalizes Hugging Face `past_key_values` (DynamicCache, legacy tuple/list,
    or newer `.layers` API) into a list of `(key_tensor, value_tensor)` tuples.
    """
    if isinstance(past_key_values, (tuple, list)):
        return [(pair[0], pair[1]) for pair in past_key_values]

    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))

    if hasattr(past_key_values, "layers"):
        pairs = []
        for layer in past_key_values.layers:
            if hasattr(layer, "keys") and hasattr(layer, "values"):
                pairs.append((layer.keys, layer.values))
            elif hasattr(layer, "key_cache") and hasattr(layer, "value_cache"):
                pairs.append((layer.key_cache, layer.value_cache))
        if pairs:
            return pairs

    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
        return [(pair[0], pair[1]) for pair in legacy]

    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)}")


def pack_kv_to_numpy(past_key_values: Any) -> tuple[dict, Any]:
    """
    Stacks all (K, V) layer tensors on GPU into one contiguous float16 tensor
    [2*L, B, H, S, D], performs a single PCIe D2H copy, and returns (meta, np_arr).
    """
    import numpy as np
    import torch

    kv_pairs = extract_kv_pairs(past_key_values)
    num_layers = len(kv_pairs)
    flat_tensors = [t for pair in kv_pairs for t in pair]
    stacked = torch.stack(flat_tensors, dim=0).to(dtype=torch.float16).contiguous()

    _, batch, num_kv_heads, seq_len, head_dim = stacked.shape
    cpu_arr = np.ascontiguousarray(stacked.detach().cpu().numpy(), dtype=np.float16)
    meta = {
        "num_layers": int(num_layers),
        "batch": int(batch),
        "num_kv_heads": int(num_kv_heads),
        "seq_len": int(seq_len),
        "head_dim": int(head_dim),
        "nbytes": int(cpu_arr.nbytes),
    }
    return meta, cpu_arr


def unpack_bytes_to_cache(meta: dict, raw_bytes: Any, device: str = "cuda"):
    """
    Copies raw contiguous FP16 KV bytes to `device` in a single H2D transfer
    and reconstructs a Hugging Face `DynamicCache` (or legacy tuple fallback).
    """
    import numpy as np
    import torch

    num_layers = int(meta["num_layers"])
    batch = int(meta["batch"])
    num_kv_heads = int(meta["num_kv_heads"])
    seq_len = int(meta["seq_len"])
    head_dim = int(meta["head_dim"])

    arr = np.frombuffer(raw_bytes, dtype=np.float16).reshape(
        2 * num_layers, batch, num_kv_heads, seq_len, head_dim
    )
    packed_gpu = torch.from_numpy(arr).to(device=device, dtype=torch.float16)

    try:
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        for layer_idx in range(num_layers):
            k = packed_gpu[2 * layer_idx]
            v = packed_gpu[2 * layer_idx + 1]
            cache.update(k, v, layer_idx)
        return cache
    except Exception:
        return tuple(
            (packed_gpu[2 * layer_idx], packed_gpu[2 * layer_idx + 1])
            for layer_idx in range(num_layers)
        )


def recv_exact_into(sock: socket.socket, buf: memoryview) -> None:
    """Receives exactly `len(buf)` bytes from `sock` directly into `buf`."""
    total = len(buf)
    offset = 0
    while offset < total:
        n = sock.recv_into(buf[offset:])
        if n == 0:
            raise EOFError(
                f"Socket closed prematurely after {offset}/{total} bytes."
            )
        offset += n


def recv_exact_bytes(sock: socket.socket, nbytes: int) -> bytearray:
    """Receives exactly `nbytes` bytes from `sock`."""
    buf = bytearray(nbytes)
    recv_exact_into(sock, memoryview(buf))
    return buf


def send_kv_ack(conn: socket.socket, ack_dict: dict) -> None:
    """Sends a length-prefixed JSON ACK back over `conn`."""
    payload = json.dumps(ack_dict).encode("utf-8")
    conn.sendall(struct.pack("!I", len(payload)) + payload)


def recv_kv_ack(conn: socket.socket) -> dict:
    """Receives a length-prefixed JSON ACK from `conn`."""
    (ack_len,) = struct.unpack("!I", recv_exact_bytes(conn, 4))
    ack_bytes = recv_exact_bytes(conn, ack_len)
    return json.loads(ack_bytes.decode("utf-8"))


def send_kv_over_optical(
    src_optical_ip: str,
    dst_optical_ip: str,
    dst_port: int,
    header: dict,
    payload_mv: memoryview,
    timeout: float = 60.0,
) -> dict:
    """
    Streams a framed KV-cache payload strictly over the optical data plane
    from `src_optical_ip` to `(dst_optical_ip, dst_port)` and waits for ACK.
    """
    hdr_bytes = json.dumps(header).encode("utf-8")
    preamble = KV_MAGIC + struct.pack("!I", len(hdr_bytes)) + hdr_bytes

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        if src_optical_ip and src_optical_ip != "0.0.0.0":
            sock.bind((src_optical_ip, 0))
        sock.connect((dst_optical_ip, int(dst_port)))
        sock.sendall(preamble)
        if len(payload_mv) > 0:
            sock.sendall(payload_mv)
        return recv_kv_ack(sock)
    finally:
        sock.close()


def recv_kv_frame(conn: socket.socket) -> tuple[dict, bytearray]:
    """Reads one framed KV-cache payload from `conn` into a pre-allocated bytearray."""
    magic = bytes(recv_exact_bytes(conn, 4))
    if magic != KV_MAGIC:
        raise ValueError(f"Invalid KV frame magic: {magic!r}")
    (hdr_len,) = struct.unpack("!I", recv_exact_bytes(conn, 4))
    hdr_bytes = recv_exact_bytes(conn, hdr_len)
    header = json.loads(hdr_bytes.decode("utf-8"))

    nbytes = int(header["kv_meta"]["nbytes"])
    raw_buf = bytearray(nbytes)
    if nbytes > 0:
        recv_exact_into(conn, memoryview(raw_buf))
    return header, raw_buf


def http_get_json(url: str, timeout: float = 30.0) -> dict:
    """Performs a GET request and parses the JSON response."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP GET {url} failed ({exc.code}): {body}") from exc


def http_post_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    """Performs a POST request with JSON body and parses the JSON response."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP POST {url} failed ({exc.code}): {body}") from exc


def read_json_body(handler) -> dict:
    """Reads and parses a JSON request body inside a BaseHTTPRequestHandler."""
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length) if length > 0 else b"{}"
    return json.loads(raw.decode("utf-8"))


def send_json_response(handler, code: int, payload: dict) -> None:
    """Writes a JSON response inside a BaseHTTPRequestHandler."""
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
