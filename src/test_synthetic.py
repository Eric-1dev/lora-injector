#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tiny end-to-end test of merge_ru_fix.py on a synthetic GGUF pair (a few KB).

Builds:
  * model.gguf  - 3 Q6_K tensors, `output.weight` [256 x 64] in the middle of the file
  * lora.gguf   - F16 rank-1 LoRA targeting only output.weight (A [256 x 1], B [64 x 1])

then runs: inspect -> merge -> verify, and checks:
  * output file size equals input size,
  * bytes outside output.weight are untouched,
  * dequantized merged weights match W + B*A up to Q6_K error.
"""
from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import merge_ru_fix as m  # noqa: E402


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_str(key: str, val: str) -> bytes:
    return gguf_str(key) + struct.pack("<I", 8) + gguf_str(val)


def kv_u32(key: str, val: int) -> bytes:
    return gguf_str(key) + struct.pack("<II", 4, val)


def kv_f32(key: str, val: float) -> bytes:
    return gguf_str(key) + struct.pack("<If", 6, val)


def write_gguf(path: Path, tensors, kvs: bytes, align: int = 32):
    """tensors: list of (name, dims, type, raw_bytes)."""
    out = bytearray()
    out += b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0)  # n_kv patched below
    # count kvs by parsing our own blob is silly; caller passes n_kv
    raise NotImplementedError


def build_gguf(path: Path, kvs: list, tensors: list, align: int = 32):
    """kvs: list of raw kv blobs; tensors: list of (name, dims tuple, type, raw bytes)."""
    head = bytearray()
    head += b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k in kvs:
        head += k
    # tensor infos: offsets are relative to data start, aligned
    offset = 0
    infos = bytearray()
    datas = []
    for name, dims, tt, raw in tensors:
        offset = m.align_up(offset, align)
        infos += gguf_str(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        infos += struct.pack("<IQ", tt, offset)
        datas.append((offset, raw))
        offset += len(raw)
    data_start = m.align_up(len(head) + len(infos), align)
    total = data_start + offset
    buf = bytearray(total)
    buf[0:len(head)] = head
    buf[len(head):len(head) + len(infos)] = infos
    for off, raw in datas:
        buf[data_start + off:data_start + off + len(raw)] = raw
    path.write_bytes(bytes(buf))
    return data_start


def main() -> int:
    rng = np.random.default_rng(7)
    tmp = Path(tempfile.mkdtemp(prefix="rufix_test_"))
    try:
        hidden, vocab, other_rows = 256, 64, 8
        # three tensors; output.weight is in the middle so both copy phases are exercised
        w_src = (rng.standard_normal((vocab, hidden)) * 0.02).astype(np.float32)
        w_bytes = m.quant_q6_k(w_src.reshape(vocab, hidden)).tobytes()
        o1_bytes = (rng.integers(0, 256, size=(other_rows, 210), dtype=np.uint8)).tobytes()
        o2_bytes = (rng.integers(0, 256, size=(4, 210), dtype=np.uint8)).tobytes()
        kvs = [
            kv_str("general.architecture", "qwen4exp"),
            kv_str("general.type", "model"),
            kv_str("general.name", "synthetic"),
            kv_u32("general.alignment", 32),
        ]
        model_path = tmp / "model.gguf"
        tensors = [
            ("blk.0.ffn_gate_exps.weight", (256, other_rows), m.GGML_TYPE_Q6_K, o1_bytes),
            ("output.weight", (hidden, vocab), m.GGML_TYPE_Q6_K, w_bytes),
            ("token_embd.weight", (256, 4), m.GGML_TYPE_Q6_K, o2_bytes),
        ]
        build_gguf(model_path, kvs, tensors)

        # rank-1 LoRA in F16
        rank = 1
        a = (rng.standard_normal((hidden, rank)) * 0.01).astype(np.float16)   # gguf dims (hidden, rank)
        b = (rng.standard_normal((rank, vocab)) * 0.5).astype(np.float16)     # gguf dims (rank, vocab)
        lora_kvs = [
            kv_str("general.architecture", "qwen4exp"),
            kv_str("general.type", "adapter"),
            kv_str("adapter.type", "lora"),
            kv_f32("adapter.lora.alpha", 1.0),
        ]
        lora_path = tmp / "lora.gguf"
        build_gguf(lora_path, lora_kvs, [
            ("output.weight.lora_a", (hidden, rank), m.GGML_TYPE_F16, a.tobytes()),
            ("output.weight.lora_b", (rank, vocab), m.GGML_TYPE_F16, b.tobytes()),
        ])

        merged = tmp / "merged.gguf"
        py = sys.executable
        script = str(HERE / "merge_ru_fix.py")
        for argv in (
            [py, script, "inspect", "--model", str(model_path), "--lora", str(lora_path), "--rows", "8"],
            [py, script, "merge", "--model", str(model_path), "--lora", str(lora_path), "--out", str(merged), "--rows-per-chunk", "16", "--quiet"],
            [py, script, "verify", "--original", str(model_path), "--merged", str(merged), "--lora", str(lora_path), "--rows-per-chunk", "16", "--quiet"],
        ):
            r = subprocess.run(argv, capture_output=True, text=True)
            print("$", " ".join(Path(x).name if "\\" in x or "/" in x else x for x in argv[2:]))
            print(r.stdout.strip())
            if r.returncode != 0:
                print("STDERR:", r.stderr)
                return 1

        # independent numeric check of merged weights vs W + B*A
        gm = m.GGUFFile(merged)
        w = gm.by_name["output.weight"]
        blocks = np.frombuffer(gm.read_tensor_bytes(w), dtype=np.uint8).reshape(-1, m.Q6_K_BLOCK_BYTES)
        Wm = m.dequant_q6_k(blocks).reshape(vocab, hidden)
        delta = (b.astype(np.float32).T.reshape(vocab, 1) @ a.astype(np.float32).reshape(1, hidden))
        err = Wm - (w_src + delta)
        err_rms = float(np.sqrt(np.mean(err.astype(np.float64) ** 2)))
        tgt_rms = float(np.sqrt(np.mean((w_src + delta).astype(np.float64) ** 2)))
        d_rms = float(np.sqrt(np.mean(delta.astype(np.float64) ** 2)))
        print(f"independent check: target RMS={tgt_rms:.6f}, delta RMS={d_rms:.6f}, |Wm-(W+delta)| RMS={err_rms:.6f} ({100*err_rms/tgt_rms:.3f}%)")
        # the delta must visibly move rows: compare merged vs original
        Wo = m.dequant_q6_k(np.frombuffer(m.GGUFFile(model_path).read_tensor_bytes(m.GGUFFile(model_path).by_name["output.weight"]), dtype=np.uint8).reshape(-1, m.Q6_K_BLOCK_BYTES)).reshape(vocab, hidden)
        move = Wo + delta - Wm
        move_rms = float(np.sqrt(np.mean(move.astype(np.float64) ** 2)))
        print(f"|Wm-(Wo+delta)| RMS={move_rms:.6f}")
        if not (err_rms < 0.35 * d_rms + 1e-9 or err_rms / tgt_rms < 0.01):
            print("FAIL: merged weights deviate from W+delta too much")
            return 1
        print("SYNTHETIC TEST OK")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
