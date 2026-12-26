#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
merge_ru_fix.py — merge a GGUF LoRA into the `output.weight` (lm_head) tensor of a
Qwen4 GGUF file, in place inside a NEW copy of the model, keeping every other byte,
the file size and every tensor offset identical.

Why this works for Qwen4-35B-A3B UD-IQ4_XS + Russian-Fix LoRA:
  * the LoRA is rank-1 and targets only `output.weight`;
  * in UD-IQ4_XS `output.weight` is a separate Q6_K tensor [2048 x 248320];
  * keeping it Q6_K means the file size and all offsets (including experts) do not move,
    so an existing Strata pack / native_experts.txt stays valid.

Commands:
  inspect   show model / LoRA tensors, validate compatibility, estimate delta size (no writes)
  merge     copy model to --out and patch only output.weight (never modifies --model)
  verify    compare original and merged: bytes outside output.weight must be identical,
            inside: merged - original must match B*A (up to Q6_K quantization error)
  self-test in-memory Q6_K round-trip; with --model also tests on real output.weight rows

Requires: Python 3.9+ and numpy. No external GGUF package needed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.stderr.write("ERROR: numpy is required (python -m pip install numpy)\n")
    raise

# ----------------------------------------------------------------------------
# GGML / GGUF constants
# ----------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
    39: "MXFP4",
}

# ggml block sizes: (elements per block, bytes per block)
_QUANT_BLOCKS = {
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_Q8_K: (256, 292),
}
_FLOAT_ITEMSIZE = {GGML_TYPE_F32: 4, GGML_TYPE_F16: 2, GGML_TYPE_BF16: 2}

QK_K = 256
Q6_K_BLOCK_BYTES = 210
QK8_0 = 32
Q8_0_BLOCK_BYTES = 34


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def die(msg: str, code: int = 1) -> "None":
    sys.stderr.write("ERROR: " + msg + "\n")
    raise SystemExit(code)


def fmt_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000.0 or unit == "TB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000.0
    return f"{n:.2f} TB"


def human_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def read_exact(f: BinaryIO, n: int) -> bytes:
    """Read exactly n bytes (local files can return short reads)."""
    chunks = []
    remaining = n
    while remaining > 0:
        b = f.read(min(remaining, 1 << 26))
        if not b:
            raise EOFError(f"unexpected EOF: wanted {n} bytes, got {n - remaining}")
        chunks.append(b)
        remaining -= len(b)
    return b"".join(chunks) if len(chunks) != 1 else chunks[0]


# ----------------------------------------------------------------------------
# GGUF header reader
# ----------------------------------------------------------------------------
# GGUF metadata value types
_KV_SCALAR = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_KV_STRING = 8
_KV_ARRAY = 9

_WANTED_META = {
    "general.architecture", "general.name", "general.type", "general.file_type",
    "general.quantization_version", "general.alignment", "general.size_label",
    "adapter.type", "adapter.lora.alpha", "adapter.lora.rank",
    "split.count", "split.no", "split.tensors.count",
}


@dataclass
class TensorInfo:
    name: str
    dims: tuple
    ggml_type: int
    offset: int  # relative to tensor-data start

    @property
    def ne(self) -> int:
        n = 1
        for d in self.dims:
            n *= int(d)
        return n

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.ggml_type, f"type{self.ggml_type}")

    def nbytes(self) -> Optional[int]:
        n = self.ne
        if self.ggml_type in _FLOAT_ITEMSIZE:
            return n * _FLOAT_ITEMSIZE[self.ggml_type]
        if self.ggml_type in _QUANT_BLOCKS:
            blk, size = _QUANT_BLOCKS[self.ggml_type]
            if n % blk:
                return None
            return n // blk * size
        return None


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", read_exact(f, 8))[0]


def _read_string(f: BinaryIO) -> str:
    n = _read_u64(f)
    return read_exact(f, n).decode("utf-8", "replace")


def _skip_array(f: BinaryIO) -> None:
    et = _read_u32(f)
    count = _read_u64(f)
    if et == _KV_STRING:
        for _ in range(count):
            n = _read_u64(f)
            f.seek(n, os.SEEK_CUR)
    elif et in _KV_SCALAR:
        f.seek(_KV_SCALAR[et][1] * count, os.SEEK_CUR)
    else:
        raise ValueError(f"unsupported GGUF array element type {et}")


class GGUFFile:
    """Minimal read-only GGUF header/index parser (GGUF v3, little-endian)."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(str(self.path))
        self.file_size = self.path.stat().st_size
        self.metadata: dict = {}
        self.tensors: list = []
        self.by_name: dict = {}
        with open(self.path, "rb") as f:
            self._parse(f)

    def _parse(self, f: BinaryIO) -> None:
        magic = read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path}: not a GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")
        self.version = version
        for _ in range(n_kv):
            key = _read_string(f)
            vtype = _read_u32(f)
            if vtype == _KV_STRING:
                val = _read_string(f)
                store = True
            elif vtype in _KV_SCALAR:
                fmt, size = _KV_SCALAR[vtype]
                val = struct.unpack(fmt, read_exact(f, size))[0]
                store = True
            elif vtype == _KV_ARRAY:
                _skip_array(f)
                val = None
                store = False
            else:
                raise ValueError(f"{self.path}: unsupported metadata value type {vtype} for key {key!r}")
            if store and (key in _WANTED_META or key.startswith("general.") or key.startswith("adapter.")):
                self.metadata[key] = val
        for _ in range(n_tensors):
            name = _read_string(f)
            nd = _read_u32(f)
            dims = tuple(struct.unpack("<" + "Q" * nd, read_exact(f, 8 * nd)))
            tt, off = struct.unpack("<IQ", read_exact(f, 12))
            t = TensorInfo(name=name, dims=dims, ggml_type=tt, offset=off)
            self.tensors.append(t)
            self.by_name[name] = t
        alignment = self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        try:
            alignment = int(alignment)
        except Exception:
            alignment = GGUF_DEFAULT_ALIGNMENT
        if alignment <= 0 or (alignment & (alignment - 1)):
            alignment = GGUF_DEFAULT_ALIGNMENT
        self.alignment = alignment
        self.data_start = align_up(f.tell(), alignment)
        self.header_size = self.data_start

    def abs_offset(self, t: TensorInfo) -> int:
        return self.data_start + t.offset

    def read_tensor_bytes(self, t: TensorInfo, max_bytes: Optional[int] = None) -> bytes:
        n = t.nbytes()
        if n is None:
            raise ValueError(f"tensor {t.name}: size unknown for type {t.type_name}")
        if max_bytes is not None:
            n = min(n, max_bytes)
        with open(self.path, "rb") as f:
            f.seek(self.abs_offset(t))
            return read_exact(f, n)


# ----------------------------------------------------------------------------
# Q6_K dequantize / quantize (reference order: ggml quantize_row_q6_K_ref)
# ----------------------------------------------------------------------------
def dequant_q6_k(blocks: "np.ndarray") -> "np.ndarray":
    """blocks: uint8 (B, 210) -> float32 (B, 256), layout matches ggml dequantize_row_q6_K."""
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8)
    if blocks.ndim != 2 or blocks.shape[1] != Q6_K_BLOCK_BYTES:
        raise ValueError(f"dequant_q6_k: expected (B,{Q6_K_BLOCK_BYTES}), got {blocks.shape}")
    B = blocks.shape[0]
    ql = blocks[:, :128]
    qh = blocks[:, 128:192]
    scales = blocks[:, 192:208].view(np.int8).astype(np.float32)  # (B, 16)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(B)

    halves = []
    for h in range(2):
        ql_h = ql[:, h * 64:(h + 1) * 64]
        qh_h = qh[:, h * 32:(h + 1) * 32]
        lo = ql_h[:, :32]
        hi = ql_h[:, 32:64]
        q1 = ((lo & 0x0F) | ((qh_h & 3) << 4)).astype(np.int16) - 32
        q2 = ((hi & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((lo >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((hi >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
        qs = np.stack((q1, q2, q3, q4), axis=1).astype(np.float32)      # (B, 4, 32)
        sc_h = scales[:, h * 8:(h + 1) * 8].reshape(B, 4, 2)            # (B, 4, 2)
        sc_l = np.repeat(sc_h, 16, axis=2).reshape(B, 4, 32)            # (B, 4, 32)
        halves.append((d[:, None, None] * sc_l * qs).reshape(B, 128))
    return np.concatenate(halves, axis=1)


def _make_qx_quants_16_32(x: "np.ndarray"):
    """Vectorized ggml make_qx_quants(n=16, nmax=32, rmse_type=1, qw=NULL).

    x: float32 (G, 16). Returns (scale float32 (G,), L uint8 (G, 16) with values 0..63).
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    G = x.shape[0]
    absx = np.abs(x)
    amax = absx.max(axis=1)
    mx = x[np.arange(G), absx.argmax(axis=1)].astype(np.float32)
    zero = amax < np.float32(1e-15)
    mx_safe = np.where(zero, np.float32(1.0), mx).astype(np.float32)
    w = x * x

    def quant_l(iscale: "np.ndarray") -> "np.ndarray":
        l = np.rint(x * iscale[:, None]).astype(np.int32)  # round-to-nearest-even (ggml nearest_int)
        np.clip(l, -32, 31, out=l)
        return l

    def sums(l: "np.ndarray"):
        lf = l.astype(np.float32)
        sumlx = np.sum(w * x * lf, axis=1, dtype=np.float32)
        suml2 = np.sum(w * lf * lf, axis=1, dtype=np.float32)
        return sumlx, suml2

    # initial candidate: iscale = -nmax / max
    iscale0 = (np.float32(-32.0) / mx_safe).astype(np.float32)
    l = quant_l(iscale0)
    bestL = (l + 32).astype(np.uint8)
    sumlx, suml2 = sums(l)
    scale = np.where(suml2 != 0, sumlx / np.where(suml2 != 0, suml2, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
    best = (scale * sumlx).astype(np.float32)

    # refinement over is = -9..9 (skip 0)
    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        iscale = (np.float32(-(32.0 + 0.1 * is_)) / mx_safe).astype(np.float32)
        l = quant_l(iscale)
        sumlx, suml2 = sums(l)
        cond = (suml2 > 0) & (sumlx * sumlx > best * suml2)
        if cond.any():
            Lc = (l + 32).astype(np.uint8)
            scale_c = np.where(cond, sumlx / np.where(cond, suml2, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
            best_c = (scale_c * sumlx).astype(np.float32)
            bestL[cond] = Lc[cond]
            scale[cond] = scale_c[cond]
            best[cond] = best_c[cond]

    bestL[zero] = 0
    scale[zero] = np.float32(0.0)
    return scale.astype(np.float32), bestL


def quant_q6_k(x: "np.ndarray") -> "np.ndarray":
    """x: float32 (B, 256) -> uint8 (B, 210). Mirrors quantize_row_q6_K_ref."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != QK_K:
        raise ValueError(f"quant_q6_k: expected (B,{QK_K}), got {x.shape}")
    B = x.shape[0]

    # 1) per 16-value group: scale candidates, L in 0..63
    scales, L = _make_qx_quants_16_32(x.reshape(B * 16, 16))
    scales = scales.reshape(B, 16)
    L = L.reshape(B, 256)

    # 2) per block: choose d = fp16(1/iscale) and int8 scales
    abs_sc = np.abs(scales)
    max_abs = abs_sc.max(axis=1)
    max_scale = scales[np.arange(B), abs_sc.argmax(axis=1)].astype(np.float32)
    zero_blk = max_abs < np.float32(1e-15)
    ms_safe = np.where(zero_blk, np.float32(1.0), max_scale).astype(np.float32)

    iscale = (np.float32(-128.0) / ms_safe).astype(np.float32)
    d_fp16 = (np.float32(1.0) / iscale).astype(np.float16)
    scales_i = np.clip(np.rint(iscale[:, None] * scales).astype(np.int32), -128, 127).astype(np.int8)

    # 3) recompute L with effective d = fp16(d) * int8_scale where d != 0
    d_eff = (d_fp16.astype(np.float32)[:, None] * scales_i.astype(np.float32)).astype(np.float32)  # (B,16)
    nz = d_eff != 0
    d_safe = np.where(nz, d_eff, np.float32(1.0)).astype(np.float32)
    xg = x.reshape(B, 16, 16)
    l_new = np.rint(xg / d_safe[:, :, None]).astype(np.int32)
    np.clip(l_new, -32, 31, out=l_new)
    L_new = (l_new + 32).astype(np.uint8).reshape(B, 16, 16)

    L3 = L.reshape(B, 16, 16)
    L = np.where(nz[:, :, None], L_new, L3).reshape(B, 256)

    # 4) zero blocks are all-zero
    if zero_blk.any():
        scales_i[zero_blk] = 0
        d_fp16 = d_fp16.copy()
        d_fp16[zero_blk] = np.float16(0.0)
        L[zero_blk] = 0

    # 5) pack into the 210-byte block
    out = np.empty((B, Q6_K_BLOCK_BYTES), dtype=np.uint8)
    for h in range(2):
        Lh = L[:, h * 128:(h + 1) * 128]
        L1 = Lh[:, 0:32]
        L2 = Lh[:, 32:64]
        L3p = Lh[:, 64:96]
        L4 = Lh[:, 96:128]
        ql_lo = (L1 & np.uint8(0x0F)) | ((L3p & np.uint8(0x0F)) << np.uint8(4))
        ql_hi = (L2 & np.uint8(0x0F)) | ((L4 & np.uint8(0x0F)) << np.uint8(4))
        qh = ((L1 >> np.uint8(4)) | ((L2 >> np.uint8(4)) << np.uint8(2)) |
              ((L3p >> np.uint8(4)) << np.uint8(4)) | ((L4 >> np.uint8(4)) << np.uint8(6)))
        out[:, h * 64:h * 64 + 32] = ql_lo
        out[:, h * 64 + 32:h * 64 + 64] = ql_hi
        out[:, 128 + h * 32:128 + h * 32 + 32] = qh
    out[:, 192:208] = scales_i.view(np.uint8)
    out[:, 208:210] = d_fp16.astype("<f2").view(np.uint8).reshape(B, 2)
    return out


# ----------------------------------------------------------------------------
# Q8_0 dequantize / quantize (reference order: ggml quantize_row_q8_0_ref)
# ----------------------------------------------------------------------------
def dequant_q8_0(blocks: "np.ndarray") -> "np.ndarray":
    """blocks: uint8 (B, 34) -> float32 (B, 32). Layout: fp16 d + 32 int8 qs."""
    blocks = np.ascontiguousarray(blocks, dtype=np.uint8)
    if blocks.ndim != 2 or blocks.shape[1] != Q8_0_BLOCK_BYTES:
        raise ValueError(f"dequant_q8_0: expected (B,{Q8_0_BLOCK_BYTES}), got {blocks.shape}")
    B = blocks.shape[0]
    d = np.ascontiguousarray(blocks[:, :2]).view(np.float16).reshape(B).astype(np.float32)
    qs = np.ascontiguousarray(blocks[:, 2:]).view(np.int8).astype(np.float32)
    return (d[:, None] * qs).astype(np.float32)


def quant_q8_0(x: "np.ndarray") -> "np.ndarray":
    """x: float32 (B, 32) -> uint8 (B, 34). Mirrors quantize_row_q8_0_ref."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != QK8_0:
        raise ValueError(f"quant_q8_0: expected (B,{QK8_0}), got {x.shape}")
    B = x.shape[0]
    amax = np.abs(x).max(axis=1).astype(np.float32)
    d = (amax / np.float32(127.0)).astype(np.float32)
    d_safe = np.where(d > 0, d, np.float32(1.0)).astype(np.float32)
    id_ = np.where(d > 0, np.float32(1.0) / d_safe, np.float32(0.0)).astype(np.float32)
    q = np.rint(x * id_[:, None]).astype(np.int32)
    np.clip(q, -127, 127, out=q)
    out = np.empty((B, Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).astype("<f2").view(np.uint8).reshape(B, 2)
    out[:, 2:] = q.astype(np.int8).view(np.uint8)
    return out


def _quant_layout(ggml_type: int):
    """Return (block_elems, block_bytes) for output.weight types this script merges."""
    if ggml_type == GGML_TYPE_Q6_K:
        return QK_K, Q6_K_BLOCK_BYTES
    if ggml_type == GGML_TYPE_Q8_0:
        return QK8_0, Q8_0_BLOCK_BYTES
    raise ValueError(f"unsupported output.weight quantization type: {GGML_TYPE_NAMES.get(ggml_type, ggml_type)}")


def _dequant_blocks(ggml_type: int, blocks: "np.ndarray") -> "np.ndarray":
    if ggml_type == GGML_TYPE_Q6_K:
        return dequant_q6_k(blocks)
    if ggml_type == GGML_TYPE_Q8_0:
        return dequant_q8_0(blocks)
    raise ValueError(f"unsupported quantization type {ggml_type}")


def _quant_blocks(ggml_type: int, x: "np.ndarray") -> "np.ndarray":
    if ggml_type == GGML_TYPE_Q6_K:
        return quant_q6_k(x)
    if ggml_type == GGML_TYPE_Q8_0:
        return quant_q8_0(x)
    raise ValueError(f"unsupported quantization type {ggml_type}")


# ----------------------------------------------------------------------------
# LoRA loading
# ----------------------------------------------------------------------------
@dataclass
class LoraTarget:
    target: str
    a: "np.ndarray"      # float32 (rank, hidden)
    b: "np.ndarray"      # float32 (vocab, rank)
    alpha: float
    rank: int
    hidden: int
    vocab: int

    @property
    def scale(self) -> float:
        return self.alpha / float(self.rank)

    def delta_rows(self, start: int, end: int) -> "np.ndarray":
        """(end-start) x hidden float32: scale * B[start:end] @ A"""
        if self.rank == 1:
            return np.outer(self.b[start:end, 0], self.a[0, :]).astype(np.float32) * np.float32(self.scale)
        return (self.b[start:end, :] @ self.a).astype(np.float32) * np.float32(self.scale)

    def frobenius_norm_sq(self) -> float:
        # ||scale * B A||_F^2 = scale^2 * tr((B^T B)(A A^T)) = scale^2 * sum((B^T B) * (A A^T)^T)
        g = self.b.T.astype(np.float64) @ self.b.astype(np.float64)   # (r, r)
        h = self.a.astype(np.float64) @ self.a.T.astype(np.float64)   # (r, r)
        return float(self.scale ** 2 * np.sum(g * h.T))


def read_float_tensor(g: GGUFFile, t: TensorInfo) -> "np.ndarray":
    if t.ggml_type == GGML_TYPE_F32:
        raw = g.read_tensor_bytes(t)
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if t.ggml_type == GGML_TYPE_F16:
        raw = g.read_tensor_bytes(t)
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if t.ggml_type == GGML_TYPE_BF16:
        raw = g.read_tensor_bytes(t)
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u << 16).view(np.float32).astype(np.float32)
    raise ValueError(f"LoRA tensor {t.name}: unsupported dtype {t.type_name} (need F16/F32/BF16)")


def load_lora(lora_path: Path, model: GGUFFile) -> dict:
    """Parse a GGUF LoRA adapter. Returns {target_name: LoraTarget}."""
    g = GGUFFile(lora_path)
    md = g.metadata
    gtype = md.get("general.type")
    atype = md.get("adapter.type")
    if gtype is not None and gtype != "adapter":
        raise ValueError(f"{lora_path}: general.type={gtype!r}, expected 'adapter'")
    if atype is not None and atype != "lora":
        raise ValueError(f"{lora_path}: adapter.type={atype!r}, expected 'lora'")
    arch = md.get("general.architecture")
    model_arch = model.metadata.get("general.architecture")
    if arch is not None and model_arch is not None and arch != model_arch:
        raise ValueError(f"architecture mismatch: model={model_arch!r}, LoRA={arch!r}")

    alpha_meta = md.get("adapter.lora.alpha")
    a_tensors = {t.name[:-len(".lora_a")]: t for t in g.tensors if t.name.endswith(".lora_a")}
    b_tensors = {t.name[:-len(".lora_b")]: t for t in g.tensors if t.name.endswith(".lora_b")}
    if not a_tensors and not b_tensors:
        raise ValueError(f"{lora_path}: no *.lora_a / *.lora_b tensors found")
    a_names, b_names = set(a_tensors), set(b_tensors)
    if a_names != b_names:
        raise ValueError(f"LoRA A/B mismatch: only-A={sorted(a_names - b_names)}, only-B={sorted(b_names - a_names)}")

    targets = {}
    for name in sorted(a_names):
        ta, tb = a_tensors[name], b_tensors[name]
        if len(ta.dims) != 2 or len(tb.dims) != 2:
            raise ValueError(f"LoRA target {name}: expected 2-D A and B, got {ta.dims} and {tb.dims}")
        hidden, rank = int(ta.dims[0]), int(ta.dims[1])
        rank_b, vocab = int(tb.dims[0]), int(tb.dims[1])
        if rank != rank_b:
            raise ValueError(f"LoRA target {name}: rank mismatch A={rank}, B={rank_b}")
        alpha = float(alpha_meta) if alpha_meta is not None else float(rank)
        a = read_float_tensor(g, ta).reshape(rank, hidden)
        b = read_float_tensor(g, tb).reshape(vocab, rank)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"LoRA target {name}: non-finite values in A/B")
        targets[name] = LoraTarget(target=name, a=a, b=b, alpha=alpha, rank=rank, hidden=hidden, vocab=vocab)
    return targets


# ----------------------------------------------------------------------------
# Model / LoRA validation shared by inspect / merge / verify
# ----------------------------------------------------------------------------
def get_output_tensor(model: GGUFFile) -> TensorInfo:
    t = model.by_name.get("output.weight")
    if t is None:
        raise ValueError("model has no 'output.weight' tensor (tied embeddings? not supported by this script)")
    if len(t.dims) != 2:
        raise ValueError(f"output.weight: expected 2-D [hidden, vocab], got dims {t.dims}")
    if t.ggml_type not in (GGML_TYPE_Q6_K, GGML_TYPE_Q8_0):
        raise ValueError(
            f"output.weight is {t.type_name} (type {t.ggml_type}); this script merges only Q6_K and Q8_0. "
            "Do not guess: inspect the tensor type and extend the script before merging."
        )
    n = t.nbytes()
    if n is None:
        raise ValueError("output.weight: size is not a multiple of its quantization block")
    start = model.abs_offset(t)
    end = start + n
    if end > model.file_size:
        raise ValueError(
            f"model file is incomplete: output.weight ends at {end}, file size is {model.file_size}. "
            "Wait for the download to finish."
        )
    return t


def validate_merge_inputs(model_path: Path, lora_path: Path, require_output_only: bool = True):
    model = GGUFFile(model_path)
    if str(model_path).lower().endswith(".part"):
        raise ValueError("model path is a .part download; wait until it is fully downloaded")
    w = get_output_tensor(model)
    hidden, vocab = int(w.dims[0]), int(w.dims[1])
    blk, _ = _quant_layout(w.ggml_type)
    if hidden % blk != 0:
        raise ValueError(f"output.weight hidden={hidden} is not a multiple of {blk}")
    targets = load_lora(lora_path, model)
    if require_output_only and set(targets) != {"output.weight"}:
        raise ValueError(
            "this script supports a LoRA that targets ONLY output.weight; found targets: "
            + ", ".join(sorted(targets))
            + ". A general LoRA (e.g. abliteration) changes more tensors and needs a different merger."
        )
    lt = targets.get("output.weight")
    if lt is None:
        raise ValueError("LoRA has no output.weight adapter")
    if lt.hidden != hidden or lt.vocab != vocab:
        raise ValueError(
            f"LoRA/output.weight shape mismatch: LoRA A=[{lt.hidden} x {lt.rank}], B=[{lt.vocab} x {lt.rank}], "
            f"output.weight dims=({hidden}, {vocab})"
        )
    return model, w, lt


# ----------------------------------------------------------------------------
# inspect
# ----------------------------------------------------------------------------
def cmd_inspect(args) -> int:
    model_path = Path(args.model)
    print(f"Model: {model_path}")
    model = GGUFFile(model_path)
    print(f"  size: {model.file_size:,} bytes ({fmt_bytes(model.file_size)})")
    print(f"  GGUF v{model.version}, tensors={len(model.tensors)}, data_start={model.data_start:,} (alignment {model.alignment})")
    for k in ("general.architecture", "general.name", "general.type", "general.file_type",
              "general.quantization_version", "split.count", "split.no", "split.tensors.count"):
        if k in model.metadata:
            print(f"  {k} = {model.metadata[k]}")
    w = model.by_name.get("output.weight")
    if w is None:
        print("  output.weight: MISSING (tied embeddings are not supported by this script)")
    else:
        n = w.nbytes()
        start = model.abs_offset(w)
        end = start + (n or 0)
        print(f"  output.weight: type={w.type_name} ({w.ggml_type}) dims={w.dims} (hidden={w.dims[0]}, vocab={w.dims[1]})")
        print(f"    relative offset={w.offset:,}, file range=[{start:,}, {end:,}), bytes={n:,} ({fmt_bytes(n or 0)})")
        print(f"    file_size - end = {model.file_size - end:,} bytes (tensors stored after output.weight unchanged)")
        for other in model.tensors:
            if other.name == "output.weight":
                continue
            on = other.nbytes()
            if on is None:
                continue
            os_, oe = model.abs_offset(other), model.abs_offset(other) + on
            if os_ < end and start < oe:
                print(f"    WARNING: overlaps tensor {other.name} range [{os_:,}, {oe:,})")
        if n:
            # sample stats of the first rows
            rows = min(int(args.rows), int(w.dims[1]))
            blk, blk_bytes = _quant_layout(w.ggml_type)
            row_blocks = int(w.dims[0]) // blk
            raw = model.read_tensor_bytes(w, max_bytes=rows * row_blocks * blk_bytes)
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, blk_bytes)
            W = _dequant_blocks(w.ggml_type, blocks).reshape(rows, int(w.dims[0]))
            rms = float(np.sqrt(np.mean(W.astype(np.float64) ** 2)))
            print(f"    sample rows 0..{rows-1}: RMS(W) = {rms:.6f}, max|W| = {float(np.abs(W).max()):.6f}")

    if args.lora:
        lp = Path(args.lora)
        print(f"\nLoRA: {lp}")
        g = GGUFFile(lp)
        print(f"  size: {g.file_size:,} bytes, GGUF v{g.version}, tensors={len(g.tensors)}")
        for k in ("general.architecture", "general.type", "adapter.type", "adapter.lora.alpha", "adapter.lora.rank"):
            if k in g.metadata:
                print(f"  {k} = {g.metadata[k]}")
        targets = load_lora(lp, model)
        for name, lt in targets.items():
            print(f"  target {name}: rank={lt.rank}, A={lt.a.shape}, B={lt.b.shape}, alpha={lt.alpha:g}, scale={lt.scale:g}")
            print(f"    A dtype read as float32: RMS={float(np.sqrt(np.mean(lt.a.astype(np.float64)**2))):.6g}, max|A|={float(np.abs(lt.a).max()):.6g}")
            print(f"    B dtype read as float32: RMS={float(np.sqrt(np.mean(lt.b.astype(np.float64)**2))):.6g}, max|B|={float(np.abs(lt.b).max()):.6g}")
            if w is not None:
                if lt.hidden != int(w.dims[0]) or lt.vocab != int(w.dims[1]):
                    print(f"    ERROR: shape mismatch with output.weight dims {w.dims}")
                else:
                    frob = lt.frobenius_norm_sq()
                    delta_rms = (frob / (lt.hidden * lt.vocab)) ** 0.5
                    print(f"    delta = scale * B @ A: Frobenius norm = {frob**0.5:.6f}, RMS over the whole matrix = {delta_rms:.6g}")
                    print(f"    expected result: W' = W + delta (merged output.weight stays {w.type_name}, same byte size)")
        if set(targets) != {"output.weight"}:
            print("  NOTE: LoRA has other targets besides output.weight; merge command will refuse them.")
        else:
            print("  OK: LoRA targets only output.weight.")

    # final verdict for merge
    try:
        validate_merge_inputs(model_path, Path(args.lora), require_output_only=True) if args.lora else get_output_tensor(model)
        print(f"\nVERDICT: model/LoRA are compatible with merge ({w.type_name if w else '?'} output.weight, separate tensor).")
    except Exception as e:
        print(f"\nVERDICT: NOT mergeable as-is: {e}")
        return 2
    return 0


# ----------------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------------
def _copy_bytes(fin: BinaryIO, fout: BinaryIO, n: int, progress=None) -> None:
    remaining = n
    blk = 64 << 20
    while remaining > 0:
        b = fin.read(min(blk, remaining))
        if not b:
            raise EOFError("unexpected EOF while copying")
        fout.write(b)
        remaining -= len(b)
        if progress:
            progress(len(b))


def merge_files(model_path: Path, lora_path: Path, out_path: Path, rows_per_chunk: int = 2048,
                force: bool = False, quiet: bool = False) -> dict:
    model_path = Path(model_path)
    lora_path = Path(lora_path)
    out_path = Path(out_path)
    if not force and out_path.exists():
        raise FileExistsError(f"output already exists: {out_path} (use --force to overwrite)")
    if out_path.resolve() == model_path.resolve() or out_path.resolve() == lora_path.resolve():
        raise ValueError("--out must be a new file, not the original model or LoRA")
    model, w, lt = validate_merge_inputs(model_path, lora_path, require_output_only=True)
    hidden, vocab = int(w.dims[0]), int(w.dims[1])
    rows_per_chunk = int(rows_per_chunk)
    if rows_per_chunk <= 0:
        raise ValueError("--rows-per-chunk must be positive")
    rows_per_chunk = min(rows_per_chunk, vocab)
    blk, blk_bytes = _quant_layout(w.ggml_type)
    row_blocks = hidden // blk
    row_raw_bytes = row_blocks * blk_bytes
    w_start = model.abs_offset(w)
    w_bytes = w.nbytes()
    w_end = w_start + w_bytes

    free = 0
    try:
        free = os.statvfs(out_path.parent).f_bavail * os.statvfs(out_path.parent).f_frsize
    except Exception:
        try:
            import shutil as _sh
            free = _sh.disk_usage(out_path.parent).free
        except Exception:
            free = None
    if free is not None and free < model.file_size + (256 << 20):
        raise RuntimeError(
            f"not enough free space in {out_path.parent}: need {fmt_bytes(model.file_size)} for the copy, "
            f"free {fmt_bytes(free)}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    if tmp_path.exists():
        if not force:
            raise FileExistsError(f"temporary file exists: {tmp_path} (remove it or use --force)")
        tmp_path.unlink()

    print(f"Model : {model_path}")
    print(f"LoRA  : {lora_path}")
    print(f"Output: {out_path}")
    print(f"Target: output.weight {w.type_name} dims={w.dims} range=[{w_start:,}, {w_end:,}) {fmt_bytes(w_bytes)}")
    print(f"LoRA  : rank={lt.rank}, alpha={lt.alpha:g}, scale={lt.scale:g}, delta RMS={(lt.frobenius_norm_sq()/(hidden*vocab))**0.5:.6g}")
    print(f"Copy  : {fmt_bytes(model.file_size)} total; only the {fmt_bytes(w_bytes)} head is rewritten in {rows_per_chunk}-row chunks")

    t0 = time.time()
    written = 0
    last_print = [0.0]

    def progress(nbytes: int, label: str = ""):
        nonlocal written
        written += nbytes
        now = time.time()
        if quiet:
            return
        if now - last_print[0] >= 2.0 or written >= model.file_size or label:
            last_print[0] = now
            elapsed = max(now - t0, 1e-9)
            speed = written / elapsed
            pct = 100.0 * written / model.file_size
            eta = (model.file_size - written) / speed if speed > 0 else 0
            sys.stdout.write(f"\r  {label or 'copy'}  {pct:5.1f}%  {fmt_bytes(written)} / {fmt_bytes(model.file_size)}  "
                             f"{fmt_bytes(speed)}/s  ETA {human_time(eta)}   ")
            sys.stdout.flush()

    sum_delta_sq = 0.0
    sum_ref_sq = 0.0
    sum_err_sq = 0.0
    sum_w_sq = 0.0
    max_abs_err = 0.0

    try:
        with open(model_path, "rb") as fin, open(tmp_path, "wb") as fout:
            # 1) header + everything before output.weight, byte-for-byte
            _copy_bytes(fin, fout, w_start, lambda n: progress(n, "copy"))
            fin.seek(w_start)
            # 2) output.weight, chunk by chunk
            rows_done = 0
            while rows_done < vocab:
                r = min(rows_per_chunk, vocab - rows_done)
                raw = read_exact(fin, r * row_raw_bytes)
                blocks = np.frombuffer(raw, dtype=np.uint8).reshape(r * row_blocks, blk_bytes)
                W = _dequant_blocks(w.ggml_type, blocks).reshape(r, hidden)
                delta = lt.delta_rows(rows_done, rows_done + r)
                W2 = W + delta
                new_blocks = _quant_blocks(w.ggml_type, W2.reshape(r * row_blocks, blk))
                fout.write(new_blocks.tobytes())
                progress(r * row_raw_bytes, "merge")

                # stats vs the pre-quantization target W2
                Wq = _dequant_blocks(w.ggml_type, new_blocks).reshape(r, hidden)
                diff = (Wq - W2).astype(np.float64)
                sum_err_sq += float(np.sum(diff * diff))
                sum_ref_sq += float(np.sum(W2.astype(np.float64) ** 2))
                sum_delta_sq += float(np.sum(delta.astype(np.float64) ** 2))
                sum_w_sq += float(np.sum(W.astype(np.float64) ** 2))
                m = float(np.abs(diff).max())
                if m > max_abs_err:
                    max_abs_err = m
                rows_done += r

            # 3) everything after output.weight (token_embd and any tail), byte-for-byte
            fin.seek(w_end)
            _copy_bytes(fin, fout, model.file_size - w_end, lambda n: progress(n, "copy"))
            fout.flush()
            os.fsync(fout.fileno())

        if tmp_path.stat().st_size != model.file_size:
            raise RuntimeError(f"internal error: output size {tmp_path.stat().st_size} != input size {model.file_size}")
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        raise

    elapsed = time.time() - t0
    if not quiet:
        sys.stdout.write("\r" + " " * 110 + "\r")
        sys.stdout.flush()
    n = hidden * vocab
    err_rms = (sum_err_sq / n) ** 0.5
    ref_rms = (sum_ref_sq / n) ** 0.5
    delta_rms = (sum_delta_sq / n) ** 0.5
    w_rms = (sum_w_sq / n) ** 0.5
    stats = {
        "elapsed_s": elapsed,
        "rows": vocab,
        "hidden": hidden,
        "rank": lt.rank,
        "alpha": lt.alpha,
        "new_file_size": out_path.stat().st_size,
        "delta_rms": delta_rms,
        "w_rms": w_rms,
        "quant_err_rms": err_rms,
        "quant_err_rel_pct": 100.0 * err_rms / ref_rms if ref_rms else 0.0,
        "target_rms": ref_rms,
        "max_abs_quant_err": max_abs_err,
    }
    print(f"Done in {human_time(elapsed)} ({fmt_bytes(model.file_size / max(elapsed, 1e-9))}/s average)")
    print(f"  output: {out_path}  ({out_path.stat().st_size:,} bytes, size {'MATCHES' if stats['new_file_size'] == model.file_size else 'DIFFERS FROM'} original)")
    print(f"  W RMS={w_rms:.6f}; LoRA delta RMS={delta_rms:.6f} ({100*delta_rms/w_rms if w_rms else 0:.3f}% of W RMS); target RMS={ref_rms:.6f}")
    print(f"  {w.type_name} quantization error of W+delta: RMS={err_rms:.6f} ({stats['quant_err_rel_pct']:.4f}% relative), max|err|={max_abs_err:.6f}")
    return stats


def cmd_merge(args) -> int:
    try:
        merge_files(Path(args.model), Path(args.lora), Path(args.out),
                    rows_per_chunk=args.rows_per_chunk, force=args.force, quiet=args.quiet)
    except SystemExit:
        raise
    except Exception as e:
        sys.stderr.write(f"ERROR: {e}\n")
        return 1
    return 0


# ----------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------
def _compare_segment(path_a: Path, path_b: Path, start: int, end: int) -> tuple:
    """Return (equal: bool, first_diff_offset_or_None, sha256_a, sha256_b)."""
    ha, hb = hashlib.sha256(), hashlib.sha256()
    if end <= start:
        return True, None, ha.hexdigest(), hb.hexdigest()
    blk = 32 << 20
    with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
        fa.seek(start)
        fb.seek(start)
        pos = start
        while pos < end:
            n = min(blk, end - pos)
            a = read_exact(fa, n)
            b = read_exact(fb, n)
            ha.update(a)
            hb.update(b)
            if a != b:
                # locate first differing byte
                for i in range(n):
                    if a[i] != b[i]:
                        return False, pos + i, ha.hexdigest(), hb.hexdigest()
            pos += n
    return True, None, ha.hexdigest(), hb.hexdigest()


def verify_merged(model_path: Path, merged_path: Path, lora_path: Optional[Path] = None,
                  rows_per_chunk: int = 2048, quiet: bool = False) -> int:
    model_path, merged_path = Path(model_path), Path(merged_path)
    A = GGUFFile(model_path)
    B = GGUFFile(merged_path)
    wA = get_output_tensor(A)
    wB = B.by_name.get("output.weight")
    if wB is None:
        die("merged file has no output.weight")
    if wB.ggml_type != wA.ggml_type or tuple(wB.dims) != tuple(wA.dims) or wB.offset != wA.offset:
        die(f"output.weight descriptor changed: original={wA} merged={wB}")
    if A.file_size != B.file_size:
        die(f"file sizes differ: original={A.file_size}, merged={B.file_size}")
    if A.data_start != B.data_start:
        die(f"data_start differs: original={A.data_start}, merged={B.data_start}")
    w_start = A.abs_offset(wA)
    w_end = w_start + wA.nbytes()
    print(f"Original: {model_path} ({A.file_size:,} bytes)")
    print(f"Merged  : {merged_path} ({B.file_size:,} bytes)")
    print(f"output.weight range: [{w_start:,}, {w_end:,}) ({wA.nbytes():,} bytes)")

    # header/preamble identical?
    same_pre, diff_pre, hpre_a, hpre_b = _compare_segment(model_path, merged_path, 0, w_start)
    print(f"[1] bytes before output.weight ({fmt_bytes(w_start)}): {'IDENTICAL' if same_pre else f'DIFFER at {diff_pre}'} sha256={hpre_a[:16]}...")
    same_post, diff_post, hpost_a, hpost_b = _compare_segment(model_path, merged_path, w_end, A.file_size)
    print(f"[2] bytes after  output.weight ({fmt_bytes(A.file_size - w_end)}): {'IDENTICAL' if same_post else f'DIFFER at {diff_post}'} sha256={hpost_a[:16]}...")
    if not (same_pre and same_post):
        die("bytes outside output.weight differ — merged file is not a clean single-tensor patch")

    sample_compare = _compare_segment(model_path, merged_path, w_start, w_end)
    print(f"[3] output.weight bytes: {'identical (WARNING: LoRA had zero effect?)' if sample_compare[0] else 'changed'}")

    lt = None
    if lora_path is not None:
        _, wA2, lt = validate_merge_inputs(model_path, Path(lora_path), require_output_only=True)
    hidden, vocab = int(wA.dims[0]), int(wA.dims[1])
    blk, blk_bytes = _quant_layout(wA.ggml_type)
    row_blocks = hidden // blk
    row_bytes = row_blocks * blk_bytes
    rows_per_chunk = min(int(rows_per_chunk), vocab)

    sum_actual_delta_sq = 0.0
    sum_expected_delta_sq = 0.0
    sum_resid_sq = 0.0
    sum_merged_sq = 0.0
    max_resid = 0.0
    rows_done = 0
    t0 = time.time()
    if not quiet:
        print(f"[4] checking inside output.weight against LoRA ({rows_per_chunk}-row chunks)...")
    with open(model_path, "rb") as fo, open(merged_path, "rb") as fm:
        fo.seek(w_start)
        fm.seek(w_start)
        while rows_done < vocab:
            r = min(rows_per_chunk, vocab - rows_done)
            n = r * row_bytes
            bo = np.frombuffer(read_exact(fo, n), dtype=np.uint8).reshape(r * row_blocks, blk_bytes)
            bm = np.frombuffer(read_exact(fm, n), dtype=np.uint8).reshape(r * row_blocks, blk_bytes)
            Wo = _dequant_blocks(wA.ggml_type, bo).reshape(r, hidden)
            Wm = _dequant_blocks(wA.ggml_type, bm).reshape(r, hidden)
            actual = (Wm - Wo).astype(np.float64)
            sum_actual_delta_sq += float(np.sum(actual * actual))
            sum_merged_sq += float(np.sum(Wm.astype(np.float64) ** 2))
            if lt is not None:
                exp = lt.delta_rows(rows_done, rows_done + r).astype(np.float64)
                resid = actual - exp
                sum_expected_delta_sq += float(np.sum(exp * exp))
                sum_resid_sq += float(np.sum(resid * resid))
                m = float(np.abs(resid).max())
                if m > max_resid:
                    max_resid = m
            rows_done += r
            if not quiet:
                elapsed = time.time() - t0
                sys.stdout.write(f"\r  verify {100.0 * rows_done / vocab:5.1f}%  ({human_time(elapsed)})   ")
                sys.stdout.flush()
    if not quiet:
        sys.stdout.write("\r" + " " * 70 + "\r")
    n = hidden * vocab
    act_rms = (sum_actual_delta_sq / n) ** 0.5
    m_rms = (sum_merged_sq / n) ** 0.5
    print(f"  actual (merged - original) RMS = {act_rms:.6f} ({100*act_rms/m_rms if m_rms else 0:.3f}% of merged RMS {m_rms:.6f})")
    if lt is not None:
        exp_rms = (sum_expected_delta_sq / n) ** 0.5
        res_rms = (sum_resid_sq / n) ** 0.5
        rel = 100.0 * res_rms / exp_rms if exp_rms else 0.0
        print(f"  expected LoRA delta RMS       = {exp_rms:.6f}")
        print(f"  residual (actual - expected)  = RMS {res_rms:.6f} ({rel:.3f}% of delta RMS), max|resid|={max_resid:.6f}")
        print(f"  residual is the {wA.type_name} re-quantization error (plus float rounding); it should be small.")
        if res_rms > 0.25 * exp_rms and exp_rms > 0:
            print("  WARNING: residual is large relative to the LoRA delta — check shapes/scale/orientation!")
            return 2
    print("VERIFY OK: only output.weight changed; size and all other bytes are identical to the original.")
    return 0


def cmd_verify(args) -> int:
    try:
        return verify_merged(Path(args.original), Path(args.merged), Path(args.lora) if args.lora else None,
                             rows_per_chunk=args.rows_per_chunk, quiet=args.quiet)
    except SystemExit:
        raise
    except Exception as e:
        sys.stderr.write(f"ERROR: {e}\n")
        return 1


# ----------------------------------------------------------------------------
# self-test
# ----------------------------------------------------------------------------
def _selftest_roundtrip(seed: int = 1234) -> None:
    rng = np.random.default_rng(seed)
    n_blocks = 64
    # realistic-ish heavy-tailed values
    x = (rng.standard_normal((n_blocks, QK_K)) * (0.02 + 0.05 * rng.random((n_blocks, 1)))).astype(np.float32)
    # include a zero block and a tiny block
    x[0] = 0.0
    x[1] *= 1e-20
    blocks = quant_q6_k(x)
    assert blocks.shape == (n_blocks, Q6_K_BLOCK_BYTES) and blocks.dtype == np.uint8
    y = dequant_q6_k(blocks)
    err = y - x
    rms = float(np.sqrt(np.mean(err.astype(np.float64) ** 2)))
    ref = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    rel = 100.0 * rms / ref if ref else 0.0
    print(f"Q6_K round-trip: {n_blocks} blocks, RMS error={rms:.6g} ({rel:.4f}% of RMS), max|err|={float(np.abs(err).max()):.6g}")
    if not (0.0 < rel < 5.0):
        raise AssertionError(f"Q6_K round-trip error looks wrong: {rel}%")
    # second encode of the dequantized tensor must be stable (re-quantizing already-quantized values)
    blocks2 = quant_q6_k(y)
    y2 = dequant_q6_k(blocks2)
    rel2 = 100.0 * float(np.sqrt(np.mean((y2 - y).astype(np.float64) ** 2))) / ref
    print(f"Q6_K re-encode stability: RMS diff={rel2:.4f}% of RMS, blocks equal={int(np.sum((blocks == blocks2).all(axis=1)))}/{n_blocks}")
    # zero block must be exactly zero
    if not np.all(blocks[0] == 0) or not np.all(y[0] == 0):
        raise AssertionError("zero Q6_K block did not round-trip to zero")


def _selftest_roundtrip_q8_0(seed: int = 1234) -> None:
    rng = np.random.default_rng(seed)
    n_blocks = 64
    x = (rng.standard_normal((n_blocks, QK8_0)) * (0.02 + 0.05 * rng.random((n_blocks, 1)))).astype(np.float32)
    x[0] = 0.0
    x[1] *= 1e-20
    blocks = quant_q8_0(x)
    assert blocks.shape == (n_blocks, Q8_0_BLOCK_BYTES) and blocks.dtype == np.uint8
    y = dequant_q8_0(blocks)
    err = y - x
    rms = float(np.sqrt(np.mean(err.astype(np.float64) ** 2)))
    ref = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    rel = 100.0 * rms / ref if ref else 0.0
    print(f"Q8_0 round-trip: {n_blocks} blocks, RMS error={rms:.6g} ({rel:.4f}% of RMS), max|err|={float(np.abs(err).max()):.6g}")
    if not (0.0 < rel < 5.0):
        raise AssertionError(f"Q8_0 round-trip error looks wrong: {rel}%")
    if not np.all(blocks[0] == 0) or not np.all(y[0] == 0):
        raise AssertionError("zero Q8_0 block did not round-trip to zero")


def cmd_self_test(args) -> int:
    _selftest_roundtrip()
    _selftest_roundtrip_q8_0()
    if args.model:
        print(f"\nReal-model sample test: {args.model}")
        model = GGUFFile(Path(args.model))
        w = get_output_tensor(model)
        hidden, vocab = int(w.dims[0]), int(w.dims[1])
        rows = min(int(args.rows), vocab)
        blk, blk_bytes = _quant_layout(w.ggml_type)
        row_blocks = hidden // blk
        raw = model.read_tensor_bytes(w, max_bytes=rows * row_blocks * blk_bytes)
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(rows * row_blocks, blk_bytes)
        W = _dequant_blocks(w.ggml_type, blocks).reshape(rows, hidden)
        rms = float(np.sqrt(np.mean(W.astype(np.float64) ** 2)))
        # control: quantization noise floor — re-encode W without any delta
        nb0 = _quant_blocks(w.ggml_type, W.reshape(rows * row_blocks, blk))
        W0q = _dequant_blocks(w.ggml_type, nb0).reshape(rows, hidden)
        e0 = (W0q - W).astype(np.float64)
        floor_rms = float(np.sqrt(np.mean(e0 * e0)))
        print(f"  rows 0..{rows-1} of output.weight ({w.type_name}); W RMS={rms:.6f}")
        print(f"  quantization noise floor (W re-quantized, no delta): RMS={floor_rms:.6f} ({100*floor_rms/rms:.4f}% of W RMS)")
        # synthetic rank-1 delta with RMS = 15% of W RMS (a realistic adapter; the real Russian-Fix delta is ~18%)
        rng = np.random.default_rng(42)
        a = rng.standard_normal(hidden).astype(np.float32)
        b = rng.standard_normal(rows).astype(np.float32)
        a /= np.sqrt(np.mean(a.astype(np.float64) ** 2))
        b /= np.sqrt(np.mean(b.astype(np.float64) ** 2))
        target_delta_rms = 0.15 * rms
        delta = np.outer(b, a).astype(np.float32) * np.float32(target_delta_rms)
        W2 = W + delta
        nb = _quant_blocks(w.ggml_type, W2.reshape(rows * row_blocks, blk))
        Wq = _dequant_blocks(w.ggml_type, nb).reshape(rows, hidden)
        err = (Wq - W2).astype(np.float64)
        err_rms = float(np.sqrt(np.mean(err * err)))
        ref_rms = float(np.sqrt(np.mean(W2.astype(np.float64) ** 2)))
        print(f"  synthetic delta RMS={target_delta_rms:.6f} (15% of W RMS)")
        print(f"  after {w.type_name} re-quantization: error RMS={err_rms:.6f} ({100*err_rms/ref_rms:.4f}% of target RMS), max|err|={float(np.abs(err).max()):.6f}")
        print(f"  quantization error / delta = {100*err_rms/target_delta_rms:.2f}% (the LoRA signal is preserved as long as this is small)")
        if not (err_rms < 0.25 * target_delta_rms and err_rms < 4 * floor_rms + target_delta_rms):
            print("  WARNING: error is large compared to delta; inspect before merging.")
            return 2
    return 0


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# патч general.name прямо в GGUF (без полной переписываемости файла)
# ----------------------------------------------------------------------------
def _scan_header(f: BinaryIO) -> dict:
    """Сканирует заголовок GGUF, возвращает позиции: секция KV, значение general.name,
    массив тензоров, конец «сырого» заголовка, выравнивание."""
    f.seek(0)
    magic = read_exact(f, 4)
    if magic != GGUF_MAGIC:
        raise ValueError("не GGUF")
    version, n_tensors, n_kv = struct.unpack("<IQQ", read_exact(f, 20))
    if version not in (2, 3):
        raise ValueError(f"неподдерживаемая версия GGUF {version}")
    kv_start = f.tell()
    name_pos = None            # абсолютная позиция u64-длины значения general.name
    name_len = 0               # длина старого имени (байтов utf-8)
    alignment = GGUF_DEFAULT_ALIGNMENT
    for _ in range(n_kv):
        entry_start = f.tell()
        klen = _read_u64(f)
        key = read_exact(f, klen).decode("utf-8", "replace")
        vtype = _read_u32(f)
        if vtype == _KV_STRING:
            vlen = _read_u64(f)
            val_pos = f.tell() - 8          # позиция префикса длины значения
            val_bytes = read_exact(f, vlen)
            if key == "general.name":
                name_pos = val_pos
                name_len = vlen
        elif vtype in _KV_SCALAR:
            f.seek(_KV_SCALAR[vtype][1], os.SEEK_CUR)
        elif vtype == _KV_ARRAY:
            _skip_array(f)
        else:
            raise ValueError(f"неизвестный тип значения {vtype} у {key!r}")
    # general.alignment перечитываем отдельно (проще, чем тащить состояние из цикла)
    f.seek(kv_start)
    for _ in range(n_kv):
        klen = _read_u64(f)
        key = read_exact(f, klen).decode("utf-8", "replace")
        vtype = _read_u32(f)
        if vtype == _KV_STRING:
            f.seek(_read_u64(f), os.SEEK_CUR)
        elif vtype in _KV_SCALAR:
            raw = read_exact(f, _KV_SCALAR[vtype][1])
            if key == "general.alignment":
                alignment = struct.unpack(_KV_SCALAR[vtype][0], raw)[0]
        else:
            _skip_array(f)
    tensors_info_start = f.tell()
    for _ in range(n_tensors):
        nlen = _read_u64(f)
        f.seek(nlen, os.SEEK_CUR)
        nd = _read_u32(f)
        f.seek(8 * nd, os.SEEK_CUR)
        f.seek(12, os.SEEK_CUR)            # ggml type (u32) + offset (u64)
    raw_end = f.tell()
    if name_pos is None:
        raise ValueError("в файле нет general.name — патчить нечего")
    if not isinstance(alignment, int) or alignment <= 0 or (alignment & (alignment - 1)):
        alignment = GGUF_DEFAULT_ALIGNMENT
    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv, "kv_start": kv_start,
            "name_pos": name_pos, "name_len": name_len, "tensors_info_start": tensors_info_start,
            "raw_end": raw_end, "alignment": alignment}


def patch_general_name(path: str | os.PathLike, new_name: str, chunk: int = 64 << 20) -> dict:
    """Заменяет general.name в GGUF на месте.

    Смещение секции данных (data_start) может сдвинуться, если длина имени изменилась:
    тогда секция тензоров физически переносится на move байт (потоково, in-place;
    смещения тензоров в GGUF относительные — остаются валидными). Файл не копируется целиком.
    """
    path = Path(path)
    new_bytes = new_name.encode("utf-8")
    if not new_bytes:
        raise ValueError("пустое имя")
    with open(path, "r+b") as f:
        info = _scan_header(f)
        f.seek(0)
        raw = f.read(info["raw_end"])                      # весь сырой заголовок [0, raw_end)
        old_enc_len = 8 + info["name_len"]
        new_enc_len = 8 + len(new_bytes)
        rel = info["name_pos"]                             # общая позиция == абсолютная (читаем с 0)
        new_raw = raw[:rel] + struct.pack("<Q", len(new_bytes)) + new_bytes + raw[rel + old_enc_len:]
        assert len(new_raw) == len(raw) + (new_enc_len - old_enc_len)

        data_start = align_up(info["raw_end"], info["alignment"])
        new_data_start = align_up(len(new_raw), info["alignment"])
        move = new_data_start - data_start
        file_size = f.seek(0, os.SEEK_END)

        if move > 0:
            # данные уезжают вверх: копируем сверху вниз, чтобы не перезаписать непрочитанное
            src_end = file_size
            dst_lo = data_start + move
            pos = src_end
            done = 0
            while pos > data_start:
                c = min(chunk, pos - data_start)
                f.seek(pos - c)
                buf = f.read(c)
                f.seek(dst_lo + (pos - data_start) - c)
                f.write(buf)
                pos -= c
                done += c
                if done % (2 << 30) < chunk:
                    print(f"  перенос данных: {done / 2**30:.1f} GB / {(src_end - data_start) / 2**30:.1f} GB", flush=True)
        elif move < 0:
            # данные уезжают вниз: копируем снизу вверх
            src_lo = data_start
            dst_lo = data_start + move
            pos = data_start
            done = 0
            while pos < file_size:
                c = min(chunk, file_size - pos)
                f.seek(pos)
                buf = f.read(c)
                f.seek(dst_lo + (pos - src_lo))
                f.write(buf)
                pos += c
                done += c
        # новый заголовок + выравнивание до new_data_start
        f.seek(0)
        f.write(new_raw)
        pad = new_data_start - len(new_raw)
        if pad:
            f.write(b"\0" * pad)
        if move < 0:
            f.truncate(file_size + move)
        f.flush()
    # проверка
    g = GGUFFile(path)
    assert g.metadata.get("general.name") == new_name, "патч не сработал"
    t = g.by_name.get("output.weight")
    if t is not None:
        assert g.abs_offset(t) + t.nbytes() <= g.file_size, "смещение output.weight вышло за файл"
    return {"name": new_name, "move": move, "data_start": new_data_start, "size": g.file_size}


def cmd_name(args) -> int:
    r = patch_general_name(args.model, args.name)
    print(f"  general.name = {r['name']!r}; сдвиг секции данных: {r['move']:+d} байт; размер: {r['size']:,}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Merge Russian-Fix (or any output.weight-only) GGUF LoRA into a Qwen4 GGUF copy.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect", help="inspect model and LoRA, validate compatibility (no writes)")
    pi.add_argument("--model", required=True, help="original GGUF (split 1 / trunk40)")
    pi.add_argument("--lora", help="GGUF LoRA file")
    pi.add_argument("--rows", type=int, default=64, help="rows of output.weight to sample for RMS (default 64)")
    pi.set_defaults(func=cmd_inspect)

    pm = sub.add_parser("merge", help="copy model to --out and patch only output.weight")
    pm.add_argument("--model", required=True, help="original GGUF (split 1 / trunk40); never modified")
    pm.add_argument("--lora", required=True, help="GGUF LoRA file (must target only output.weight)")
    pm.add_argument("--out", required=True, help="new merged GGUF path")
    pm.add_argument("--rows-per-chunk", type=int, default=2048, help="rows processed per chunk (default 2048)")
    pm.add_argument("--force", action="store_true", help="overwrite existing --out and stale .tmp")
    pm.add_argument("--quiet", action="store_true", help="less progress output")
    pm.set_defaults(func=cmd_merge)

    pv = sub.add_parser("verify", help="verify merged file against original and LoRA")
    pv.add_argument("--original", required=True, help="original GGUF")
    pv.add_argument("--merged", required=True, help="merged GGUF produced by this script")
    pv.add_argument("--lora", help="GGUF LoRA file for checking actual delta vs B*A")
    pv.add_argument("--rows-per-chunk", type=int, default=2048)
    pv.add_argument("--quiet", action="store_true")
    pv.set_defaults(func=cmd_verify)

    pn = sub.add_parser("name", help="заменить general.name в GGUF на месте (с переносом секции данных при смене длины)")
    pn.add_argument("--model", required=True, help="GGUF для патча")
    pn.add_argument("--name", required=True, help="новое значение general.name")
    pn.set_defaults(func=cmd_name)

    ps = sub.add_parser("self-test", help="in-memory Q6_K round-trip test; optionally on real model rows")
    ps.add_argument("--model", help="real GGUF to sample output.weight rows from")
    ps.add_argument("--rows", type=int, default=64, help="rows to sample with --model (default 64)")
    ps.set_defaults(func=cmd_self_test)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
