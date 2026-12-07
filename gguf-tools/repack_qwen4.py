#!/usr/bin/env python3
"""Repack and compact a Qwen4-35B-A3B (`qwen4exp`) GGUF with 64 KiB alignment.

Reads an existing `qwen4exp` GGUF (such as `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`)
and writes a compact, 64 KiB-aligned GGUF with zero external library deps:

  - `per_layer_token_embd.weight`: copied verbatim in BF16 or quantized via
    `--ngram {bf16,q8_0,q4_0}`, always placed LAST so runtime pread
    streaming uses zero resident GPU RAM.
  - Non-BF16 tensors (F32 norms/biases/routers, Q4_K/MXFP4/Q2_K/IQ2_XXS
    routed experts) and 1D/conv tensors (`ssm_conv1d.weight`,
    `ple_conv1d.weight`, `dim0 % 32 != 0`): always copied verbatim.
  - HC up/inject tensors (`*hc_*_up.weight`, `*hc_*_down_inject.weight`,
    `*hc_*_inject.weight`, `*.nextn.hc_head_up.weight`,
    `output_hc_up.weight`): always quantized to Q8_0 (never Q4_0, per
    `qwen4_graph_weights_supported` in ds4.c).
  - `output.weight` and `token_embd.weight`: quantized per `--head`.
  - Remaining 2D BF16 dense matrices: quantized per `--dense`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import re
import struct
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_pack_to_qwen4exp import (
    BLOCK_ELEMS,
    GGUF_MAGIC,
    Reader,
    T_BF16,
    T_F16,
    T_F32,
    T_Q4_0,
    T_Q4_K,
    T_Q8_0,
    TYPE_BYTES,
    kv_bytes,
    w_str,
)


def bf16_to_f32(values: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype="<u2").astype("<u4") << 16).view("<f4")

T_Q2_K = 10
T_IQ2_XXS = 16

EXTRA_BLOCK_ELEMS = {**BLOCK_ELEMS, T_Q2_K: 256, T_IQ2_XXS: 256}
EXTRA_TYPE_BYTES = {**TYPE_BYTES, T_Q2_K: 84, T_IQ2_XXS: 66}

NGRAM_NAME = "per_layer_token_embd.weight"
HEAD_NAMES = {"output.weight", "token_embd.weight"}
CONV_NAMES = ("ssm_conv1d.weight", "ple_conv1d.weight")
HC_Q8_MIN_RE = re.compile(
    r"(?:output_hc_up\.weight|"
    r"blk\.\d+\.(?:hc_(?:attn|ffn)_(?:up|inject|down_inject)|nextn\.hc_head_up)\.weight)$"
)

CHUNK_BYTES = 64 * 1024 * 1024
QUANT_ROWS_CHUNK = 4096


NGRAM_QUANT_ROWS_CHUNK = 65536


def align_up(n: int, step: int) -> int:
    return (n + step - 1) // step * step


def tensor_nbytes(ttype: int, n_elems: int) -> int:
    if ttype in EXTRA_BLOCK_ELEMS:
        be = EXTRA_BLOCK_ELEMS[ttype]
        if n_elems % be != 0:
            raise ValueError(f"type {ttype} element count {n_elems} not divisible by {be}")
        return (n_elems // be) * EXTRA_TYPE_BYTES[ttype]
    if ttype not in EXTRA_TYPE_BYTES:
        raise ValueError(f"unsupported GGUF tensor type {ttype}")
    return n_elems * EXTRA_TYPE_BYTES[ttype]


def type_from_name(name: str) -> int:
    return {"q8_0": T_Q8_0, "q4_0": T_Q4_0, "bf16": T_BF16}[name]


def type_label(ttype: int) -> str:
    return {
        T_F32: "F32",
        T_F16: "F16",
        T_Q4_0: "Q4_0",
        T_Q8_0: "Q8_0",
        T_Q2_K: "Q2_K",
        T_Q4_K: "Q4_K",
        T_IQ2_XXS: "IQ2_XXS",
        T_BF16: "BF16",
        39: "MXFP4",
    }.get(ttype, f"T{ttype}")


def choose_target_type(
    name: str, orig_type: int, dims: list[int], dense_t: int, head_t: int, ngram_t: int
) -> int:
    if name == NGRAM_NAME:
        if orig_type == T_BF16 and len(dims) == 2 and (dims[0] % 32) == 0:
            return ngram_t
        return orig_type
    if orig_type != T_BF16 or name.endswith(CONV_NAMES):
        return orig_type
    if len(dims) != 2 or (dims[0] % 32) != 0:
        return orig_type
    if name in HEAD_NAMES:
        return head_t
    if HC_Q8_MIN_RE.fullmatch(name):
        # qwen4_graph_weights_supported requires BF16/F16/F32/Q8_0 for hc_*_up/inject.
        return T_Q8_0 if dense_t != T_BF16 else T_BF16
    return dense_t


def quantize_q8_0(f32: np.ndarray) -> bytes:
    x = np.ascontiguousarray(f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    d_f16 = (amax / 127.0).astype("<f2")
    dq = d_f16.astype(np.float32)
    inv = np.divide(1.0, dq, out=np.zeros_like(dq), where=dq != 0.0)[:, None]
    q = np.clip(np.rint(x * inv), -127.0, 127.0).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_q4_0(f32: np.ndarray) -> bytes:
    x = np.ascontiguousarray(f32, dtype=np.float32).reshape(-1, 32)
    idx = np.argmax(np.abs(x), axis=1)
    maxv = x[np.arange(x.shape[0]), idx]
    d_f16 = (maxv / -8.0).astype("<f2")
    dq = d_f16.astype(np.float32)
    inv = np.divide(1.0, dq, out=np.zeros_like(dq), where=dq != 0.0)[:, None]
    q = np.clip(np.floor(x * inv + 8.5), 0.0, 15.0).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    return out.tobytes()


def dequantize_q8_0(buf: bytes) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 34)
    d = arr[:, :2].view("<f2").astype(np.float32)
    q = arr[:, 2:].view(np.int8).astype(np.float32)
    return (d * q).ravel()


def dequantize_q4_0(buf: bytes) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 18)
    d = arr[:, :2].view("<f2").astype(np.float32)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    return (d * np.concatenate([lo, hi], axis=1)).ravel()


def quantize_bf16_bytes(raw: bytes, cols: int, target_type: int) -> bytes:
    bf16 = np.frombuffer(raw, dtype="<u2").reshape(-1, cols)
    f32 = bf16_to_f32(bf16)
    if not np.isfinite(f32).all():
        raise ValueError("nonfinite BF16 values encountered")
    if target_type == T_Q8_0:
        return quantize_q8_0(f32)
    if target_type == T_Q4_0:
        return quantize_q4_0(f32)
    raise ValueError(f"unexpected target_type {target_type}")


def verify_gguf(path: Path, expected_align: int | None = None) -> int:
    r = Reader(str(path))
    try:
        file_size = path.stat().st_size
        arch = r.kv.get("general.architecture")
        if arch != "qwen4exp":
            raise ValueError(f"{path}: unexpected general.architecture={arch!r} (expected 'qwen4exp')")
        align = int(r.kv.get("general.alignment", 32))
        if expected_align is not None and align != expected_align:
            raise ValueError(f"{path}: alignment={align}, expected {expected_align}")
        if (r.data_start % align) != 0:
            raise ValueError(f"{path}: data_start={r.data_start} not aligned to {align}")
        names = list(r.tensors.keys())
        if NGRAM_NAME in r.tensors and names[-1] != NGRAM_NAME:
            raise ValueError(f"{path}: {NGRAM_NAME} must be last tensor (found at {names.index(NGRAM_NAME)}/{len(names)})")

        prev_end = 0
        resident_bytes = 0
        streamed_bytes = 0
        counts: dict[str, int] = {}
        for name, (tt, dims, off) in r.tensors.items():
            if (off % align) != 0:
                raise ValueError(f"{path}: tensor {name} offset {off} not aligned to {align}")
            if off < prev_end:
                raise ValueError(f"{path}: overlapping tensor {name} (off={off} < prev_end={prev_end})")
            nb = tensor_nbytes(tt, math.prod(dims))
            if r.data_start + off + nb > file_size:
                raise ValueError(f"{path}: tensor {name} exceeds file size {file_size}")
            if name == NGRAM_NAME:
                if tt not in (T_BF16, T_Q8_0, T_Q4_0):
                    raise ValueError(f"{path}: {NGRAM_NAME} type {tt} not in BF16/Q8_0/Q4_0")
                streamed_bytes += nb
            else:
                resident_bytes += nb
            counts[type_label(tt)] = counts.get(type_label(tt), 0) + 1
            prev_end = off + nb

        print(
            f"VERIFIED {path}: size={file_size / (1024**3):.2f} GiB "
            f"resident={resident_bytes / (1024**3):.2f} GiB "
            f"streamed={streamed_bytes / (1024**3):.2f} GiB "
            f"align={align} tensors={len(names)} types={counts}",
            flush=True,
        )
        return 0
    finally:
        r.f.close()


def repack(args: argparse.Namespace) -> None:
    if args.alignment <= 0 or (args.alignment & (args.alignment - 1)) != 0:
        raise ValueError(f"--alignment must be a positive power of two (got {args.alignment})")

    dest: Path = args.output
    pending = dest.with_name(dest.name + ".incomplete")
    if dest.exists() or pending.exists():
        raise FileExistsError(dest if dest.exists() else pending)

    dense_t = type_from_name(args.dense)
    head_t = type_from_name(args.head)
    ngram_t = type_from_name(args.ngram)
    model = Reader(str(args.input))
    try:
        arch = model.kv.get("general.architecture")
        if arch != "qwen4exp":
            raise ValueError(f"expected general.architecture='qwen4exp', got {arch!r}")

        meta = {k: (model.kv_types[k], v) for k, v in model.kv.items()}
        meta["general.alignment"] = (4, args.alignment)
        meta["ds4.qwen4.compact_dense"] = (8, args.dense)
        meta["ds4.qwen4.compact_head"] = (8, args.head)
        meta["ds4.qwen4.compact_ngram"] = (8, args.ngram)
        if args.dense in ("q8_0", "q4_0"):
            meta["general.file_type"] = (4, 7 if args.dense == "q8_0" else 2)

        ordered_names = [n for n in model.tensors if n != NGRAM_NAME]
        if NGRAM_NAME in model.tensors:
            ordered_names.append(NGRAM_NAME)

        plan = []
        pos = 0
        header = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, len(ordered_names), len(meta)))
        for k, (t, v) in meta.items():
            header.extend(kv_bytes(k, t, v))

        src_total = 0
        dst_resident = 0
        dst_streamed = 0
        n_quantized = 0

        for name in ordered_names:
            orig_t, dims, orig_off = model.tensors[name]
            tgt_t = choose_target_type(name, orig_t, dims, dense_t, head_t, ngram_t)
            n_elems = math.prod(dims)
            orig_nb = tensor_nbytes(orig_t, n_elems)
            tgt_nb = tensor_nbytes(tgt_t, n_elems)
            src_total += orig_nb
            if name == NGRAM_NAME:
                dst_streamed += tgt_nb
            else:
                dst_resident += tgt_nb
            if tgt_t != orig_t:
                n_quantized += 1
            pos = align_up(pos, args.alignment)
            plan.append((name, orig_t, tgt_t, dims, model.data_start + orig_off, orig_nb, pos, tgt_nb))
            header.extend(
                w_str(name)
                + struct.pack("<I", len(dims))
                + struct.pack("<" + "Q" * len(dims), *dims)
                + struct.pack("<IQ", tgt_t, pos)
            )
            pos += tgt_nb

        data_start = align_up(len(header), args.alignment)
        if not plan:
            raise ValueError("input GGUF has no tensors")
        expected_size = data_start + pos
        print(
            f"Repacking {args.input} -> {dest}\n"
            f"  dense={args.dense} head={args.head} ngram={args.ngram} align={args.alignment} "
            f"quantized_tensors={n_quantized}/{len(plan)}\n"
            f"  resident={dst_resident / (1024**3):.2f} GiB "
            f"streamed={dst_streamed / (1024**3):.2f} GiB "
            f"total={expected_size / (1024**3):.2f} GiB",
            flush=True,
        )

        fd = model.f.fileno()
        t0 = time.time()
        with pending.open("xb", buffering=16 * 1024 * 1024) as out, ThreadPoolExecutor(args.threads) as pool:
            out.write(header)
            cur = len(header)
            for idx, (name, orig_t, tgt_t, dims, src_off, orig_nb, rel_pos, tgt_nb) in enumerate(plan):
                target_off = data_start + rel_pos
                if target_off > cur:
                    out.write(b"\x00" * (target_off - cur))
                    cur = target_off
                elif target_off != cur:
                    raise ValueError(f"misaligned tensor write cursor {cur} vs {target_off}")

                if orig_t == tgt_t:
                    model.f.seek(src_off)
                    left = orig_nb
                    while left:
                        buf = model.f.read(min(left, CHUNK_BYTES))
                        if not buf:
                            raise EOFError(name)
                        out.write(buf)
                        left -= len(buf)
                    cur += orig_nb
                else:
                    cols, rows = int(dims[0]), int(dims[1])
                    in_row_bytes = cols * 2
                    row_chunk = NGRAM_QUANT_ROWS_CHUNK if name == NGRAM_NAME else QUANT_ROWS_CHUNK
                    report_step = 2 * 1024 * 1024 * 1024
                    next_report = cur + report_step
                    tasks = []
                    for r0 in range(0, rows, row_chunk):
                        rc = min(row_chunk, rows - r0)
                        raw = os.pread(fd, rc * in_row_bytes, src_off + r0 * in_row_bytes)
                        if len(raw) != rc * in_row_bytes:
                            raise EOFError(f"{name} at row {r0}")
                        tasks.append((raw, cols, tgt_t))
                        if len(tasks) >= args.threads:
                            for blob in pool.map(lambda a: quantize_bf16_bytes(*a), tasks):
                                out.write(blob)
                                cur += len(blob)
                            tasks.clear()
                            if name == NGRAM_NAME and cur >= next_report:
                                pct = (r0 + rc) * 100.0 / rows
                                print(f"    {name}: {pct:.1f}% ({(cur - target_off) / (1024**3):.2f} GiB)", flush=True)
                                next_report = cur + report_step
                    if tasks:
                        for blob in pool.map(lambda a: quantize_bf16_bytes(*a), tasks):
                            out.write(blob)
                            cur += len(blob)
                    print(
                        f"  [{idx + 1}/{len(plan)}] {name}: BF16 -> {type_label(tgt_t)} "
                        f"({orig_nb / (1024**2):.1f} -> {tgt_nb / (1024**2):.1f} MiB)",
                        flush=True,
                    )

            if cur != expected_size:
                raise ValueError(f"output size mismatch: wrote {cur}, expected {expected_size}")
            out.flush()
            os.fsync(out.fileno())
    finally:
        model.f.close()

    os.link(pending, dest)
    pending.unlink()
    print(f"Wrote {dest} in {time.time() - t0:.1f}s", flush=True)
    verify_gguf(dest, expected_align=args.alignment)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input qwen4exp GGUF path")
    parser.add_argument("--output", type=Path, help="Output compact GGUF path")
    parser.add_argument("--dense", choices=["q8_0", "q4_0"], default="q8_0")
    parser.add_argument("--head", choices=["q8_0", "bf16", "q4_0"], default="q8_0")
    parser.add_argument("--ngram", choices=["bf16", "q8_0", "q4_0"], default="bf16")
    parser.add_argument("--alignment", type=int, default=65536)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--verify-only", action="store_true", help="Verify --input GGUF alignment/layout only")
    args = parser.parse_args()

    if args.verify_only:
        return verify_gguf(args.input)
    if not args.output:
        parser.error("--output is required unless --verify-only is specified")
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    repack(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
