#!/usr/bin/env python3
"""Exact GB10 unified-memory capacity calculator for pico-dgx-ds4.

Computes per-rank persistent KV, Engram cache, vision budget, and live headroom
without double-counting host and CUDA memory on unified-memory GB10 nodes.
"""
import argparse
import json
import os

GIB = 1024 ** 3


def main_kv_bytes(slots, max_ctx):
    # Exact engine/model/state.cu allocation formulas per full slot of capacity U:
    #   Window rings      : 40 * 256 * (512 + 16) bytes
    #   Compressed entries: 356 * (3 * (U / 2 + 64) + (U + 64)) bytes
    #   Compressor carries: 4 * 2 * 16 * 512 * 4 bytes
    win = 40 * 256 * (512 + 16)
    ckv = 356 * (3 * (max_ctx // 2 + 64) + (max_ctx + 64))
    carry = 4 * 2 * 16 * 512 * 4
    per_slot = win + ckv + carry
    return {"per_slot": per_slot, "total": slots * per_slot, "win": win, "ckv": ckv, "carry": carry}


def read_meminfo():
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                out[k] = int(v.strip().split()[0]) * 1024
    return out


def main():
    ap = argparse.ArgumentParser(description="GB10 unified-memory capacity calculator")
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--max-ctx", type=int, default=1048576)
    ap.add_argument("--engram-gib", type=float, default=4.0)
    ap.add_argument("--vision-rows", type=int, default=55000)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    kv = main_kv_bytes(args.slots, args.max_ctx)
    vision_bytes = args.vision_rows * 10240  # 10 KiB per BF16 vision row
    engram_bytes = int(args.engram_gib * GIB)
    mem = read_meminfo()

    report = {
        "slots": args.slots,
        "max_ctx": args.max_ctx,
        "main_kv_per_slot_gib": round(kv["per_slot"] / GIB, 4),
        "main_kv_total_gib": round(kv["total"] / GIB, 3),
        "engram_cache_gib": args.engram_gib,
        "vision_inflight_cap_mib": round(vision_bytes / (1024 ** 2), 1),
        "host_mem_total_gib": round(mem.get("MemTotal", 0) / GIB, 2),
        "host_mem_available_gib": round(mem.get("MemAvailable", 0) / GIB, 2),
        "note": "Unified memory: MemAvailable already reflects active CUDA + host allocations; never add cudaMemGetInfo + MemAvailable.",
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== PICO-DGX-DS4 GB10 CAPACITY LEDGER (per rank) ===")
        print(f"  Main KV ({args.slots} x {args.max_ctx:,}) : {report['main_kv_total_gib']:.3f} GiB ({report['main_kv_per_slot_gib']:.4f} GiB/slot)")
        print(f"  Engram hot cache      : {report['engram_cache_gib']:.2f} GiB")
        print(f"  Vision in-flight cap  : {report['vision_inflight_cap_mib']:.1f} MiB ({args.vision_rows:,} rows)")
        print(f"  Live Host MemAvailable: {report['host_mem_available_gib']:.2f} / {report['host_mem_total_gib']:.2f} GiB")


if __name__ == "__main__":
    main()
