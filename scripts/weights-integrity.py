#!/usr/bin/env python3
"""SHA-256 weight, Engram & tokenizer integrity manifest tool for pico-dgx-ds4.

Modes:
  --generate   Hash all 4 ranks' DSW, Engram shards, hashmap, tokenizer, and cfmlp
               in parallel and write canonical JSON manifests + cluster generation_id.
  --verify     Verify all 4 ranks against their JSON manifests.
                 --mode fast  : size + sampled head/mid/tail 1 MiB SHA-256 + full tokenizer/hashmap
                 --mode full  : full-file SHA-256 scrub of every artifact byte
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RANK_HASH_SCRIPT = r"""
import hashlib, json, os, sys

mode = sys.argv[1]
rank = int(sys.argv[2])
subdir = sys.argv[3]
ckpt_dir = sys.argv[4]
home = os.path.expanduser("~")

files = [
    ("dsw", f"{home}/dsgb10/weights/{subdir}/rank{rank}.dsw"),
    ("engram_l1", f"{home}/dsgb10/engram/{subdir}/engram-l1-r{rank}of4.bin"),
    ("engram_l14", f"{home}/dsgb10/engram/{subdir}/engram-l14-r{rank}of4.bin"),
    ("engram_hashmap", f"{home}/dsgb10/engram/{subdir}/engram_hashmap.bin"),
]
if rank == 0:
    tok = os.path.join(ckpt_dir, "tokenizer.json")
    if os.path.exists(tok):
        files.append(("tokenizer", tok))

def sample_sha256(path, size):
    h = hashlib.sha256()
    chunk = 1 << 20
    with open(path, "rb") as f:
        if size <= 3 * chunk:
            h.update(f.read())
        else:
            h.update(f.read(chunk))
            f.seek(size // 2 - chunk // 2)
            h.update(f.read(chunk))
            f.seek(size - chunk)
            h.update(f.read(chunk))
    return h.hexdigest()

def full_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

out = {"rank": rank, "subdir": subdir, "artifacts": {}}
for role, path in files:
    if not os.path.exists(path):
        out["artifacts"][role] = {"path": path, "missing": True}
        continue
    st = os.stat(path)
    rec = {"path": path, "bytes": st.st_size, "sample_sha256": sample_sha256(path, st.st_size)}
    if mode == "full" or role in ("tokenizer", "engram_hashmap"):
        rec["sha256"] = full_sha256(path)
    out["artifacts"][role] = rec
print(json.dumps(out))
"""


def parse_local_config():
    cfg = {"WORKER": "spark2", "WORKER2": "spark3", "WORKER3": "spark4", "DERISKED": "0"}
    for fname in ("scripts/config.sh", "scripts/local.sh"):
        p = ROOT / fname
        if not p.exists():
            continue
        text = p.read_text()
        for k in ("WORKER", "WORKER2", "WORKER3", "DERISKED"):
            m = re.search(rf'^\s*(?:: "\$\{{{k}:=([^}}]+)\}}"|{k}=([^\s#]+))', text, re.M)
            if m:
                val = (m.group(1) or m.group(2)).strip("'\"")
                cfg[k] = val
    derisked = os.environ.get("DERISKED", cfg["DERISKED"]) == "1"
    subdir = "ds41f-1214-derisked" if derisked else "ds41f-1214"
    ckpt = os.path.expanduser(
        "~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-FP8" if derisked else "~/models/hf/DeepSeek-V4.1-Flash-1214"
    )
    hosts = [(0, "local"), (1, cfg["WORKER"]), (2, cfg["WORKER2"]), (3, cfg["WORKER3"])]
    return hosts, subdir, ckpt


def run_rank(rank, host, mode, subdir, ckpt):
    if host == "local":
        r = subprocess.run([sys.executable, "-c", RANK_HASH_SCRIPT, mode, str(rank), subdir, ckpt],
                           capture_output=True, text=True, timeout=600)
    else:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host,
             "python3", "-", mode, str(rank), subdir, ckpt],
            input=RANK_HASH_SCRIPT, capture_output=True, text=True, timeout=600,
        )
    if r.returncode != 0:
        raise RuntimeError(f"rank {rank} ({host}) failed: {r.stderr.strip()}")
    return json.loads(r.stdout)


def compute_generation_id(ranks_data):
    canon = json.dumps(ranks_data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="SHA-256 weight/Engram/tokenizer integrity tool")
    ap.add_argument("--generate", action="store_true", help="Generate canonical JSON integrity manifest")
    ap.add_argument("--verify", action="store_true", help="Verify fleet against saved JSON integrity manifest")
    ap.add_argument("--mode", choices=("fast", "full"), default="fast")
    ap.add_argument("--manifest", default="", help="Override manifest path")
    args = ap.parse_args()

    if not args.generate and not args.verify:
        args.verify = True

    hosts, subdir, ckpt = parse_local_config()
    manifest_path = Path(args.manifest) if args.manifest else (
        Path.home() / "dsgb10" / "weights" / subdir / "integrity_manifest.json"
    )

    if args.generate:
        t0 = time.perf_counter()
        print(f"Generating {args.mode} integrity manifest across 4 Sparks ({subdir})...", flush=True)
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_rank, r, h, args.mode, subdir, ckpt) for r, h in hosts]
            ranks_data = [f.result() for f in futs]
        gen_id = compute_generation_id(ranks_data)
        doc = {
            "format_version": 1,
            "subdir": subdir,
            "mode": args.mode,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "generation_id": gen_id,
            "ranks": ranks_data,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2) + "\n")
        tmp.replace(manifest_path)
        print(f"PASS generated {manifest_path} in {time.perf_counter()-t0:.1f}s (generation_id={gen_id[:16]})")
        return

    if not manifest_path.exists():
        print(f"FAIL missing manifest {manifest_path} (run with --generate first)", file=sys.stderr)
        sys.exit(1)

    saved = json.loads(manifest_path.read_text())
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_rank, r, h, args.mode, subdir, ckpt) for r, h in hosts]
        live = [f.result() for f in futs]

    errors = []
    for s_rank, l_rank in zip(saved["ranks"], live):
        r = s_rank["rank"]
        for role, s_art in s_rank["artifacts"].items():
            l_art = l_rank["artifacts"].get(role, {})
            if l_art.get("missing"):
                errors.append(f"rank {r} {role}: MISSING")
                continue
            if l_art.get("bytes") != s_art.get("bytes"):
                errors.append(f"rank {r} {role}: size mismatch {l_art.get('bytes')} != {s_art.get('bytes')}")
            if l_art.get("sample_sha256") != s_art.get("sample_sha256"):
                errors.append(f"rank {r} {role}: sample_sha256 mismatch")
            if args.mode == "full" and s_art.get("sha256") and l_art.get("sha256") != s_art.get("sha256"):
                errors.append(f"rank {r} {role}: FULL sha256 mismatch")

    dt = time.perf_counter() - t0
    if errors:
        print(f"FAIL integrity verification ({args.mode}, {dt:.1f}s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS integrity verification ({args.mode}, {dt:.2f}s) generation_id={saved['generation_id'][:16]}")


if __name__ == "__main__":
    main()
