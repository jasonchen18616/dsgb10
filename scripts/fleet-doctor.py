#!/usr/bin/env python3
"""Read-only 4-Spark fleet health & consistency doctor for pico-dgx-ds4.

Checks all 4 ranks (local + workers from scripts/local.sh) for:
  - dsgb10_rank binary SHA-256 consistency
  - Live process & normalized numerical env consistency
  - Kernel release & runtime page size consistency
  - Unified-memory headroom (MemAvailable, PSI)
  - GPU thermal / clock / power / throttle state (nvidia-smi)
  - InfiniBand/RoCE link state, rate, and hw error counters
  - Clock skew across nodes
  - Weight/Engram file extent fragmentation (read-only filefrag)
  - Switchless ring PCI domain and path MTU consistency (opt-in --check-ring)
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
ENGINE_BIN = ROOT / "ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank"

NODE_PROBE = r"""
import glob, hashlib, json, os, platform, shutil, subprocess, time

out = {
    "host": platform.node(),
    "ts": time.time(),
    "kernel": platform.release(),
    "page_size": os.sysconf("SC_PAGE_SIZE"),
}

# Memory
mem = {}
try:
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"):
                mem[k] = int(v.strip().split()[0]) * 1024
except Exception as e:
    mem["error"] = str(e)
out["memory"] = mem

# PSI memory
try:
    with open("/proc/pressure/memory") as f:
        out["psi_memory"] = f.read().strip()
except Exception:
    out["psi_memory"] = None

# Live dsgb10_rank process & binary hash
proc_info = {"running": False}
try:
    r = subprocess.run(["pgrep", "-x", "dsgb10_rank"], capture_output=True, text=True)
    pids = [p.strip() for p in r.stdout.splitlines() if p.strip()]
    if pids:
        pid = pids[0]
        exe = os.path.realpath(f"/proc/{pid}/exe")
        h = hashlib.sha256()
        with open(exe, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        env_map = {}
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                for item in f.read().split(b"\0"):
                    if b"=" not in item:
                        continue
                    k, v = item.decode("utf-8", "replace").split("=", 1)
                    if (k.startswith("DSGB10_") and "KEY" not in k and "ADDR" not in k and "RANK" not in k
                            and k not in ("DSGB10_PORT", "DSGB10_ENGINE_ARGS", "DSGB10_FRONT_ARGS",
                                          "DSGB10_LOCK_HELD", "DSGB10_PROD")):
                        env_map[k] = v
        except Exception:
            pass
        env_canon = json.dumps(env_map, sort_keys=True)
        proc_info = {
            "running": True,
            "pid": int(pid),
            "exe": exe,
            "exe_sha256": h.hexdigest(),
            "num_env_sha256": hashlib.sha256(env_canon.encode()).hexdigest()[:16],
            "num_env": env_map,
        }
except Exception as e:
    proc_info["error"] = str(e)
out["engine"] = proc_info

# GPU telemetry
gpu = {}
try:
    q = "name,temperature.gpu,power.draw,clocks.current.graphics,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=5)
    if r.returncode == 0 and r.stdout.strip():
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
        gpu = {
            "name": parts[0] if len(parts) > 0 else "",
            "temp_c": parts[1] if len(parts) > 1 else "",
            "power_w": parts[2] if len(parts) > 2 else "",
            "gfx_mhz": parts[3] if len(parts) > 3 else "",
            "hw_thermal_throttle": parts[4] if len(parts) > 4 else "",
            "sw_thermal_throttle": parts[5] if len(parts) > 5 else "",
        }
except Exception as e:
    gpu["error"] = str(e)
out["gpu"] = gpu

# InfiniBand / RoCE links & error counters
nics = []
for port_dir in sorted(glob.glob("/sys/class/infiniband/*/ports/*")):
    dev = port_dir.split("/")[4]
    port = port_dir.split("/")[6]
    def rd(p):
        try:
            return open(p).read().strip()
        except Exception:
            return ""
    state = rd(f"{port_dir}/state")
    rate = rd(f"{port_dir}/rate")
    errs = {}
    for cdir in ("counters", "hw_counters"):
        for cname in ("port_rcv_errors", "port_xmit_discards", "symbol_error",
                      "rx_crc_errors", "out_of_sequence", "packet_seq_err",
                      "rnr_nak_retry_err", "local_ack_timeout_err"):
            val = rd(f"{port_dir}/{cdir}/{cname}")
            if val and val.isdigit() and int(val) > 0:
                errs[cname] = int(val)
    nics.append({"dev": dev, "port": port, "state": state, "rate": rate, "nonzero_errors": errs})
out["roce"] = nics

# Weight / Engram extent check (read-only filefrag)
extents = []
if shutil.which("filefrag"):
    for pat in ("/home/*/models/hf/*/*.dsw", "/home/*/dsgb10/*/*.dsw", "/home/*/dsgb10/*/*engram*"):
        for fp in sorted(glob.glob(pat))[:6]:
            try:
                r = subprocess.run(["filefrag", fp], capture_output=True, text=True, timeout=5)
                if r.returncode == 0:
                    extents.append(r.stdout.strip())
            except Exception:
                pass
out["extents"] = extents
"""


def parse_workers():
    local_sh = ROOT / "scripts/local.sh"
    workers = []
    if local_sh.exists():
        text = local_sh.read_text()
        for var in ("WORKER", "WORKER2", "WORKER3"):
            m = re.search(rf"^\s*{var}=([^\s#]+)", text, re.M)
            if m:
                workers.append(m.group(1).strip("'\""))
    return workers


def probe_node(host, extra=""):
    probe = NODE_PROBE + extra + "\nout['ts_end'] = time.time()\nprint(json.dumps(out))\n"
    t0 = time.time()
    try:
        if host == "local":
            r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=20)
        else:
            r = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, "python3", "-"],
                input=probe, capture_output=True, text=True, timeout=25,
            )
    except subprocess.TimeoutExpired as exc:
        return {"target": host, "ok": False, "error": f"timed out after {exc.timeout}s"}
    t1 = time.time()
    if r.returncode != 0:
        return {"target": host, "ok": False, "error": r.stderr.strip() or f"rc={r.returncode}"}
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        return {"target": host, "ok": False, "error": f"invalid probe JSON: {exc}"}
    data["target"] = host
    data["ok"] = True
    ts_start = data["ts"]
    ts_end = data.pop("ts_end", ts_start)
    # Compare remote midpoint against host midpoint so asymmetric probe duration cancels out.
    data["clock_offset_s"] = round(0.5 * (ts_start + ts_end) - 0.5 * (t0 + t1), 3)
    return data


def check_link(left, right):
    """Compare PCI domains locally, MTUs across each cable and within each end."""
    checks = {"pci": [], "peer_mtu": [], "rail_mtu": []}

    def record(group, where, status, detail):
        checks[group].append({"where": where, "status": status, "detail": detail})

    def compare_mtu(group, where, a, b):
        for field in ("net_mtu", "active_mtu"):
            x, y = a.get(field), b.get(field)
            if x is None or y is None:
                record(group, where, "UNKNOWN", f"{field} unavailable")
            elif x != y:
                record(group, where, "WARN", f"{field} {x} vs {y}")

    for side, (a, b) in (("NEXT", left), ("PREV", right)):
        if a.get("dev") and a["dev"] == b.get("dev"):
            record("pci", side, "WARN", f"same RDMA device ({a['dev']})")
        elif not a.get("domain") or not b.get("domain"):
            record("pci", side, "UNKNOWN", "PCI domain unavailable")
        elif a["domain"] == b["domain"]:
            record("pci", side, "WARN", f"same PCI domain ({a['domain']})")
        compare_mtu("rail_mtu", side, a, b)
    for i, (a, b) in enumerate(zip(left, right)):
        compare_mtu("peer_mtu", f"path {i}", a, b)

    def status(findings):
        if any(f["status"] == "WARN" for f in findings):
            return "WARN"
        return "UNKNOWN" if findings else "PASS"

    return {key: {"status": status(items), "findings": items} for key, items in checks.items()}


def ring_report(results, warnings):
    results = results + [{}] * (4 - len(results))
    links = []
    for rank in range(4):
        peer = (rank + 1) % 4
        left = results[rank].get("ring", {}).get("NEXT", [{}, {}])
        right = results[peer].get("ring", {}).get("PREV", [{}, {}])
        checks = check_link(left, right)
        links.append({"src": rank, "dst": peer, **checks})
        for name, check in checks.items():
            if check["status"] == "WARN":
                details = ", ".join(f["where"] + " " + f["detail"] for f in check["findings"]
                                    if f["status"] == "WARN")
                warnings.append(f"Ring {rank}->{peer} {name}: {details}")
    return links


def print_ring(links, results):
    print("Switchless ring (advisory, NEXT -> PREV)")
    print("  Link     PCI       peer MTU  rail MTU")
    for link in links:
        print(f"  {link['src']} -> {link['dst']}   {link['pci']['status']:9s} "
              f"{link['peer_mtu']['status']:9s} {link['rail_mtu']['status']}")
    missing = sorted({f["detail"] for link in links for k in ("pci", "peer_mtu", "rail_mtu")
                      for f in link[k]["findings"] if f["status"] == "UNKNOWN"})
    if missing:
        print("  UNKNOWN: " + ", ".join(missing) + " (see --json for endpoints)")
    for i, node in enumerate(results):
        if "error" in node.get("ring", {}):
            print(f"  Rank {i} UNKNOWN: {node['ring']['error']}")


def ring_probes(nodes, fleet):
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import ring_probe

    if len(nodes) != 4 or len(set(nodes)) != 4:
        err = "need 3 distinct workers (WORKER, WORKER2, WORKER3) in scripts/local.sh in ring order"
        return [f'out["ring"] = {{"error": {err!r}}}'] * len(nodes)
    source = Path(ring_probe.__file__).read_text()
    probes = []
    for rank in range(4):
        try:
            paths = ring_probe.fleet_paths(fleet, rank) if fleet else None
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            probes.append(f'out["ring"] = {{"error": {f"cannot read supplied fleet ({reason})"!r}}}')
            continue
        except ValueError as exc:
            probes.append(f'out["ring"] = {{"error": {f"invalid supplied fleet ({exc})"!r}}}')
            continue
        probes.append(source + f"\nout['ring'] = probe_ring({rank}, {paths!r})")
    return probes


def main():
    ap = argparse.ArgumentParser(description="Read-only 4-Spark fleet health & consistency doctor")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    ap.add_argument("--min-avail-gib", type=float, default=3.0, help="Minimum MemAvailable GiB per rank")
    ap.add_argument("--max-skew-s", type=float, default=1.0, help="Maximum clock skew across ranks (s)")
    ap.add_argument("--check-ring", action="store_true", help="Compare switchless PCI domains and path MTUs")
    ap.add_argument("--ring-fleet", type=Path, metavar="FILE",
                    help="Check a shared fleet file on rank 0 instead of each running rank's installed file")
    args = ap.parse_args()
    if args.ring_fleet and not args.check_ring:
        ap.error("--ring-fleet requires --check-ring")

    nodes = ["local"] + parse_workers()
    extras = ring_probes(nodes, args.ring_fleet) if args.check_ring else [""] * len(nodes)
    with cf.ThreadPoolExecutor(max_workers=len(nodes)) as ex:
        results = list(ex.map(probe_node, nodes, extras))

    issues = []
    warnings = []

    for r in results:
        if not r.get("ok"):
            issues.append(f"Node {r['target']} unreachable: {r.get('error')}")

    ok_nodes = [r for r in results if r.get("ok")]
    if ok_nodes:
        # Page size & kernel consistency
        psizes = {r["page_size"] for r in ok_nodes}
        if len(psizes) > 1:
            issues.append(f"Mixed page sizes across fleet: {sorted(psizes)}")
        kernels = {r["kernel"] for r in ok_nodes}
        if len(kernels) > 1:
            warnings.append(f"Mixed kernel releases across fleet: {sorted(kernels)}")

        # Binary & env consistency
        running = [r for r in ok_nodes if r.get("engine", {}).get("running")]
        if len(running) != len(ok_nodes):
            warnings.append(f"dsgb10_rank running on {len(running)}/{len(ok_nodes)} nodes")
        if running:
            exe_hashes = {r["engine"]["exe_sha256"] for r in running}
            if len(exe_hashes) > 1:
                issues.append(f"Mismatched dsgb10_rank binary SHA-256 across ranks: {len(exe_hashes)} distinct")
            env_hashes = {r["engine"]["num_env_sha256"] for r in running}
            if len(env_hashes) > 1:
                issues.append(f"Mismatched DSGB10_* numerical env across ranks: {len(env_hashes)} distinct")

        # Memory headroom
        for r in ok_nodes:
            avail_gib = r.get("memory", {}).get("MemAvailable", 0) / (1024 ** 3)
            if avail_gib < args.min_avail_gib:
                issues.append(f"{r['host']}: low MemAvailable {avail_gib:.2f} GiB (< {args.min_avail_gib} GiB)")

        # Clock skew (RTT-adjusted offset relative to rank 0)
        offs = [r.get("clock_offset_s", 0.0) for r in ok_nodes]
        skew = max(offs) - min(offs)
        if skew > args.max_skew_s:
            warnings.append(f"Clock skew {skew:.3f}s exceeds {args.max_skew_s}s")

        # Thermal throttling
        for r in ok_nodes:
            gpu = r.get("gpu", {})
            if gpu.get("hw_thermal_throttle") == "Active" or gpu.get("sw_thermal_throttle") == "Active":
                warnings.append(f"{r['host']}: GPU thermal throttling active ({gpu.get('temp_c')}C)")

        # RoCE active links
        for r in ok_nodes:
            active = [n for n in r.get("roce", []) if "ACTIVE" in n.get("state", "")]
            if not active:
                issues.append(f"{r['host']}: no ACTIVE InfiniBand/RoCE port found")

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "nodes": results,
    }

    if args.check_ring:
        report["ring"] = ring_report(results, warnings)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== PICO-DGX-DS4 FLEET DOCTOR ===")
        for r in results:
            if not r.get("ok"):
                print(f"  [FAIL] {r['target']}: {r.get('error')}")
                continue
            avail = r["memory"].get("MemAvailable", 0) / (1024 ** 3)
            tot = r["memory"].get("MemTotal", 0) / (1024 ** 3)
            eng = r["engine"]
            gpu = r.get("gpu", {})
            active_roce = sum(1 for n in r.get("roce", []) if "ACTIVE" in n.get("state", ""))
            exe_short = eng.get("exe_sha256", "-")[:10]
            env_short = eng.get("num_env_sha256", "-")[:10]
            print(
                f"  [OK]   {r['host']:8s} | mem={avail:5.1f}/{tot:5.1f} GiB | "
                f"page={r['page_size']//1024}K | gpu={gpu.get('temp_c','?')}C {gpu.get('gfx_mhz','?')}MHz | "
                f"roce={active_roce} up | bin={exe_short} env={env_short}"
            )
        if args.check_ring:
            print_ring(report["ring"], results)
        if warnings:
            print("WARNINGS:")
            for w in warnings:
                print(f"  - {w}")
        if issues:
            print("ISSUES:")
            for i in issues:
                print(f"  - {i}")
        else:
            print("STATUS: PASS (0 blocking issues)")

    sys.exit(0 if not issues else 1)


if __name__ == "__main__":
    main()
