#!/usr/bin/env python3
"""Unified release qualification runner for pico-dgx-ds4.

Profiles:
  smoke     - fleet-doctor + v4 baseline hash check + toolcheck + anthropiccheck
  numerical - smoke + validate.py + prompt_reuse + prefix_fanout
  release   - numerical + needle.py (and future Wave 1-5 gates as they land)

Usage:
  python3 tools/validate/qualify.py --record-baseline
  python3 tools/validate/qualify.py --profile smoke
  python3 tools/validate/qualify.py --profile release
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURE_PATH = ROOT / "tools/validate/fixtures/v4_baseline.json"

BASELINE_CASES = [
    # Greedy prose (3)
    {"id": "greedy_0", "temp": 0.0, "top_p": 1.0, "seed": 100, "max_tokens": 128,
     "prompt": "Explain how a refrigerator works, in plain language, with a few paragraphs."},
    {"id": "greedy_1", "temp": 0.0, "top_p": 1.0, "seed": 101, "max_tokens": 128,
     "prompt": "Write a short story about a lighthouse keeper who finds a message in a bottle."},
    {"id": "greedy_2", "temp": 0.0, "top_p": 1.0, "seed": 102, "max_tokens": 128,
     "prompt": "Compare the Roman and Han empires: government, economy, military, legacy."},
    # Seeded prose T=0.7, top_p=0.95 (4)
    {"id": "prose_p95_0", "temp": 0.7, "top_p": 0.95, "seed": 200, "max_tokens": 128,
     "prompt": "Explain how a refrigerator works, in plain language, with a few paragraphs."},
    {"id": "prose_p95_1", "temp": 0.7, "top_p": 0.95, "seed": 201, "max_tokens": 128,
     "prompt": "Write a short story about a lighthouse keeper who finds a message in a bottle."},
    {"id": "prose_p95_2", "temp": 0.7, "top_p": 0.95, "seed": 202, "max_tokens": 128,
     "prompt": "Compare the Roman and Han empires: government, economy, military, legacy."},
    {"id": "prose_p95_3", "temp": 0.7, "top_p": 0.95, "seed": 203, "max_tokens": 128,
     "prompt": "Describe the history and engineering challenges of building transoceanic telegraph cables."},
    # Seeded prose T=0.7, top_p=1.0 (3)
    {"id": "prose_p10_0", "temp": 0.7, "top_p": 1.0, "seed": 300, "max_tokens": 128,
     "prompt": "Explain how a refrigerator works, in plain language, with a few paragraphs."},
    {"id": "prose_p10_1", "temp": 0.7, "top_p": 1.0, "seed": 301, "max_tokens": 128,
     "prompt": "Write a short story about a lighthouse keeper who finds a message in a bottle."},
    {"id": "prose_p10_2", "temp": 0.7, "top_p": 1.0, "seed": 302, "max_tokens": 128,
     "prompt": "Compare the Roman and Han empires: government, economy, military, legacy."},
    # Seeded code T=0.7, top_p=0.95 (2)
    {"id": "code_p95_0", "temp": 0.7, "top_p": 0.95, "seed": 400, "max_tokens": 128,
     "prompt": "Write a Python LRU cache class with get/put, type hints, and unit tests."},
    {"id": "code_p95_1", "temp": 0.7, "top_p": 0.95, "seed": 401, "max_tokens": 128,
     "prompt": "Write a Rust function that parses a CSV line with quoted fields, plus tests."},
]


def _auth_headers():
    sys.path.insert(0, str(ROOT / "tools/validate"))
    import client
    key = client._api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def query_case(url, model, case):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": case["prompt"]}],
        "max_tokens": case["max_tokens"],
        "temperature": case["temp"],
        "top_p": case["top_p"],
        "seed": case["seed"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json", **_auth_headers()}
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(body).encode(),
        headers,
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.load(r)
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    finish = resp["choices"][0].get("finish_reason")
    return {
        "id": case["id"],
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "finish_reason": finish,
        "completion_tokens": (resp.get("usage") or {}).get("completion_tokens", 0),
        "preview": content[:80],
    }


def run_cmd(name, cmd, env=None):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env)
    dt = time.perf_counter() - t0
    ok = r.returncode == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {name:24s} ({dt:5.1f}s)", flush=True)
    if not ok:
        tail = "\n".join((r.stdout + "\n" + r.stderr).strip().splitlines()[-15:])
        print(tail, flush=True)
    return {"name": name, "ok": ok, "seconds": round(dt, 2), "rc": r.returncode}


def main():
    ap = argparse.ArgumentParser(description="pico-dgx-ds4 release qualification runner")
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--profile", choices=("smoke", "numerical", "release"), default="smoke")
    ap.add_argument("--record-baseline", action="store_true", help="Record current server outputs as v4 baseline")
    args = ap.parse_args()

    url = args.url.rstrip("/")

    if args.record_baseline:
        FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        recs = {}
        for c in BASELINE_CASES:
            res = query_case(url, args.model, c)
            recs[c["id"]] = res
            print(f"  recorded {c['id']:12s} sha256={res['sha256'][:12]} tok={res['completion_tokens']}", flush=True)
        payload = {
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": args.model,
            "note": "Reconstructed v4 verified baseline hashes",
            "cases": recs,
        }
        FIXTURE_PATH.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved baseline fixture to {FIXTURE_PATH}")
        return

    gates = []
    gates.append(run_cmd("fleet-doctor", [sys.executable, "scripts/fleet-doctor.py"]))
    gates.append(run_cmd("weights-integrity", [sys.executable, "scripts/weights-integrity.py", "--verify", "--mode", "fast"]))

    # Baseline hash regression gate
    if not FIXTURE_PATH.exists():
        print(f"[FAIL] v4-baseline-hashes: missing {FIXTURE_PATH} (run --record-baseline first)")
        gates.append({"name": "v4-baseline-hashes", "ok": False, "detail": "missing fixture"})
    else:
        expected = json.loads(FIXTURE_PATH.read_text())["cases"]
        t0 = time.perf_counter()
        mismatches = []
        for c in BASELINE_CASES:
            got = query_case(url, args.model, c)
            exp = expected.get(c["id"], {})
            if got["sha256"] != exp.get("sha256"):
                mismatches.append({"id": c["id"], "expected": exp.get("sha256"), "got": got["sha256"]})
        dt = time.perf_counter() - t0
        ok = len(mismatches) == 0
        print(f"[{'PASS' if ok else 'FAIL'}] {'v4-baseline-hashes':24s} ({dt:5.1f}s) {len(BASELINE_CASES)-len(mismatches)}/{len(BASELINE_CASES)}", flush=True)
        for m in mismatches:
            print(f"  MISMATCH {m['id']}: exp={m['expected'][:12]} got={m['got'][:12]}", flush=True)
        gates.append({"name": "v4-baseline-hashes", "ok": ok, "seconds": round(dt, 2), "mismatches": mismatches})

    gate_env = {**os.environ, "API_URL": url, "MODEL": args.model}
    gate_env.pop("PORT", None)

    gates.append(run_cmd("toolcheck", [sys.executable, "tools/validate/toolcheck.py", url], env=gate_env))
    gates.append(run_cmd("anthropiccheck", [sys.executable, "tools/validate/anthropiccheck.py", url], env=gate_env))
    gates.append(run_cmd("logprobs", [sys.executable, "tools/validate/logprobs.py", url], env=gate_env))

    if args.profile in ("numerical", "release"):
        gates.append(run_cmd("validate", [sys.executable, "tools/validate/validate.py", url, "--model", args.model], env=gate_env))
        gates.append(run_cmd("prompt_reuse", [sys.executable, "tools/validate/prompt_reuse.py"], env=gate_env))
        gates.append(run_cmd("prefix_fanout", [sys.executable, "tools/validate/prefix_fanout.py", "--url", url, "--model", args.model, "--levels", "1", "--fanout", "2", "--system-tokens", "2000", "--max-tokens", "32"], env=gate_env))

    if args.profile == "release":
        gates.append(run_cmd("needle", [sys.executable, "tools/validate/needle.py", "--url", url, "--model", args.model], env=gate_env))

    all_ok = all(g["ok"] for g in gates)
    receipt_dir = ROOT / "logs"
    receipt_dir.mkdir(exist_ok=True)
    receipt_path = receipt_dir / f"qualify_{args.profile}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    receipt = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": args.profile,
        "url": url,
        "ok": all_ok,
        "gates": gates,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nQualification ({args.profile}): {'PASS' if all_ok else 'FAIL'} — receipt: {receipt_path}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
