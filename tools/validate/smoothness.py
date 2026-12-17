#!/usr/bin/env python3
"""Concurrent smoothness & inter-token latency jitter benchmark.

Measures real client-perceived SSE smoothness across:
  1. Steady C=4 concurrent streaming chats (P50/P95/P99/max inter-delta gap)
  2. C=4 active streaming chats interrupted by an incoming 20K-token cold prompt
     and a burst of 3x 3K-token prompts
  3. Long agentic tool-call streaming (time to first visible tool-call delta & gaps)

Usage:
    python3 tools/validate/smoothness.py [http://127.0.0.1:8888]
"""
import concurrent.futures as cf
import json
import sys
import time
import urllib.request

import client  # noqa: F401  (installs API_KEY / API_KEY_FILE Authorization header)

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8888").rstrip("/")
MODEL = "DeepSeek-V4.1-Flash-1214-DERISKED-FP8"


def stream_chat(messages, max_tokens=200, temperature=0.0, tools=None, seed=42, delay_s=0.0):
    if delay_s > 0:
        time.sleep(delay_s)
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "chat_template_kwargs": {"thinking": False},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    times = []
    tool_times = []
    text_chars = 0
    tool_chars = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            if not raw.startswith(b"data: "):
                continue
            payload = raw[6:].strip()
            if payload == b"[DONE]":
                break
            ev = json.loads(payload)
            ch = (ev.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            now = time.perf_counter()
            if delta.get("content") or delta.get("reasoning_content"):
                times.append(now)
                text_chars += len(delta.get("content") or "") + len(delta.get("reasoning_content") or "")
            if delta.get("tool_calls"):
                times.append(now)
                tool_times.append(now)
                for tc in delta["tool_calls"]:
                    fn = tc.get("function") or {}
                    tool_chars += len(fn.get("name") or "") + len(fn.get("arguments") or "")
    t_end = time.perf_counter()
    gaps_ms = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    ttft_ms = (times[0] - t0) * 1000.0 if times else -1.0
    tt_tool_ms = (tool_times[0] - t0) * 1000.0 if tool_times else -1.0
    return {
        "ttft_ms": ttft_ms,
        "tt_tool_ms": tt_tool_ms,
        "total_s": t_end - t0,
        "events": len(times),
        "tool_events": len(tool_times),
        "text_chars": text_chars,
        "tool_chars": tool_chars,
        "gaps_ms": gaps_ms,
    }


def pct(xs, p):
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, int(len(s) * p / 100.0))
    return s[idx]


def summarize(label, results):
    all_gaps = [g for r in results for g in r["gaps_ms"]]
    max_gap = max(all_gaps) if all_gaps else 0.0
    g100 = sum(1 for g in all_gaps if g > 100)
    g200 = sum(1 for g in all_gaps if g > 200)
    g500 = sum(1 for g in all_gaps if g > 500)
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] >= 0]
    evs = sum(r["events"] for r in results)
    print(
        f"{label:32s} | ev={evs:4d} | ttft={pct(ttfts, 50):6.0f}ms | "
        f"gap p50={pct(all_gaps, 50):5.1f} p95={pct(all_gaps, 95):6.1f} "
        f"p99={pct(all_gaps, 99):6.1f} max={max_gap:7.1f}ms | "
        f">100ms:{g100:3d} >200ms:{g200:3d} >500ms:{g500:3d}"
    )


def main():
    print(f"Benchmarking concurrent smoothness on {URL} ...")
    # 1. Steady C=4
    prompts = [
        f"Write a detailed 180-word essay about topic #{i} (the physics of ocean waves and acoustics)."
        for i in range(4)
    ]
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        res1 = list(ex.map(lambda p: stream_chat([{"role": "user", "content": p}], max_tokens=220), prompts))
    summarize("1. Steady C=4 decode", res1)

    # 2. C=4 active decode + incoming 20K prompt + 3x 3.5K prompts
    long_20k = " ".join(f"rec_{i}: alpha beta gamma delta epsilon zeta eta theta" for i in range(1600))
    med_3k = " ".join(f"doc_{i}: alpha beta gamma delta epsilon zeta eta theta" for i in range(280))
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        f_dec = [
            ex.submit(
                stream_chat,
                [{"role": "user", "content": f"Write a 260-word story about explorer #{i} crossing Antarctica."}],
                280,
                0.0,
                None,
                100 + i,
                0.0,
            )
            for i in range(4)
        ]
        f_long = ex.submit(
            stream_chat,
            [{"role": "user", "content": long_20k + "\nAnswer with one word: OK."}],
            16,
            0.0,
            None,
            200,
            0.35,
        )
        f_meds = [
            ex.submit(
                stream_chat,
                [{"role": "user", "content": f"batch_{j} " + med_3k + "\nAnswer with one word: OK."}],
                16,
                0.0,
                None,
                300 + j,
                1.20 + j * 0.05,
            )
            for j in range(3)
        ]
        dec_res = [f.result() for f in f_dec]
        long_res = f_long.result()
        med_res = [f.result() for f in f_meds]
    summarize("2. C=4 decode during prefills", dec_res)
    print(
        f"   (interrupting 20K ttft={long_res['ttft_ms']:.0f}ms; "
        f"3x3.5K ttft={[round(r['ttft_ms']) for r in med_res]}ms)"
    )

    # 3. Long DSML tool call streaming
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write text content to a file path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        }
    ]
    r_tool = stream_chat(
        [
            {
                "role": "user",
                "content": (
                    "Call write_file to create '/tmp/demo.py' containing a 40-line Python script "
                    "implementing a binary search tree with insert, search, and inorder traversal."
                ),
            }
        ],
        max_tokens=512,
        temperature=0.0,
        tools=tools,
    )
    print(
        f"3. Tool-call streaming           | tool_ev={r_tool['tool_events']:3d} | "
        f"tt_first_tool={r_tool['tt_tool_ms']:6.0f}ms | total={r_tool['total_s']:.2f}s | "
        f"tool_chars={r_tool['tool_chars']}"
    )


if __name__ == "__main__":
    main()
