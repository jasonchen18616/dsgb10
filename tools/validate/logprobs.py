#!/usr/bin/env python3
"""Validate OpenAI HTTP & SSE output logprobs and top_logprobs on pico-dgx-ds4."""
import json
import math
import os
import sys
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from client import _api_key  # noqa: E402

URL = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("API_URL", "http://127.0.0.1:8888")).rstrip("/")
MODEL = os.environ.get("MODEL", "DeepSeek-V4.1-Flash-1214")
HEADERS = {"Content-Type": "application/json"}
if _api_key():
    HEADERS["Authorization"] = "Bearer " + _api_key()
PROMPT = "Count from one to five in words, separated by commas."


def post(body):
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        json.dumps(body).encode(),
        HEADERS,
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def post_stream(body):
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        json.dumps(body).encode(),
        HEADERS,
    )
    text = []
    lps = []
    with urllib.request.urlopen(req, timeout=60) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                break
            obj = json.loads(p)
            ch = (obj.get("choices") or [{}])[0]
            c = (ch.get("delta") or {}).get("content")
            if c:
                text.append(c)
            lp = ch.get("logprobs")
            if lp and lp.get("content"):
                lps.extend(lp["content"])
    return "".join(text), lps


def main():
    base = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 32,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    # 1. Baseline without logprobs
    r0 = post(base)
    txt0 = r0["choices"][0]["message"]["content"]
    assert r0["choices"][0]["logprobs"] is None, "expected null logprobs when disabled"

    # 2. Non-streaming with logprobs + top_logprobs=5
    r1 = post({**base, "logprobs": True, "top_logprobs": 5})
    txt1 = r1["choices"][0]["message"]["content"]
    assert txt1 == txt0, f"token drift with logprobs enabled: {txt1!r} != {txt0!r}"
    lp1 = r1["choices"][0]["logprobs"]["content"]
    assert len(lp1) > 0, "empty logprobs.content"
    for e in lp1:
        assert isinstance(e["token"], str)
        assert isinstance(e["bytes"], list) and len(e["bytes"]) > 0
        assert math.isfinite(e["logprob"]) and e["logprob"] <= 1e-5
        top = e["top_logprobs"]
        assert len(top) == 5, f"expected 5 top_logprobs, got {len(top)}"
        for i in range(1, len(top)):
            assert top[i - 1]["logprob"] >= top[i]["logprob"] - 1e-6, "top_logprobs not sorted descending"
    print(f"PASS non-streaming logprobs ({len(lp1)} tokens, top_logprobs=5, 0 token drift)")

    # 3. Streaming SSE with logprobs + top_logprobs=5
    txt2, lp2 = post_stream({**base, "stream": True, "logprobs": True, "top_logprobs": 5})
    assert txt2 == txt0, f"SSE text mismatch: {txt2!r} != {txt0!r}"
    assert len(lp2) == len(lp1), f"SSE logprob count {len(lp2)} != {len(lp1)}"
    for a, b in zip(lp1, lp2):
        assert a["token"] == b["token"] and abs(a["logprob"] - b["logprob"]) < 1e-6
    print(f"PASS streaming SSE logprobs ({len(lp2)} tokens, exact match with non-streaming)")

    # 4. Invalid top_logprobs=21 must return HTTP 400
    try:
        post({**base, "logprobs": True, "top_logprobs": 21})
        raise AssertionError("expected HTTP 400 for top_logprobs=21")
    except urllib.error.HTTPError as e:
        assert e.code == 400, f"expected 400, got {e.code}"
    print("PASS validation rejects top_logprobs=21 with HTTP 400")


if __name__ == "__main__":
    main()
