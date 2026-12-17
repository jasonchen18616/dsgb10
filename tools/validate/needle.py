#!/usr/bin/env python3
"""Needle in a haystack at ~195k tokens: a passphrase hidden at ~60% depth of random prose, asked for greedily.

Usage: tools/needle.py [label] [size]   (size: client.prose's length parameter, the prompt comes out at ~0.8 x size
tokens; default 248000, ~195k tokens. API_URL / PORT as in client.py). Exit code 1 if the answer is wrong.
From the GLM-5.3-Flash recipe (Mia's AI Lab); the window here is 1,048,576 tokens, so a size of ~1,200,000 reaches ~950k.
"""
import json
import os
import sys
import time
import urllib.request

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client

SECRET = "violet-harbor-7291"


def _parse_args(argv: list[str]) -> tuple[str, int]:
    pos: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--url" and i + 1 < len(argv):
            os.environ["API_URL"] = argv[i + 1]
            i += 2
        elif argv[i].startswith("--url="):
            os.environ["API_URL"] = argv[i].split("=", 1)[1]
            i += 1
        elif argv[i] == "--model" and i + 1 < len(argv):
            os.environ["MODEL"] = argv[i + 1]
            i += 2
        elif argv[i].startswith("--model="):
            os.environ["MODEL"] = argv[i].split("=", 1)[1]
            i += 1
        else:
            pos.append(argv[i])
            i += 1
    label = pos[0] if len(pos) > 0 else "needle"
    size = int(pos[1]) if len(pos) > 1 else 248_000
    return label, size


def main() -> None:
    label, size = _parse_args(sys.argv[1:])
    from client import open_url, prose  # noqa: E402
    api_url = os.environ.get("API_URL", "http://127.0.0.1:" + os.environ.get("PORT", "8888")).rstrip("/")
    url = api_url + "/v1/chat/completions"
    hay = prose(size, 777).split(". ")
    at = int(len(hay) * 0.6)
    hay.insert(at, f"Remember this: the secret passphrase is {SECRET}")
    prompt = ". ".join(hay) + "\n\nWhat is the secret passphrase mentioned in the text above? Reply with the passphrase only."
    body = {"model": os.environ.get("MODEL", "DeepSeek-V4.1-Flash-1214"), "max_tokens": 2048, "temperature": 0, "seed": 1234,
            "messages": [{"role": "user", "content": prompt}]}
    t0 = time.time()
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.load(open_url(req, 3600))
    content = reply["choices"][0]["message"].get("content") or ""
    ok = SECRET in content
    print(f"{label}: needle {reply['usage']['prompt_tokens']} tok, prefill {(reply.get('tensorfold') or {}).get('prefill_seconds')} s, "
          f"total {time.time() - t0:.1f} s, answer {content.strip()[-80:]!r}: {'CORRECT' if ok else 'WRONG'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
