#!/usr/bin/env python3
"""Exercise cancellation at the Messages ↔ engine boundary; no GPU or model required.

    python3 frontend/tools/cancel_protocol_test.py frontend/target/release/dsfront tokenizer.json

Uses the 1214 tokenizer, a private Unix socket and a loopback-only frontend.
The scripted peer checks SUBMIT's actual IDs, reuse cap and parent, not just HTTP usage.
"""

import base64
from contextlib import closing, contextmanager
import http.client
import json
from pathlib import Path
from select import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib

from metrics_test import read_frame, send_frame


def image():
    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 96, 96, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 96) * 96)) + chunk(b"IEND", b""))
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                           "data": base64.b64encode(png).decode()}}


def request(case, continued=False):
    parts = [{"type": "text", "text": "Remember this input. " * 100}]
    if case != "tool":
        parts.append(image())
    messages = [{"role": "user", "content": parts}]
    if continued:
        # Even the first generated token matches. The peer must not be authorized to reuse it.
        messages += [{"role": "assistant", "content": "x"}, {"role": "user", "content": "continue"}]
    body = {"model": "cancel-test", "system": case, "stream": not continued, "max_tokens": 256,
            "thinking": {"type": "disabled"}, "messages": messages}
    if case == "tool":
        body["tools"] = [{"name": "probe", "input_schema": {"type": "object", "properties": {"v": {"type": "string"}}}}]
    return json.dumps(body)


@contextmanager
def post(port, case, continued=False):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=8)) as client:
        client.request("POST", "/v1/messages", request(case, continued), {"Content-Type": "application/json"})
        yield client


def submit(reader, case):
    kind, data = read_frame(reader)
    assert kind == 2, (case, "expected SUBMIT", kind)
    req, session, base = struct.unpack_from("<QQQ", data)
    flags, _, hint, stops, count = struct.unpack_from("<5I", data, 48)
    assert flags & 2 and bool(flags & 128) == (case != "tool"), (case, flags)  # KEEP, IMAGES_PAGED
    prompt = struct.unpack_from(f"<{count}I", data, 72 + 4 * stops)
    return req, session, base, flags, hint, prompt


def tokens(peer, req, ids):
    send_frame(peer, 0x82, struct.pack(f"<QII{len(ids)}I", req, len(ids), 0, *ids))


def done(peer, req, reason, prompt, generated, cached=0):
    err = b"injected error" if reason == 4 else b""
    send_frame(peer, 0x83, struct.pack("<QIIIIQQQII", req, reason, prompt, cached, generated,
                                      0, 1000, 1000, len(err), 0) + err)


def interrupt(port, peer, reader, case, output):
    with post(port, case) as client:
        req, session, _, _, _, prompt = submit(reader, case)
        with client.getresponse() as response:
            assert response.status == 200, response.read()
            if output:
                tokens(peer, req, output)
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                event = json.loads(line[5:])
                assert event["type"] not in ("message_stop", "error"), event
                if not output and event["type"] == "message_start":
                    break
                delta = event.get("delta", {})
                if case == "tool":
                    if delta.get("type") == "input_json_delta":  # still inside a DSML invocation
                        break
                elif delta.get("type") == "text_delta":
                    break
            else:
                raise AssertionError(f"{case}: no SSE data before disconnect")
    assert read_frame(reader) == (3, struct.pack("<Q", req)), (case, "expected CANCEL")
    return req, session, prompt


def resume(port, peer, reader, case, ids, reason=2):
    output = ids if case == "tool" else ids[:1]
    req, session, prompt = interrupt(port, peer, reader, case, output)
    with post(port, case, continued=True) as client:
        # Hold DONE while "continue" races cancellation. Never publish a busy prompt.
        assert not select([peer], [], [], 0.06)[0], f"{case}: SUBMIT or RELEASE before DONE"
        tokens(peer, req, ids[:1])  # a late burst may arrive even after CANCEL
        done(peer, req, reason, len(prompt), len(output) + 1)
        req2, child, parent, flags, hint, replay = submit(reader, case)
        assert replay[:len(prompt)+1] == prompt + (ids[0],), "fixture must share the generated prefix"
        assert session in (child, parent), (case, session, child, parent)
        assert flags & 32 and hint == len(prompt), (case, "missing/incorrect hard reuse cap", flags, hint, len(prompt))
        tokens(peer, req2, ids[:1])
        done(peer, req2, 0, len(replay), 1, cached=hint)
        result = json.load(client.getresponse())
        assert result["usage"]["cache_read_input_tokens"] == hint, result
        assert result["content"] == [{"type": "text", "text": "x"}], result
    print(f"PASS {case}: late tokens, immediate continuation, hard cap at {hint} input IDs")


def cancelled_with_client(port, peer, reader, ids):
    # Engine cancellation with a live client uses the normal terminal path,
    # not the disconnect cleanup. Prompt usage must survive checkpoint transfer.
    with post(port, "terminal") as client:
        req, session, _, _, _, prompt = submit(reader, "terminal")
        tokens(peer, req, ids[:1])
        done(peer, req, 2, len(prompt), 1)
        with client.getresponse() as response:
            events = [json.loads(line[5:]) for line in response if line.startswith(b"data:")]
        usage = next(e["usage"] for e in events if e["type"] == "message_delta")
        assert usage["input_tokens"] == len(prompt) and usage["output_tokens"] == 1, usage
    with post(port, "terminal", continued=True) as client:
        req, child, parent, flags, hint, replay = submit(reader, "terminal")
        assert session in (child, parent) and flags & 32 and hint == len(prompt)
        tokens(peer, req, ids[:1])
        done(peer, req, 0, len(replay), 1, cached=hint)
        assert json.load(client.getresponse())["usage"]["cache_read_input_tokens"] == hint
    print("PASS cancelled DONE with client attached: usage and input checkpoint preserved")


@contextmanager
def connection(listener, port):
    peer, _ = listener.accept()
    with peer, peer.makefile("rb") as reader:
        peer.settimeout(8)
        assert read_frame(reader) == (1, struct.pack("<II", 1, 0))
        name = b"cancel-test"
        hello = struct.pack("<IIIIII", 1, 16384, 150000, 1, 64, len(name)) + name
        peer.sendall(struct.pack("<IHH", len(hello), 0x81, 2) + hello)  # CAP_VISION_PAGED
        deadline = time.monotonic() + 6
        while True:
            try:
                with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)) as client:
                    client.request("GET", "/health")
                    if client.getresponse().status == 200:
                        break
            except ConnectionRefusedError:
                pass
            assert time.monotonic() < deadline, "frontend startup timed out"
            time.sleep(0.01)
        yield peer, reader


def exercise(listener, port, ids):
    with connection(listener, port) as (peer, reader):
        for case in ("image", "tool"):
            resume(port, peer, reader, case, ids)
        resume(port, peer, reader, "stop-race", ids, reason=0)
        cancelled_with_client(port, peer, reader, ids)
        for case in ("early", "error", "mismatch", "wrong-count", "timeout"):
            output = [] if case == "early" else ids[:1]
            req, session, prompt = interrupt(port, peer, reader, case, output)
            if case != "timeout":
                done(peer, req, 4 if case == "error" else 2, len(prompt) + int(case == "mismatch"),
                     len(output) + int(case == "wrong-count"))
            assert read_frame(reader) == (4, struct.pack("<Q", session)), (case, "expected RELEASE")
            if case == "timeout":
                done(peer, req, 2, len(prompt), len(output))  # a late terminal cannot resurrect it
            print(f"PASS {case}: no unsafe promotion")
        _, lost, _ = interrupt(port, peer, reader, "disconnect", ids[:1])
        # Drop the engine connection without DONE. The next peer must not inherit a match.
    with connection(listener, port) as (peer, reader), post(port, "disconnect", continued=True) as client:
        req, child, parent, _, hint, prompt = submit(reader, "disconnect")
        assert lost not in (child, parent) and not hint, (lost, child, parent, hint)
        tokens(peer, req, ids[:1])
        done(peer, req, 0, len(prompt), 1)
        assert json.load(client.getresponse())["usage"]["cache_read_input_tokens"] == 0
        print("PASS engine disconnect: no reuse after reconnect")


def main(dsfront, tokenizer):
    partial = 'x\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="probe">\n<｜DSML｜ parameter name="v" string="true">unfinished'
    ids = json.loads(subprocess.check_output([dsfront, "tokenize", "/dev/stdin", "--tokenizer", tokenizer],
                                              input=partial.encode(), timeout=15))
    with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as listener:
        path = str(Path(tmp) / "engine.sock")
        listener.bind(path)
        listener.listen(1)
        listener.settimeout(15)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = subprocess.Popen([dsfront, "serve", "--tokenizer", tokenizer, "--encoding", "1214",
                                   "--engine-socket", path, "--listen", f"127.0.0.1:{port}"])
        try:
            exercise(listener, port, ids)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    if len(sys.argv) != 3 or not __debug__:
        sys.exit("usage: python3 cancel_protocol_test.py DSFRONT TOKENIZER_JSON")
    main(*sys.argv[1:])
