#!/usr/bin/env python3
"""Messages dynamic-tool regression against an existing loopback dsfront (stdlib only).

    python3 frontend/tools/dynamic_tools_test.py http://127.0.0.1:18890 [KEY_FILE] [--long-history]

All history is synthetic. No tool is executed. Check schema visibility by counting tokens,
not by requiring a particular tool call or text from the model.
"""
import argparse
from contextlib import closing
import http.client
import json
from pathlib import Path
from urllib.parse import urlsplit


def update(kind, name="weather_now"):
    return {"role": "system", "content": [
        {"type": kind, "tool": {"type": "tool_reference", "name": name}}]}


def exchange(name, result):
    call_id = "toolu_history_" + name
    return [
        {"role": "assistant", "content": [{"type": "tool_use", "id": call_id, "name": name, "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": result}]},
    ]


def streamed_message(response, expected):
    """Reassemble Messages SSE tool inputs and require the terminal usage and stop events."""
    assert response.getheader("Content-Type", "").startswith("text/event-stream")
    message, opened, partial = None, None, []
    finished = stopped = False
    for line in response:
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        kind = event["type"]
        if kind == "ping":
            continue
        assert not stopped, "event after message_stop"
        if kind == "message_start":
            assert message is None
            message = event["message"]
            assert message["usage"]["input_tokens"] == expected
        elif kind == "content_block_start":
            assert not finished and opened is None and event["index"] == len(message["content"])
            opened, partial = event["content_block"], []
        elif kind == "content_block_delta":
            assert opened is not None and event["index"] == len(message["content"])
            if opened["type"] == "tool_use":
                assert event["delta"]["type"] == "input_json_delta"
                partial.append(event["delta"]["partial_json"])
        elif kind == "content_block_stop":
            assert opened is not None and event["index"] == len(message["content"])
            if partial:
                opened["input"] = json.loads("".join(partial))
            message["content"].append(opened)
            opened = None
        elif kind == "message_delta":
            assert not finished and opened is None
            message.update(event["delta"], usage=event["usage"])
            finished = True
        elif kind == "message_stop":
            assert finished
            stopped = True
        else:
            raise AssertionError(f"unexpected SSE event: {event}")
    assert stopped, "stream ended without message_stop"
    return message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="loopback HTTP base URL, with or without /v1")
    parser.add_argument("key_file", nargs="?", type=Path)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--long-history", action="store_true", help="also count a synthetic update at messages[291]")
    parser.add_argument("--large-prefix", action="store_true",
                        help="generate twice on an isolated 1M instance with a synthetic 600K prefix, checking KV reuse")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without Python optimization")
    url = urlsplit(args.url)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.username is not None
            or url.path.rstrip("/") not in ("", "/v1") or url.query or url.fragment):
        parser.error("expected http://127.0.0.1:PORT or http://[::1]:PORT")
    host = "127.0.0.1" if url.hostname == "localhost" else url.hostname
    headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if args.key_file:
        headers["x-api-key"] = args.key_file.read_text(encoding="utf-8").strip()

    with closing(http.client.HTTPConnection(host, url.port, timeout=10)) as conn:
        conn.request("GET", "/v1/models", headers=headers)
        response = conn.getresponse()
        assert response.status == 200, response.status
        capabilities = json.load(response)["data"][0]["api_capabilities"]["anthropic_messages"]
        assert capabilities["tool_update"] == "in-history", capabilities

    def post(body, *, counting=False, expected=None, status=200):
        path = "/v1/messages/count_tokens" if counting else "/v1/messages"
        with closing(http.client.HTTPConnection(host, url.port, timeout=360 if args.large_prefix else 120)) as conn:
            conn.request("POST", path, json.dumps(body), headers)
            response = conn.getresponse()
            assert response.status == status, (path, response.status, response.read(512))
            if status == 200 and body.get("stream") and not counting:
                return streamed_message(response, expected)
            return json.load(response)

    schema = {"type": "object", "properties": {}}
    base = {"name": "check_updates", "description": "Check available tools.", "input_schema": schema}
    weather = {"name": "weather_now", "description": "Get local weather.", "input_schema": schema, "defer_loading": True}

    def request(messages, tool=weather):
        return dict(model=args.model, messages=messages, tools=[base, tool], temperature=0,
                    thinking={"type": "disabled"}, max_tokens=96)

    def count(body):
        n = post(body, counting=True)["input_tokens"]
        assert type(n) is int and n > 0, n
        return n

    before = [{"role": "user", "content": "Check for updates, then get local weather if available. Otherwise say OK."}]
    before += exchange("check_updates", "Check complete.")
    added = before + [update("tool_addition")]
    removed = added + exchange("weather_now", "Clear.") + [update("tool_removal")]
    again = removed + [{"role": "assistant", "content": "Clear."},
                       {"role": "user", "content": "Get local weather again if available. Otherwise say OK."},
                       update("tool_addition")]
    # Vary only the deferred schema. A server ignoring defer_loading or silently dropping
    # the addition cannot satisfy both checks, even when the model emits only text.
    longer = dict(weather, description=weather["description"] + " Forecast detail." * 16)
    assert count(request(before)) == count(request(before, longer)), "deferred schema visible before addition"
    assert count(request(added, longer)) > count(request(added)), "added schema missing"
    print("ok   deferred schema visibility", flush=True)

    if args.long_history or args.large_prefix:
        prefix = [{"role": role, "content": "OK"} for _ in range(144) for role in ("user", "assistant")]
        assert len(prefix + before) == 291
        print("ok   messages[291] addition, tokens:", count(request(prefix + added)), flush=True)

    if args.large_prefix:
        # No real session data or executable tools. Branch after the same 289-message
        # prompt with a synthetic call/result pair, then activate the 324th tool.
        catalog = [base] + [dict(base, name=f"fixture_{i}") for i in range(322)]
        warm = dict(request(prefix + before[:1]), tools=catalog, max_tokens=128)
        warm["messages"][0] = {"role": "user", "content": "Reference:" + " blue" * 590000}
        cold_n = count(warm)
        assert 550000 < cold_n < 900000, cold_n
        # A truncated tool invocation intentionally discards its session. Complete the
        # turn before checking whether the next prompt can reuse it.
        reply = post(warm)
        assert reply["stop_reason"] in ("end_turn", "tool_use"), reply["stop_reason"]
        cold = reply["usage"]
        assert cold["input_tokens"] + cold["cache_read_input_tokens"] == cold_n
        extended = dict(warm, tools=catalog + [weather], messages=warm["messages"] + added[1:])
        assert len(extended["messages"]) == 292
        n = count(extended)
        usage = post(extended)["usage"]
        cached = usage["cache_read_input_tokens"]
        assert usage["input_tokens"] + cached == n and cold_n < n and cached >= cold_n * 0.98, (cold_n, n, usage)
        print(f"ok   323 -> 324 tools: initial={cold_n}, extended={n}, cached={cached}", flush=True)

    for label, messages, active in [("deferred", before, False), ("added", added, True),
                                    ("removed after use", removed, False), ("re-added", again, True)]:
        expected = count(request(messages))
        allowed = {base["name"], weather["name"]} if active else {base["name"]}
        for stream in (False, True):
            message = post(dict(request(messages), stream=stream), expected=expected)
            assert message["type"] == "message" and message["role"] == "assistant" and message["content"]
            usage = message["usage"]
            assert usage["input_tokens"] + usage["cache_read_input_tokens"] == expected, (label, usage, expected)
            calls = [b for b in message["content"] if b["type"] == "tool_use"]
            for call in calls:
                assert call["name"] in allowed, (label, "inactive tool", call["name"])
                assert call["id"] and isinstance(call["input"], dict), call
            assert (message["stop_reason"] == "tool_use") == bool(calls), (label, message["stop_reason"])
            print(f"ok   {label}, stream={stream}, tokens={expected}, calls={[c['name'] for c in calls]}", flush=True)

    for kind in ("tool_addition", "tool_removal"):
        bad = request(before + [update(kind, "undeclared_tool")])
        for counting in (True, False):
            reply = post(bad, counting=counting, status=400)
            assert reply["type"] == "error" and reply["error"]["type"] == "invalid_request_error", reply
        print(f"ok   unknown {kind} rejected on both routes", flush=True)


if __name__ == "__main__":
    main()
