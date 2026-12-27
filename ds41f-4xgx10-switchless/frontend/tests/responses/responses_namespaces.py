#!/usr/bin/env python3
"""Namespace regression for dsfront serve --encoding 1214 backed by dsfront mock-engine.

    python3 responses_namespaces.py --base-url http://127.0.0.1:19529/v1 --model mock

The mock, not a live model, emits the requested qualified tool name deterministically.
"""

import argparse
import json
import os

from responses_e2e import RequestError, ResponsesClient, check, parse_sse_envelope, validate_completed_text


def group(name, *tools):
    return {"type": "namespace", "name": name, "description": f"Tools for {name}.", "tools": list(tools)}


FUNCTION = {"type": "function", "name": "lookup", "parameters": {
    "type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"], "additionalProperties": False,
}, "strict": True}
CUSTOM = {"type": "custom", "name": "lookup", "format": {"type": "text"}}
TOOLS = [FUNCTION, group("files", FUNCTION, dict(CUSTOM, name="patch")), group("notes", CUSTOM)]


def streamed(client, request):
    raw = []
    client.stream_response(dict(request, stream=True), raw)
    events = [data for _, _, data in parse_sse_envelope(raw)]
    check(events[-1]["type"] == "response.completed", "stream did not complete")
    result = events[-1]["response"]
    for i, event in enumerate(events):
        check(event["sequence_number"] == i, "non-contiguous sequence")
        if "response" in event:
            check(event["response"]["tools"] == TOOLS, "namespace declarations flattened on the wire")
    index, item = next((i, v) for i, v in enumerate(result["output"]) if "call_id" in v)
    parts = [e for e in events if e.get("output_index") == index]
    check(parts[0]["type"] == "response.output_item.added", "missing tool start")
    for field in ("id", "call_id", "type", "namespace", "name"):
        check(parts[0]["item"].get(field) == item.get(field), f"changed tool identity: {field}")
    check(parts[-1]["type"] == "response.output_item.done" and parts[-1]["item"] == item, "tool item mismatch")
    custom = item["type"] == "custom_tool_call"
    prefix = "response.custom_tool_call_input" if custom else "response.function_call_arguments"
    field = "input" if custom else "arguments"
    deltas = parts[1:-2]
    check(deltas and all(e["type"] == prefix + ".delta" for e in deltas), "missing or wrong delta kind")
    check(all(e["item_id"] == item["id"] for e in parts[1:-1]), "tool fragment routed to another item")
    check(parts[-2]["type"] == prefix + ".done", "missing tool payload completion")
    check("".join(e["delta"] for e in deltas) == parts[-2][field] == item[field], "changed tool payload")
    return result


def roundtrip(client, namespace, name, kind, stream, choice):
    qualified = f"{namespace}::{name}" if namespace else name
    args = {"input": 'note "A"\nline 2'} if kind == "custom" else {"key": "A"}
    request = {"model": client.model, "input": f"MOCK_TOOL {qualified} {json.dumps(args)}",
               "tools": TOOLS, "tool_choice": choice, "store": True, "reasoning": {"effort": "none"}}
    result = streamed(client, request) if stream else client.post_response(request)
    check(result["status"] == "completed" and result["tools"] == TOOLS, "unexpected response or tools")
    check(result["tool_choice"] == choice, "changed tool_choice")
    call, = [v for v in result["output"] if "call_id" in v]
    expected = "custom_tool_call" if kind == "custom" else "function_call"
    check((call["type"], call.get("namespace"), call["name"]) == (expected, namespace, name), qualified)
    if kind == "custom":
        check(call["input"] == args["input"], "custom payload was not unwrapped")
    else:
        check(json.loads(call["arguments"]) == args, "wrong function arguments")
    rid = result["id"]
    check(client.get_response(rid) == result, "stored response changed")
    check(client.cancel_response(rid) == result, "terminal cancel changed response")
    follow = client.post_response({"model": client.model, "previous_response_id": rid, "store": False,
                                   "input": [{"type": expected + "_output", "call_id": call["call_id"], "output": "receipt-42"}]})
    check("receipt-42" in validate_completed_text(follow), "tool result missing after replay")
    print("PASS", qualified, kind, "SSE" if stream else "JSON", "and stored replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="mock frontend URL ending in /v1")
    parser.add_argument("--model", default="mock")
    args = parser.parse_args()
    client = ResponsesClient(args.base_url, args.model, timeout=30, api_key=os.getenv("API_KEY"))
    roundtrip(client, "files", "lookup", "function", True, {"type": "function", "name": "lookup", "namespace": "files"})
    roundtrip(client, "notes", "lookup", "custom", True, {"type": "custom", "name": "lookup", "namespace": "notes"})
    roundtrip(client, None, "lookup", "function", False, "auto")
    roundtrip(client, "files", "patch", "custom", False, {"type": "custom", "name": "patch"})
    for label, tools in [
        ("nested namespace", [group("outer", group("inner", FUNCTION))]),
        ("hosted tool", [group("files", {"type": "web_search"})]),
        ("duplicate qualified name", [group("files", FUNCTION, FUNCTION)]),
        ("non-array tools", [dict(group("files"), tools={})]),
    ]:
        try:
            client.post_response({"model": args.model, "input": "hello", "tools": tools})
        except RequestError as exc:
            check(exc.status == 400 and "error" in json.loads(exc.body), f"{label}: {exc}")
        else:
            raise AssertionError(f"accepted {label}")
    print("PASS namespace validation")


if __name__ == "__main__":
    main()
