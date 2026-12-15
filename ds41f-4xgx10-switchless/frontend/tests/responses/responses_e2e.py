#!/usr/bin/env python3
"""Standalone black-box tests for an OpenAI-compatible Responses API.

Uses Python's stdlib + Pillow (only for the optional image probe); no OpenAI SDK.
The target service is never started or changed.

Examples:
  python responses_e2e.py
  python responses_e2e.py --stream-only --timeout 30
  python responses_e2e.py --select nonstream_text,tool_roundtrip
  python responses_e2e.py --include-optional
  python responses_e2e.py --list
Exit status: 0 if no selected test fails (PASS and SKIP both exit 0), else 1.
"""

import argparse
import base64
import http.client
import io
import json
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:9527/v1"
DEFAULT_MODEL = "yuelan_qwen_opus_asr_gx_20260421"
TERMINAL_EVENTS = {"response.completed", "response.failed", "response.incomplete", "error"}

WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "The city whose weather is requested."},
            "unit": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature unit.",
            },
        },
        "required": ["city"],
        "additionalProperties": False,
    },
}


class CheckFailure(AssertionError):
    pass


class SkipTest(Exception):
    pass


class RequestError(RuntimeError):
    def __init__(self, method, url, detail, status=None, body=""):
        self.method, self.url, self.status, self.body = method, url, status, body or ""
        message = "{} {}: {}".format(method, url, detail)
        snippet = " ".join(self.body.split())[:1200]
        if snippet:
            message += " | body: " + snippet
        super().__init__(message)


def check(condition, message):
    if not condition:
        raise CheckFailure(message)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def brief(value, limit=240):
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = repr(value)
    text = text.replace("\n", "\\n")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def alnum_upper(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def message_texts(item, label):
    content = item.get("content")
    check(isinstance(content, list), "{}.content must be a list, got {}".format(label, brief(content)))
    texts = []
    for index, part in enumerate(content):
        check(isinstance(part, dict), "{}.content[{}] must be an object, got {}".format(label, index, brief(part)))
        if part.get("type") == "output_text":
            text = part.get("text")
            check(
                isinstance(text, str) and bool(text.strip()),
                '{}.content[{}] ("output_text") needs non-empty string text, got {}'.format(
                    label, index, brief(text)
                ),
            )
            texts.append(text)
    return texts


def validate_base(response, label="response"):
    check(isinstance(response, dict), "{} must be a JSON object, got {}".format(label, brief(response)))
    check(response.get("object") == "response", '{}.object expected "response", got {}'.format(label, brief(response.get("object"))))
    check(
        isinstance(response.get("id"), str) and bool(response.get("id")),
        "{}.id must be a non-empty string, got {}".format(label, brief(response.get("id"))),
    )
    check(
        isinstance(response.get("status"), str) and bool(response.get("status")),
        "{}.status must be a non-empty string, got {}".format(label, brief(response.get("status"))),
    )
    check(isinstance(response.get("output"), list), "{}.output must be a list, got {}".format(label, brief(response.get("output"))))
    return response


def validate_completed_text(response, label="response"):
    validate_base(response, label)
    check(response.get("status") == "completed", '{}.status expected "completed", got {}'.format(label, brief(response.get("status"))))
    check(response.get("error") is None, "{}.error expected null, got {}".format(label, brief(response.get("error"))))
    messages = [
        (i, item) for i, item in enumerate(response["output"])
        if isinstance(item, dict) and item.get("type") == "message"
    ]
    check(
        bool(messages),
        "{}.output has no message item (types={})".format(
            label, [x.get("type") if isinstance(x, dict) else type(x).__name__ for x in response["output"]]
        ),
    )
    texts = []
    for index, item in messages:
        texts.extend(message_texts(item, "{}.output[{}]".format(label, index)))
    check(bool(texts), '{}: message item has no non-empty "output_text" content part'.format(label))
    text = "".join(texts)
    if "output_text" in response:
        check(
            isinstance(response["output_text"], str) and response["output_text"] == text,
            "{}.output_text must be a string matching message output_text: top={} message={}".format(
                label, brief(response["output_text"]), brief(text)
            ),
        )
    return text


def validate_usage(response, label="response"):
    usage = response.get("usage")
    check(isinstance(usage, dict), "{}.usage must be an object, got {}".format(label, brief(usage)))
    for key in ("input_tokens", "output_tokens"):
        value = usage.get(key)
        check(is_int(value) and value > 0, "{}.usage.{} must be a positive integer, got {}".format(label, key, brief(value)))
    if "total_tokens" in usage:
        expected = usage["input_tokens"] + usage["output_tokens"]
        check(
            is_int(usage["total_tokens"]) and usage["total_tokens"] == expected,
            "{}.usage.total_tokens expected {}, got {}".format(label, expected, brief(usage["total_tokens"])),
        )
    return usage


class ResponsesClient:
    def __init__(self, base_url, model, timeout, api_key=None):
        self.base_url, self.model, self.timeout, self.api_key = base_url.rstrip("/"), model, timeout, api_key
        # Do not route the localhost default target through ambient proxy settings.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _url(self, path):
        return "{}/{}".format(self.base_url, path.lstrip("/"))

    def _headers(self, stream):
        headers = {
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": "dsbg10-responses-e2e/1.0",
        }
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def _open(self, method, path, payload=None, stream=False):
        url = self._url(path)
        data, headers = None, self._headers(stream)
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            response = self._opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            raise RequestError(method, url, "HTTP {} {}".format(exc.code, exc.reason), exc.code, body)
        except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as exc:
            raise RequestError(method, url, "transport error: {}".format(getattr(exc, "reason", exc)))
        status = getattr(response, "status", 0)
        if not 200 <= status < 300:
            try:
                body = response.read().decode("utf-8", errors="replace")
            finally:
                response.close()
            raise RequestError(method, url, "unexpected HTTP status {}".format(status), status, body)
        return response

    def _json_request(self, method, path, payload=None):
        url, response = self._url(path), self._open(method, path, payload)
        try:
            raw = response.read()
        finally:
            response.close()
        text = raw.decode("utf-8-sig", errors="replace")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RequestError(method, url, "invalid JSON response: {}".format(exc), getattr(response, "status", None), text)

    def post_response(self, payload):
        return self._json_request("POST", "responses", payload)

    def get_response(self, response_id):
        return self._json_request("GET", "responses/" + urllib.parse.quote(str(response_id), safe=""))

    def cancel_response(self, response_id):
        path = "responses/" + urllib.parse.quote(str(response_id), safe="") + "/cancel"
        return self._json_request("POST", path)

    def stream_response(self, payload, raw_events):
        """POST stream=true, appending raw SSE records as they arrive."""
        url = self._url("responses")
        response = self._open("POST", "responses", payload, stream=True)
        try:
            content_type = response.headers.get_content_type()
            if content_type.lower() != "text/event-stream":
                body = response.read(65536).decode("utf-8", errors="replace")
                raise RequestError(
                    "POST", url, "expected Content-Type text/event-stream, got {!r}".format(content_type),
                    getattr(response, "status", None), body,
                )
            try:
                parse_sse_response(response, raw_events)
            except (OSError, http.client.HTTPException) as exc:
                raise RequestError(
                    "POST", url, "stream read failed after {} event(s): {}".format(len(raw_events), exc),
                    getattr(response, "status", None),
                )
        finally:
            response.close()


def parse_sse_response(response, raw_events):
    """Read SSE until EOF or a terminal response event."""
    event_name, data_lines = None, []

    def dispatch():
        nonlocal event_name, data_lines
        if event_name is None and not data_lines:
            return False
        data = "\n".join(data_lines)
        record = {"event": event_name, "data": data}
        raw_events.append(record)
        terminal = False
        if data.strip() == "[DONE]":
            record["done_marker"], terminal = True, True
        else:
            try:
                payload = json.loads(data)
                record["payload"] = payload
                if isinstance(payload, dict) and (event_name in TERMINAL_EVENTS or payload.get("type") in TERMINAL_EVENTS):
                    terminal = True
            except json.JSONDecodeError as exc:
                record["parse_error"] = "{} at char {}".format(exc.msg, exc.pos)
        event_name, data_lines = None, []
        return terminal

    first_line = True
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace")
        if first_line:
            first_line = False
            line = line[1:] if line.startswith("\ufeff") else line
        if line.endswith("\n"):
            line = line[:-1]
        if line.endswith("\r"):
            line = line[:-1]
        if line == "":
            if dispatch():
                break
            continue
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
    else:
        dispatch()


def parse_sse_envelope(raw_events):
    """Check named SSE events, event/type agreement, and strictly increasing sequence_number."""
    parsed = []
    for ordinal, record in enumerate(raw_events, 1):
        if record.get("done_marker"):
            continue
        name = record.get("event")
        check(isinstance(name, str) and bool(name.strip()), "SSE event #{} has no named `event:` field (got {!r})".format(ordinal, name))
        check(
            "parse_error" not in record,
            "SSE event #{} ({!r}) has invalid JSON data: {}; data={}".format(
                ordinal, name, record.get("parse_error"), record.get("data", "")
            ),
        )
        payload = record.get("payload")
        check(isinstance(payload, dict), "SSE event #{} ({!r}) data must be an object, got {}".format(ordinal, name, brief(payload)))
        check(
            payload.get("type") == name,
            "SSE event #{}: event {!r} != payload.type {!r}".format(ordinal, name, payload.get("type")),
        )
        parsed.append((ordinal, name, payload))
    check(bool(parsed), "no named SSE events were received")
    previous_seq, previous_ordinal = None, None
    for ordinal, name, payload in parsed:
        sequence = payload.get("sequence_number")
        check(is_int(sequence) and sequence >= 0, "SSE event #{} ({}): sequence_number must be a non-negative integer, got {}".format(ordinal, name, brief(sequence)))
        if previous_seq is not None:
            check(
                sequence > previous_seq,
                "sequence_number is not strictly increasing: {} (event #{}) -> {} (event #{} {})".format(
                    previous_seq, previous_ordinal, sequence, ordinal, name
                ),
            )
        previous_seq, previous_ordinal = sequence, ordinal
    return parsed


def sse_response(payload, ordinal, name):
    response = payload.get("response")
    check(isinstance(response, dict), "SSE event #{} ({}): missing object field `response`".format(ordinal, name))
    check(response.get("object") == "response", 'SSE event #{} ({}): response.object expected "response", got {}'.format(ordinal, name, brief(response.get("object"))))
    check(isinstance(response.get("id"), str) and response.get("id"), "SSE event #{} ({}): response.id missing/empty".format(ordinal, name))
    return response


def validate_text_stream(raw_events):
    """Validate the Responses SSE text lifecycle; return (accumulated_text, info)."""
    parsed = parse_sse_envelope(raw_events)
    names = [name for _, name, _ in parsed]
    required = [
        "response.created", "response.in_progress", "response.output_item.added",
        "response.output_item.done", "response.output_text.delta",
        "response.output_text.done", "response.completed",
    ]
    missing = [name for name in required if name not in names]
    check(not missing, "SSE stream missing required event(s): {}; received: {}".format(", ".join(missing), names))

    created, in_progress, added_messages, done_messages = [], [], [], []
    deltas, delta_ordinals, done_texts, text_done_ordinals, completed = [], [], [], [], []
    for ordinal, name, payload in parsed:
        if name == "response.created":
            sse_response(payload, ordinal, name)
            created.append(ordinal)
        elif name == "response.in_progress":
            sse_response(payload, ordinal, name)
            in_progress.append(ordinal)
        elif name == "response.completed":
            sse_response(payload, ordinal, name)
            completed.append((ordinal, payload))
            continue
        if name in ("response.output_item.added", "response.output_item.done"):
            item = payload.get("item")
            check(isinstance(item, dict), "SSE event #{} ({}): missing object field `item`".format(ordinal, name))
            item_type = item.get("type")
            check(isinstance(item_type, str) and item_type, "SSE event #{} ({}): item.type must be non-empty, got {}".format(ordinal, name, brief(item_type)))
            if item_type != "message":
                continue
            if name.endswith(".added"):
                added_messages.append(ordinal)
                if "content" in item:
                    check(isinstance(item["content"], list), "SSE event #{} ({}): added message content must be a list".format(ordinal, name))
            else:
                done_messages.append(ordinal)
        elif name == "response.output_text.delta":
            delta = payload.get("delta")
            check(isinstance(delta, str), "SSE event #{} ({}): delta must be a string, got {}".format(ordinal, name, brief(delta)))
            deltas.append(delta)
            delta_ordinals.append(ordinal)
        elif name == "response.output_text.done":
            text = payload.get("text")
            check(isinstance(text, str), "SSE event #{} ({}): text must be a string, got {}".format(ordinal, name, brief(text)))
            done_texts.append(text)
            text_done_ordinals.append(ordinal)

    check(bool(added_messages), "SSE stream has no response.output_item.added for a message")
    check(bool(done_messages), "SSE stream has no response.output_item.done for a message")
    check(bool(delta_ordinals), "SSE stream has no response.output_text.delta events")
    accumulated = "".join(deltas)
    check(bool(accumulated.strip()), "SSE stream accumulated empty output_text from delta events")
    check(bool(text_done_ordinals), "SSE stream has no response.output_text.done events")
    check(
        "".join(done_texts) == accumulated,
        "response.output_text.done text {!r} != accumulated deltas {!r}".format(brief("".join(done_texts)), brief(accumulated)),
    )

    done_item_text = []
    for ordinal, name, payload in parsed:
        if name == "response.output_item.done" and payload.get("item", {}).get("type") == "message":
            texts = message_texts(payload["item"], "SSE event #{} done message".format(ordinal))
            check(bool(texts), "SSE event #{}: done message has no output_text".format(ordinal))
            done_item_text.extend(texts)
    check(
        "".join(done_item_text) == accumulated,
        "output_item.done message text {!r} != accumulated deltas {!r}".format(brief("".join(done_item_text)), brief(accumulated)),
    )

    check(bool(completed), "SSE stream has no response.completed event (received: {})".format(names))
    completed_ordinal, completed_payload = completed[-1]
    final_text = validate_completed_text(completed_payload.get("response"), "response.completed.response")
    check(
        final_text == accumulated,
        "response.completed output text {!r} != accumulated deltas {!r}".format(brief(final_text), brief(accumulated)),
    )

    check(min(created) < min(in_progress), "event order: response.created must precede response.in_progress")
    check(max(in_progress) < min(delta_ordinals), "event order: response.in_progress must precede the first text delta")
    check(max(created) < min(delta_ordinals), "event order: response.created must precede the first text delta")
    check(min(added_messages) < min(delta_ordinals), "event order: message output_item.added must precede the first text delta")
    check(max(delta_ordinals) < min(text_done_ordinals), "event order: text deltas must precede response.output_text.done")
    check(max(text_done_ordinals) < max(done_messages), "event order: response.output_text.done must precede message output_item.done")
    check(max(done_messages) < completed_ordinal, "event order: message output_item.done must precede response.completed")

    info = {
        "event_count": len(parsed),
        "first_sequence": parsed[0][2]["sequence_number"],
        "last_sequence": parsed[-1][2]["sequence_number"],
    }
    return accumulated, info


def dump_raw_events(raw_events):
    print("  RAW SSE EVENT SEQUENCE ({} event(s)):".format(len(raw_events)))
    if not raw_events:
        print("    <none received>")
        return
    for ordinal, record in enumerate(raw_events, 1):
        print("    #{} event={} data={}".format(ordinal, record.get("event"), record.get("data", "")))


def reasoning_items(response):
    return [item for item in response.get("output", []) if isinstance(item, dict) and item.get("type") == "reasoning"]


def validate_reasoning_items(items, label):
    for index, item in enumerate(items):
        check(isinstance(item, dict), "{}.reasoning[{}] must be an object".format(label, index))
        if item.get("summary") is not None:
            check(isinstance(item["summary"], list), "{}.reasoning[{}].summary must be a list when present".format(label, index))
        if item.get("content") is not None:
            check(isinstance(item["content"], list), "{}.reasoning[{}].content must be a list when present".format(label, index))
        if item.get("encrypted_content") is not None:
            check(isinstance(item["encrypted_content"], str), "{}.reasoning[{}].encrypted_content must be a string or null".format(label, index))


def has_reasoning_text_field(response):
    stack = list(response.get("output", []))
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            if value.get("type") in ("reasoning_text", "reasoning_summary_text"):
                if isinstance(value.get("text"), str) and value["text"].strip():
                    return True
            for key, child in value.items():
                if key in ("reasoning_content", "reasoning_text") and isinstance(child, str) and child.strip():
                    return True
                if isinstance(child, (dict, list)):
                    stack.append(child)
        elif isinstance(value, list):
            stack.extend(value)
    return False


def test_nonstream_text(client, args):
    instructions = "You are a terse test assistant. Reply with exactly READY-9527 and nothing else."
    response = client.post_response({
        "model": client.model,
        "instructions": instructions,
        "input": "Reply now.",
        "store": False,
        "temperature": 0,
    })
    text = validate_completed_text(response, "non-stream response")
    usage = validate_usage(response, "non-stream response")
    check("READY9527" in alnum_upper(text), "expected instruction marker READY-9527 in output, got {!r}".format(brief(text)))
    if "instructions" in response:
        check(response["instructions"] == instructions, "response.instructions echo mismatch: {}".format(brief(response["instructions"])))
    return "object=response status=completed id={} text={!r} tokens={}/{}".format(
        response["id"], brief(text, 80), usage["input_tokens"], usage["output_tokens"]
    )


def test_stream_text(client, args):
    raw_events = []
    try:
        client.stream_response({
            "model": client.model,
            "instructions": "You are a concise assistant. Reply with one short greeting sentence.",
            "input": "Say hello.",
            "stream": True,
            "store": False,
        }, raw_events)
        text, info = validate_text_stream(raw_events)
        return "{} named SSE events; sequence {}..{}; text={!r}".format(
            info["event_count"], info["first_sequence"], info["last_sequence"], brief(text, 80)
        )
    except Exception:
        dump_raw_events(raw_events)
        raise


def test_reasoning(client, args):
    notes = []
    payload = {
        "model": client.model,
        "input": "A farmer has 12 apples and gives away one third. Think briefly, then give the final number.",
        "reasoning": {"effort": "low"},
        "store": False,
    }
    sent_kwargs = not args.no_chat_template_kwargs
    if sent_kwargs:
        payload["chat_template_kwargs"] = {"thinking": True}
    try:
        response = client.post_response(payload)
    except RequestError as exc:
        # chat_template_kwargs is optional; reasoning.effort is not.
        if sent_kwargs and exc.status in (400, 422):
            payload.pop("chat_template_kwargs", None)
            response = client.post_response(payload)
            notes.append("optional chat_template_kwargs rejected (HTTP {}), retried without it".format(exc.status))
        else:
            raise

    text = validate_completed_text(response, "reasoning response")
    items = reasoning_items(response)
    if items:
        validate_reasoning_items(items, "reasoning response")
        notes.append("reasoning output items={}".format(len(items)))
        return "; ".join(notes) + "; text={!r}".format(brief(text, 60))
    if has_reasoning_text_field(response):
        notes.append("non-standard reasoning text field present in output")
        return "; ".join(notes)

    # Some implementations only expose reasoning in SSE, so probe the stream if absent.
    stream_events = []
    try:
        stream_payload = dict(payload, stream=True)
        client.stream_response(stream_payload, stream_events)
        validate_text_stream(stream_events)
        parsed = parse_sse_envelope(stream_events)
        reasoning_events = sorted({name for _, name, _ in parsed if "reasoning" in name.lower()})
        reasoning_item_events = [
            name for _, name, payload in parsed
            if isinstance(payload.get("item"), dict) and payload["item"].get("type") == "reasoning"
        ]
        if reasoning_item_events:
            validate_reasoning_items(
                [p["item"] for _, _, p in parsed if isinstance(p.get("item"), dict) and p["item"].get("type") == "reasoning"],
                "reasoning stream",
            )
        if reasoning_events or reasoning_item_events:
            notes.append("reasoning stream evidence: " + ", ".join(reasoning_events or reasoning_item_events))
            return "; ".join(notes)
    except Exception:
        dump_raw_events(stream_events)
        raise

    notes.append("request accepted and completed text returned; no reasoning item/stream event exposed (tolerated)")
    return "; ".join(notes)


def test_tool_roundtrip(client, args):
    first = client.post_response({
        "model": client.model,
        "input": (
            "Use the get_weather tool to look up the weather in Paris. "
            "You must call the tool before answering; set unit to celsius."
        ),
        "tools": [WEATHER_TOOL],
        "tool_choice": "auto",
        "store": True,
    })
    validate_base(first, "tool request response")
    check(first.get("status") == "completed", 'tool request status expected "completed", got {}'.format(brief(first.get("status"))))
    check(first.get("error") is None, "tool request response.error expected null, got {}".format(brief(first.get("error"))))
    calls = [item for item in first["output"] if isinstance(item, dict) and item.get("type") == "function_call"]
    if not calls:
        if not first["output"]:
            raise CheckFailure("tool request returned a completed response with empty output")
        raise SkipTest(
            "model did not choose a function_call under tool_choice=auto (output types={})".format(
                [item.get("type") if isinstance(item, dict) else type(item).__name__ for item in first["output"]]
            )
        )

    call = calls[0]
    check(isinstance(call.get("id"), str) and bool(call.get("id")), "function_call.id must be non-empty, got {}".format(brief(call.get("id"))))
    check(isinstance(call.get("call_id"), str) and bool(call.get("call_id")), "function_call.call_id must be non-empty, got {}".format(brief(call.get("call_id"))))
    check(call.get("name") == "get_weather", 'function_call.name expected "get_weather", got {}'.format(brief(call.get("name"))))
    raw_arguments = call.get("arguments")
    check(isinstance(raw_arguments, str), "function_call.arguments must be a JSON string, got {}".format(brief(raw_arguments)))
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        raise CheckFailure("function_call.arguments is not valid JSON: {}; raw={!r}".format(exc, brief(raw_arguments)))
    check(isinstance(arguments, dict), "function_call.arguments JSON must be an object, got {}".format(brief(arguments)))
    city = arguments.get("city")
    check(isinstance(city, str) and bool(city.strip()), "function_call.arguments.city must be non-empty, got {}".format(brief(city)))
    properties = WEATHER_TOOL["parameters"]["properties"]
    unexpected = sorted(set(arguments) - set(properties))
    check(not unexpected, "function_call.arguments has keys outside the tool schema: {}".format(unexpected))
    if "unit" in arguments:
        check(arguments["unit"] in properties["unit"]["enum"], "function_call.arguments.unit invalid: {}".format(brief(arguments["unit"])))
    unit = arguments.get("unit", "celsius")
    tool_result = json.dumps({
        "city": city,
        "temperature": "63 F" if unit == "fahrenheit" else "17 C",
        "condition": "clear sky",
    })
    second = client.post_response({
        "model": client.model,
        "previous_response_id": first["id"],
        "input": [{"type": "function_call_output", "call_id": call["call_id"], "output": tool_result}],
        "tools": [WEATHER_TOOL],
        "tool_choice": "auto",
        "store": False,
    })
    second_text = validate_completed_text(second, "tool follow-up response")
    check(second["id"] != first["id"], "tool follow-up reused first response id {}".format(first["id"]))
    check(
        second.get("previous_response_id") == first["id"],
        "tool follow-up previous_response_id expected {!r}, got {}".format(first["id"], brief(second.get("previous_response_id"))),
    )
    return "call id={} call_id={} name=get_weather arguments={} -> message {!r}".format(
        call["id"], call["call_id"], brief(raw_arguments, 100), brief(second_text, 80)
    )


def test_store_chain(client, args):
    codeword = "VIOLET-ORBIT-7319"
    first = client.post_response({
        "model": client.model,
        "instructions": "Remember the codeword the user gives you. Reply briefly.",
        "input": "Please remember this codeword for our next turn: {}. Reply with OK.".format(codeword),
        "store": True,
    })
    first_text = validate_completed_text(first, "stored first response")
    if "store" in first:
        check(first["store"] is True, "stored response.store expected true, got {}".format(brief(first["store"])))
    response_id = first["id"]

    fetched = client.get_response(response_id)
    fetched_text = validate_completed_text(fetched, "GET stored response")
    check(fetched.get("id") == response_id, "GET /responses/{} returned id {}".format(response_id, brief(fetched.get("id"))))
    check(fetched_text == first_text, "GET stored response text {!r} differs from original {!r}".format(brief(fetched_text), brief(first_text)))

    second = client.post_response({
        "model": client.model,
        "input": "What codeword did I ask you to remember in my previous message? Reply with only that codeword.",
        "previous_response_id": response_id,
        "store": False,
    })
    second_text = validate_completed_text(second, "chained response")
    check(second["id"] != response_id, "chained response reused first response id {}".format(response_id))
    check(
        second.get("previous_response_id") == response_id,
        "chained response.previous_response_id expected {!r}, got {}".format(response_id, brief(second.get("previous_response_id"))),
    )
    check(
        alnum_upper(codeword) in alnum_upper(second_text),
        "chained response did not retain prior context; expected {} in {!r}".format(codeword, brief(second_text)),
    )
    return "store=true id={} -> GET matched -> previous_response_id chain retained {!r}".format(response_id, codeword)


def test_unknown_id_404(client, args):
    missing_id = "resp_" + secrets.token_hex(24)
    try:
        result = client.get_response(missing_id)
    except RequestError as exc:
        check(exc.status == 404, "GET /responses/{} expected HTTP 404, got HTTP {} ({})".format(missing_id, exc.status, brief(exc.body, 300)))
        return "GET unknown id {} -> HTTP 404".format(missing_id)
    raise CheckFailure("GET unknown id {} unexpectedly returned HTTP 200: {}".format(missing_id, brief(result, 300)))


def test_image_input(client, args):
    fixture = Path(__file__).resolve().with_name("tiny_red.png")
    if not fixture.is_file():
        raise SkipTest("image fixture missing: {}".format(fixture))
    try:
        from PIL import Image
    except ImportError as exc:
        raise SkipTest("Pillow is not installed: {}".format(exc))
    raw = fixture.read_bytes()
    try:
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
            check(rgb.size == (32, 32), "tiny_red.png expected 32x32, got {}".format(rgb.size))
            red, green, blue = rgb.getpixel((16, 16))
    except CheckFailure:
        raise
    except Exception as exc:
        raise CheckFailure("cannot decode fixture tiny_red.png: {}".format(exc))
    check(red > 200 and green < 60 and blue < 60, "tiny_red.png is not red: center=({}, {}, {})".format(red, green, blue))
    data_url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    try:
        response = client.post_response({
            "model": client.model,
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "What is the main color of this image? Reply with one word."},
                    {"type": "input_image", "image_url": data_url},
                ],
            }],
            "store": False,
        })
    except RequestError as exc:
        if exc.status in (400, 404, 405, 415, 422, 501):
            raise SkipTest("image input was rejected/unsupported: {}".format(exc))
        raise
    text = validate_completed_text(response, "image input response")
    check(re.search(r"\bred\b", text, re.IGNORECASE) is not None, "expected image answer to identify red, got {!r}".format(brief(text)))
    return "tiny_red.png data URL accepted; color answer={!r}".format(brief(text, 80))


def test_background_cancel(client, args):
    unsupported = (400, 404, 405, 409, 422, 501)
    try:
        created = client.post_response({
            "model": client.model,
            "input": "Write a detailed 1500-word essay about the history of clocks. Do not stop early.",
            "background": True,
            "store": True,
            "max_output_tokens": 512,
        })
    except RequestError as exc:
        if exc.status in unsupported:
            raise SkipTest("background mode unavailable/rejected: {}".format(exc))
        raise
    validate_base(created, "background create response")
    response_id, created_status = created["id"], created.get("status")
    if created_status == "completed":
        raise SkipTest("background response completed before cancel could be exercised")
    check(created_status in ("queued", "in_progress"), "background create status expected queued/in_progress, got {!r}".format(created_status))
    try:
        cancelled = client.cancel_response(response_id)
    except RequestError as exc:
        if exc.status in unsupported:
            raise SkipTest("cancel unavailable or raced to completion: {}".format(exc))
        raise
    validate_base(cancelled, "background cancel response")
    check(cancelled.get("id") == response_id, "cancel response id expected {!r}, got {}".format(response_id, brief(cancelled.get("id"))))
    if cancelled.get("status") == "completed":
        raise SkipTest("response completed before cancellation took effect")
    check(cancelled.get("status") == "cancelled", 'cancel response.status expected "cancelled", got {!r}'.format(cancelled.get("status")))
    fetched = client.get_response(response_id)
    validate_base(fetched, "GET cancelled response")
    check(fetched.get("status") == "cancelled", 'GET after cancel status expected "cancelled", got {!r}'.format(fetched.get("status")))
    return "background id={} {} -> cancelled -> GET cancelled".format(response_id, created_status)


TESTS = [
    {"name": "nonstream_text", "optional": False, "func": test_nonstream_text,
     "description": "non-stream text with instructions; message/output_text, completed, usage input/output tokens"},
    {"name": "stream_text", "optional": False, "func": test_stream_text,
     "description": "SSE text: named events, strictly increasing sequence_number, lifecycle, final text match"},
    {"name": "reasoning", "optional": False, "func": test_reasoning,
     "description": "reasoning.effort=low (+ optional thinking kwargs); tolerant reasoning item/stream evidence"},
    {"name": "tool_roundtrip", "optional": False, "func": test_tool_roundtrip,
     "description": "function tool schema -> function_call validation -> function_call_output -> message"},
    {"name": "store_chain", "optional": False, "func": test_store_chain,
     "description": "store=true -> GET /responses/{id} -> previous_response_id short-input context retention"},
    {"name": "unknown_id_404", "optional": False, "func": test_unknown_id_404,
     "description": "GET /responses/{unknown} returns HTTP 404"},
    {"name": "image_input", "optional": True, "func": test_image_input,
     "description": "tiny_red.png via input_image data URL is identified as red"},
    {"name": "background_cancel", "optional": True, "func": test_background_cancel,
     "description": "background=true -> cancel -> cancelled (SKIP if unsupported or too fast)"},
]


def build_parser():
    parser = argparse.ArgumentParser(
        description="Black-box end-to-end tests for a future dsbg10 OpenAI Responses API.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  python responses_e2e.py\n"
               "  python responses_e2e.py --stream-only --timeout 30\n"
               "  python responses_e2e.py --select nonstream_text,tool_roundtrip\n"
               "  python responses_e2e.py --include-optional\n"
               "  python responses_e2e.py --list\n",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="API base URL including /v1 (default: %(default)s)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model name (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=180.0, help="HTTP/socket timeout in seconds per request (default: %(default)s)")
    parser.add_argument("--api-key", default=None, help="optional Bearer token for Authorization (default: none)")
    parser.add_argument("--select", metavar="NAME[,NAME...]", help="comma-separated test names to run")
    parser.add_argument("--stream-only", action="store_true", help="run only SSE stream_text (same as --select stream_text)")
    parser.add_argument("--include-optional", action="store_true", help="also run optional image_input and background_cancel probes")
    parser.add_argument("--no-chat-template-kwargs", action="store_true", help="reasoning test: omit chat_template_kwargs={'thinking': true}")
    parser.add_argument("--list", action="store_true", help="list test names/descriptions and exit")
    return parser


def select_tests(args, parser):
    by_name = {spec["name"]: spec for spec in TESTS}
    if args.stream_only and args.select:
        parser.error("--stream-only and --select cannot be combined")
    if args.stream_only:
        return [by_name["stream_text"]]
    if args.select:
        names = [name.strip() for name in args.select.split(",") if name.strip()]
        unknown = [name for name in names if name not in by_name]
        if not names:
            parser.error("--select requires at least one test name")
        if unknown:
            parser.error("unknown test name(s): {}; valid names: {}".format(", ".join(unknown), ", ".join(by_name)))
        selected = []
        for name in names:
            if by_name[name] not in selected:
                selected.append(by_name[name])
        return selected
    return [spec for spec in TESTS if not spec["optional"] or args.include_optional]


def configure_stdout():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, OSError, ValueError):
                pass


def main(argv=None):
    configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        for spec in TESTS:
            print("{:<20} {:<8} {}".format(spec["name"], "optional" if spec["optional"] else "core", spec["description"]))
        return 0
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if not args.base_url.strip():
        parser.error("--base-url must not be empty")
    selected = select_tests(args, parser)
    client = ResponsesClient(args.base_url, args.model, args.timeout, api_key=args.api_key)
    print("Responses black-box e2e | target={} | model={} | timeout={:g}s".format(client.base_url, client.model, client.timeout))
    passed = failed = skipped = 0
    for spec in selected:
        name, started = spec["name"], time.monotonic()
        try:
            detail = spec["func"](client, args)
            elapsed = time.monotonic() - started
            print("PASS {} ({:.2f}s): {}".format(name, elapsed, detail or spec["description"]))
            passed += 1
        except SkipTest as exc:
            print("SKIP {} ({:.2f}s): {}".format(name, time.monotonic() - started, exc))
            skipped += 1
        except (CheckFailure, RequestError) as exc:
            print("FAIL {} ({:.2f}s): {}".format(name, time.monotonic() - started, exc))
            failed += 1
        except Exception as exc:
            print("FAIL {} ({:.2f}s): unexpected {}: {}".format(name, time.monotonic() - started, type(exc).__name__, exc))
            failed += 1
    print("\nSUMMARY: {} passed, {} failed, {} skipped; exit={}".format(passed, failed, skipped, 0 if failed == 0 else 1))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
