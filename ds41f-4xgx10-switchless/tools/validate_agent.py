#!/usr/bin/env python3
"""Synthetic black-box streaming checks (Python 3.10+, stdlib only).

    python3 tools/validate_agent.py --out run.json
    python3 tools/validate_agent.py --out mia.json --tests solo,duo,prefill,mixed

Start each build with an empty cache: identical runs intentionally replay prefixes.
Decode TPS = (completion tokens - 1) / first-to-last nonempty content interval.
Gaps are between content events, not individual tokens (nearest-rank percentiles).
Prefill TPS = prompt tokens / TTFT; check cached_tokens (null means unreported).
Only synthetic labels, metrics, checks and output digests are saved, never wire IDs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import threading
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request


GROUPS = {
    'solo': [('solo',)],
    'duo': [('duo.1', 'duo.2')],
    'prefill': [('prefill.32k',), ('prefill.128k',)],
    'mixed': [('mixed.1', 'mixed.2', 'mixed.3', 'mixed.4', 'mixed.20k')],
    'tools': [('tools',)],
}
TARGET = {'prefill.32k': 32000, 'prefill.128k': 128000, 'mixed.20k': 20000}
CODE = ('Write only Python code for a complete thread-safe LRU cache with TTL expiry, '
        'type hints, docstrings, a command line demo and ten detailed unittest cases.')
TEXT = ('Write a 900-word adventure story about a lighthouse keeper who discovers a hidden '
        'library. Include dialogue and vivid descriptions. Begin the story immediately.')
FILE = 'sample.txt'
WORDS = ' '.join(f'word{i:03}' for i in range(1, 121))
TOOL = {'type': 'function', 'name': 'write_file', 'description': 'Save exact text to a file.',
        'parameters': {'type': 'object', 'required': ['file', 'content'], 'additionalProperties': False,
                       'properties': {'file': {'type': 'string'}, 'content': {'type': 'string'}}}}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def request(base, model, case, rep):
    prefix = sha(f'{case}/{rep}')[:16] + ' (ignore this test label)\n'
    body = dict(model=model, stream=True, temperature=0, seed=42, chat_template_kwargs={'thinking': False})
    if case == 'tools':
        path = '/responses'
        body.update(instructions=prefix + 'You must immediately call write_file exactly once. No prose.',
                    input=f'Call write_file now with file="{FILE}" and content exactly the following '
                          f'single line, no trailing newline:\n{WORDS}', tools=[TOOL],
                    tool_choice={'type': 'function', 'name': 'write_file'}, parallel_tool_calls=False,
                    store=False, max_output_tokens=640)
    else:
        path = '/chat/completions'
        prompt = TEXT if case.startswith('mixed.') else CODE
        if case in TARGET:
            # Common single-token words; actual lengths come from the server, not this estimate.
            vocab = 'red blue green white black cat dog fish tree book day night sun rain sky sea'.split()
            prompt = ' '.join(random.Random(42).choices(vocab, k=TARGET[case])) + '\nReply only OK.'
        body.update(messages=[{'role': 'user', 'content': prefix + prompt}],
                    max_tokens=1 if case in TARGET else 320, stream_options={'include_usage': True})
    return Request(base + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})


def check(row, ok, error):
    if not ok and error not in row['errors']:
        row['errors'].append(error)


def failure(exc):
    # The server's body, error message or URL could contain private identifiers.
    return f'HTTP {exc.code}' if isinstance(exc, HTTPError) else type(exc).__name__


def events(http, req, row):
    """Yield elapsed ms and SSE payload (None for the Chat sentinel)."""
    name, data = '', []
    try:
        with http.open(req, timeout=150) as response:
            for line in response:
                line = line.decode().rstrip('\r\n')
                if line.startswith('event:'):
                    name = line[6:].strip()
                elif line.startswith('data:'):
                    data.append(line[5:].lstrip(' '))
                elif not line and data:
                    ms = (perf_counter() - row['_start']) * 1000
                    payload, event = '\n'.join(data), name
                    name, data = '', []
                    if payload == '[DONE]':
                        yield ms, None
                        continue
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError:
                        check(row, False, 'malformed SSE JSON')
                        continue
                    if not isinstance(obj, dict):
                        check(row, False, 'non-object SSE payload')
                        continue
                    check(row, not obj.get('error') and event != 'error', 'stream error')
                    if row['case'] == 'tools':
                        check(row, event and event == obj.get('type'), 'event name mismatch')
                    yield ms, obj
                elif not line or line.startswith((':', 'id:', 'retry:')):
                    continue
                else:
                    check(row, False, 'malformed SSE line')
            check(row, not data and not name, 'truncated SSE frame')
    except Exception as exc:
        check(row, False, failure(exc))
    finally:
        row['total_ms'] = (perf_counter() - row['_start']) * 1000


def usage(row, u, tool=False):
    key = 'input_tokens' if tool else 'prompt_tokens'
    n, m = u.get(key), u.get('output_tokens' if tool else 'completion_tokens')
    cached = (u.get(key + '_details') or {}).get('cached_tokens', u.get('prompt_cache_hit_tokens'))
    if not (type(n) is int and n > 0 and type(m) is int and m > 0):
        check(row, False, 'missing/invalid usage')
        return
    if cached is not None and not (type(cached) is int and 0 <= cached <= n):
        check(row, False, 'invalid cached count')
        cached = None
    row.update(prompt_tokens=n, completion_tokens=m, cached_tokens=cached)


def chat(stream, row, ready):
    times, parts, counts = [], [], {}
    row.update(done=False, finish=None, ttft_ms=None)
    for ms, obj in stream:
        check(row, not row['done'], 'event after [DONE]')
        if obj is None:
            row['done'] = True
            continue
        if obj.get('usage'):
            counts = obj['usage']
        check(row, obj.get('choices') or obj.get('usage'), 'missing choices/usage')
        for choice in obj.get('choices', []):
            delta = choice.get('delta') or {}
            check(row, not delta.get('reasoning_content') and not delta.get('tool_calls'), 'unexpected non-text output')
            text = delta.get('content')
            if text:
                check(row, not row['finish'], 'content after finish')
                if not times:
                    ready.set()
                times.append(ms)
                parts.append(text)
            end = choice.get('finish_reason')
            if end is not None:
                check(row, not row['finish'], 'multiple finish reasons')
                row['finish'] = end if end in ('stop', 'length') else 'unexpected'
    check(row, row['done'], 'missing [DONE]')
    check(row, row['finish'] in ('stop', 'length'), 'missing/invalid finish reason')
    check(row, times, 'no content')
    usage(row, counts)
    row.update(chunks=len(times), sha256=sha(''.join(parts)))
    if not times:
        return
    row.update(ttft_ms=times[0], last_content_ms=times[-1])
    if row['case'] in TARGET:
        target = TARGET[row['case']]
        row['target_tokens'] = target
        if 'prompt_tokens' in row:
            n, cached = row['prompt_tokens'], row['cached_tokens']
            row['prefill_tps'] = n * 1000 / times[0]
            check(row, abs(n - target) <= target * .05, 'off-target prompt length')
            check(row, cached is None or cached == 0, 'not cold')
        return
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    check(row, gaps and times[-1] > times[0], 'no decode interval')
    if gaps and times[-1] > times[0]:
        row.update(max_gap_ms=gaps[-1], p95_gap_ms=gaps[math.ceil(.95 * len(gaps)) - 1],
                   p99_gap_ms=gaps[math.ceil(.99 * len(gaps)) - 1])
        if 'completion_tokens' in row:
            n = row['completion_tokens']
            check(row, n >= 256, 'short decode')
            row['decode_tps'] = (n - 1) * 1000 / (times[-1] - times[0])


def tools(stream, row):
    frames = list(stream)
    by_type = {}
    for seq, (ms, obj) in enumerate(frames):
        if obj is None:
            check(row, False, 'unexpected [DONE]')
            continue
        check(row, obj.get('sequence_number') == seq, 'bad sequence')
        by_type.setdefault(obj.get('type'), []).append((ms, obj))

    def one(kind):
        matches = by_type.get('response.' + kind, [])
        check(row, len(matches) == 1, 'expected one ' + kind)
        return matches[0] if matches else (None, {})

    ends = ('response.completed', 'response.incomplete', 'response.failed', 'response.cancelled')
    terminal = [(t, obj) for t, obj in frames if obj and obj.get('type') in ends]
    t, last = terminal[-1] if terminal else (None, {})
    resp = last.get('response', {})
    row.update(terminal=last.get('type'), terminal_ms=t)
    check(row, len(terminal) == 1 and terminal[-1] == frames[-1], 'missing/invalid terminal')
    check(row, row['terminal'] == ends[0] and resp.get('status') == 'completed' and not resp.get('error'),
          'response not completed')
    usage(row, resp.get('usage') or {}, tool=True)
    created, progress = one('created')[1], one('in_progress')[1]
    added_ms, added = one('output_item.added')
    deltas = by_type.get('response.function_call_arguments.delta', [])
    done_ms, done = one('function_call_arguments.done')
    item_ms, item = one('output_item.done')
    pieces = [obj['delta'] for _, obj in deltas]
    args = ''.join(pieces)
    first = next((ms for ms, obj in deltas if obj['delta']), None)
    row.update(added_ms=added_ms, first_delta_ms=first, arguments_done_ms=done_ms, item_done_ms=item_ms,
               delta_count=len(deltas), argument_bytes=len(args.encode()), sha256=sha(args))
    check(row, first is not None, 'no arguments delta')
    check(row, not deltas or (added and item and done and
          added['sequence_number'] < deltas[0][1]['sequence_number'] <= deltas[-1][1]['sequence_number']
          < done['sequence_number'] < item['sequence_number']), 'bad tool event order')
    start, end = added.get('item', {}), item.get('item', {})
    outputs = resp.get('output') or []
    final = outputs[0] if len(outputs) == 1 else {}
    check(row, all(x.get('type') == 'function_call' and x.get('name') == 'write_file'
                   for x in (start, end, final)), 'expected one write_file call')
    ids_ok = all(isinstance(start.get(k), str) and start[k] and start[k] == end.get(k) == final.get(k)
                 for k in ('id', 'call_id'))
    ids_ok &= bool(resp.get('id')) and all(x.get('response', {}).get('id') == resp['id'] for x in (created, progress))
    ids_ok &= added.get('output_index') == item.get('output_index') == 0 and all(
        obj.get('item_id') == start.get('id') and obj.get('output_index') == 0 for _, obj in deltas + [(done_ms, done)])
    row.update(ids_ok=ids_ok, arguments_match=args == done.get('arguments') == end.get('arguments') == final.get('arguments'))
    check(row, ids_ok, 'inconsistent IDs/index')
    check(row, row['arguments_match'], 'arguments mismatch')
    try:
        params = json.loads(args)
    except json.JSONDecodeError:
        params = None
    row['json_ok'] = isinstance(params, dict)
    check(row, row['json_ok'], 'invalid arguments JSON object')
    if row['json_ok']:
        row.update(file_ok=params.get('file') == FILE, content_ok=params.get('content') == WORDS)
        check(row, row['file_ok'] and row['content_ok'] and len(params) == 2, 'wrong tool payload')


def run_group(base, model, rows):
    ready = [threading.Event() for _ in rows]
    start = threading.Barrier(len(rows))

    def run(row, signal, req):
        row['errors'] = []
        try:
            http = build_opener(ProxyHandler({}))
            start.wait(timeout=10)
            if row['case'] == 'mixed.20k':
                for other in ready[:-1]:
                    other.wait()
            row['_start'] = perf_counter()
            stream = events(http, req, row)
            if row['case'] == 'tools':
                tools(stream, row)
            else:
                chat(stream, row, signal)
        except Exception as exc:
            check(row, False, 'invalid sample: ' + failure(exc))
        finally:
            signal.set()  # a failed decoder must not strand the prefill worker

    requests = [request(base, model, r['case'], r['rep']) for r in rows]
    with ThreadPoolExecutor(len(rows)) as pool:
        list(pool.map(run, rows, ready, requests))
    zero = min((r['_start'] for r in rows if '_start' in r), default=0)
    for r in rows:
        if '_start' in r:
            r['offset_ms'] = (r.pop('_start') - zero) * 1000
    if rows[-1]['case'] == 'mixed.20k':
        pre = rows[-1]
        for r in rows[:-1]:
            if r.get('ttft_ms') and pre.get('ttft_ms'):
                begin = pre['offset_ms'] - r['offset_ms']
                r['overlap_ms'] = max(0, min(pre['ttft_ms'], r['last_content_ms'] - begin))
            check(r, r.get('overlap_ms'), 'no observed prefill overlap')
    if len(rows) == 2 and not any(r['errors'] for r in rows):
        wall = max(r['offset_ms'] + r['total_ms'] for r in rows)
        rows[0]['duo_e2e_tps'] = sum(r['completion_tokens'] for r in rows) * 1000 / wall


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default='http://127.0.0.1:9527/v1')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--repeat', type=int, default=2)
    ap.add_argument('--tests', default=','.join(GROUPS))
    a = ap.parse_args()
    tests = [x.strip() for x in a.tests.split(',')]
    if a.repeat < 1 or len(tests) != len(set(tests)) or set(tests) - GROUPS.keys():
        ap.error('use positive --repeat and distinct tests from ' + ','.join(GROUPS))
    base = a.base.rstrip('/')
    plan = [[dict(case=c, rep=i, errors=['not run']) for c in cases]
            for i in range(1, a.repeat + 1) for test in tests for cases in GROUPS[test]]
    samples = [r for group in plan for r in group]
    report = dict(tests=tests, repeat=a.repeat, expected_samples=len(samples), samples=samples)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report['failed'] = sum(bool(r['errors']) for r in samples)
        a.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    save()
    try:
        with build_opener(ProxyHandler({})).open(base + '/models', timeout=15) as response:
            model = json.load(response)['data'][0]['id']
            if not isinstance(model, str) or not model:
                raise ValueError
    except Exception as exc:
        report['error'] = 'model discovery: ' + failure(exc)
        print(report['error'])
        save()
        return 1
    for group in plan:
        run_group(base, model, group)
        save()
        for row in group:
            print(json.dumps(row), flush=True)
    return int(report['failed'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
