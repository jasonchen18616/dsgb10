#!/usr/bin/env python3
"""Compare greedy generation alone and with a prediction during a long cold prefill.

Use an isolated server with --prediction, copy drafts and the new scheduler enabled.
--rank-log checks that the overlapping decode actually copied across multiple turns.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import threading
import urllib.request as http

from long_weave import archive, require


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:19528/v1')
    ap.add_argument('--rank-log', type=Path)
    ap.add_argument('--seed', type=int, default=407)
    args = ap.parse_args()
    base = args.base.rstrip('/')
    with http.build_opener(http.ProxyHandler({})).open(base + '/models', timeout=5) as r:
        model = json.load(r)['data'][0]['id']
    message = ('Write a complete, idiomatic Python implementation of a robust JSON parser, '
               'with lexer, type hints, detailed errors and a comprehensive test suite. '
               'Only Python code. Include at least 30 tests covering all valid and invalid inputs.')

    def open_chat(content, **kw):
        data = dict(model=model, temperature=0, seed=123, chat_template_kwargs={'thinking': False},
                    messages=[dict(role='user', content=content)], **kw)
        request = http.Request(base + '/chat/completions', json.dumps(data).encode(),
                               {'Content-Type': 'application/json'})
        return http.build_opener(http.ProxyHandler({})).open(request, timeout=120)

    with open_chat(message, max_tokens=1024) as reply:
        ref = json.load(reply)
    expected = ref['choices'][0]['message']['content']
    require(expected and ref['usage']['completion_tokens'] == 1024, 'short reference')
    cold = archive(68000, args.seed, 0)
    fired = threading.Event()

    def active():
        out, count, done = [], 0, False
        with open_chat(message, stream=True, max_tokens=1024, prediction={'type': 'content', 'content': expected},
                       stream_options={'include_usage': True}) as rep:
            for line in rep:
                if not line.startswith(b'data:'):
                    continue
                if line[5:].strip() == b'[DONE]':
                    done = True
                    break
                event = json.loads(line[5:])
                require('error' not in event, 'generation error')
                if event.get('usage'):
                    count = event['usage']['completion_tokens']
                for c in event['choices']:
                    if c['delta'].get('content'):
                        out.append(c['delta']['content'])
                        if len(out) == 12:
                            fired.set()
        require(done and count == 1024, 'incomplete interleaved prediction')
        require(''.join(out) == expected, 'copy resume changed output')

    if args.rank_log:
        offset = args.rank_log.stat().st_size
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(active)
        require(fired.wait(30) and not future.done(), 'missing active generation')
        with open_chat(cold, max_tokens=1) as reply:
            u = json.load(reply)['usage']
            require(u['prompt_tokens_details']['cached_tokens'] == 0, 'expected a cold insertion')
        future.result()
    if args.rank_log:
        with args.rank_log.open('rb') as f:
            f.seek(offset)
            log = f.read().decode(errors='replace')
        records = re.findall(r'resume: slices=(\d+) .*?copy_steps=(\d+) .*?copy_accepted=(\d+)', log)
        require(any(int(n) > 2 and int(s) > 1 and int(a) > 0 for n, s, a in records), 'copy path not exercised')
        print('slices, copy steps, accepted:', records)
    print('PASS: prediction with cold interleave equals 1024-token solo reference')


if __name__ == '__main__':
    main()
