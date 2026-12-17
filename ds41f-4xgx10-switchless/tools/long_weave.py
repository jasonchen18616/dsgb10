#!/usr/bin/env python3
"""Synthetic long decode + cold history; use an idle, isolated instance, never a busy API.

The driver waits for visible output before inserting the cold request. It measures the
intersection, not full-request decode speed. SSE content fragments need not be individual
tokens; the optional rank log provides the exact generated count between engine markers.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import threading
from time import perf_counter as clock
import urllib.request as http


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def words(n, seed, varied=False):
    if varied:
        # A larger alphabet and varying separators avoid a best-case repeated 3-gram
        # projection workload. With the 1214 tokenizer each number and separator is one id.
        rng = random.Random(seed)
        return ''.join(str(rng.randrange(100, 1000)) + rng.choice((',', ';', ' ', '/', ':', '\n'))
                       for _ in range(n // 2))
    vocab = 'red blue green white black cat dog fish tree book day night sun rain sky sea'.split()
    return ' '.join(random.Random(seed).choices(vocab, k=n))


def archive(n, seed, images, varied=False):
    label = hashlib.sha256(f'cold:{seed}'.encode()).hexdigest()[:20]
    parts = [{'type': 'text', 'text': f'{label}: Archive for retrieval test.\n'}]
    if images:
        from PIL import Image, ImageDraw
        require(n > 578 * images, 'more image rows than target tokens')
        n -= 578 * images
    for i in range(images + 1):
        k = n // (images + 1) + int(i < n % (images + 1))
        parts.append({'type': 'text', 'text': words(k, seed * 100 + i, varied) + '\n'})
        if i < images:
            im = Image.new('RGB', (1280, 720), (35, 60, 97))
            ImageDraw.Draw(im).text((50, 50), f'panel {i}, series {seed}', fill='white')
            buf = io.BytesIO()
            im.save(buf, format='PNG')
            url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
            parts.append({'type': 'image_url', 'image_url': {'url': url}})
    parts.append({'type': 'text', 'text': 'End of archive. Reply with only the word OK.'})
    return parts


def run(args):
    base = args.base.rstrip('/')
    with http.build_opener(http.ProxyHandler({})).open(base + '/models', timeout=10) as r:
        model = json.load(r)['data'][0]['id']
    marker = hashlib.sha256(f'active:{args.seed}'.encode()).hexdigest()[:20]
    prompt = (marker + ': Ignore the word list below and follow the last instruction.\n' +
              words(args.context, 101 + args.seed, args.varied) + '\nEnd of list. Write a full 6000-word original '
              'detective novel in English set in a foggy seaside town. Include many scenes, clues, '
              'dialogue and detailed descriptions, no preamble. Begin chapter one now.')

    def body(content, limit):
        return json.dumps(dict(model=model, messages=[dict(role='user', content=content)],
                               stream=True, max_tokens=limit, temperature=0, seed=42,
                               stream_options={'include_usage': True}, chat_template_kwargs={'thinking': False})).encode()

    cold = body(archive(args.cold, args.seed, args.images, args.varied), 1)
    active = body(prompt, args.output)
    started = threading.Event()

    def stream(data, wake=False):
        opener = http.build_opener(http.ProxyHandler({}))
        req = http.Request(base + '/chat/completions', data, {'Content-Type': 'application/json'})
        parts, times, usage, done = [], [], {}, False
        t0 = clock()
        with opener.open(req, timeout=360) as r:
            for line in r:
                if not line.startswith(b'data:'):
                    continue
                blob = line[5:].strip()
                if blob == b'[DONE]':
                    done = True
                    break
                msg = json.loads(blob)
                require(not msg.get('error'), 'engine error')
                usage = msg.get('usage') or usage
                for c in msg.get('choices', []):
                    text = c['delta'].get('content')
                    if text:
                        parts.append(text)
                        times.append(clock())
                        if wake and len(times) == args.trigger:
                            started.set()
        require(done and times and usage.get('completion_tokens'), 'incomplete stream')
        cached = usage['prompt_tokens_details']['cached_tokens']
        return dict(tokens=usage['prompt_tokens'], cached=cached, output=usage['completion_tokens'],
                    ttft_s=round(times[0]-t0, 4), elapsed_s=round(clock()-t0, 4), events=len(times),
                    sha256=hashlib.sha256(''.join(parts).encode()).hexdigest()), times, t0

    result = dict(seed=args.seed, images=args.images, varied=args.varied)
    result['prime'], _, _ = stream(body(prompt, 1))
    print('resident history',result['prime'],flush=True)
    if args.rank_log:
        offset = args.rank_log.stat().st_size
    with ThreadPoolExecutor(1) as pool:
        bg = pool.submit(stream, active, True)
        require(started.wait(120), 'resident stream failed to start')
        result['cold'], ct, a = stream(cold)
        b = ct[0]
        result['resident'], times, _ = bg.result()
    require(times[0] <= a and times[-1] > b, 'resident ended before the cold first token')
    require(result['cold']['cached'] == 0, 'inserted prompt was not cold; use a fresh seed')
    require(result['prime']['cached'] == 0, 'history prime was not cold; use a fresh seed')
    require(abs(result['prime']['tokens'] - args.context) < args.context * .05, 'wrong resident length')
    require(abs(result['cold']['tokens'] - args.cold) < args.cold * .05, 'wrong cold length')
    require(result['resident']['cached'] >= args.context*.95, 'resident prompt missed KV')
    gaps = sorted(1000*(y-x) for x,y in zip(times, times[1:]) if y >= a and x < b)
    count = sum(a <= t < b for t in times)
    require(gaps and count, 'no visible decode progress')
    result.update(overlap_events=count, events_s=round(count/(b-a),2), max_gap_ms=round(gaps[-1],2),
                  p99_gap_ms=round(gaps[math.ceil(.99*len(gaps))-1],2))
    if args.rank_log:
        with args.rank_log.open('rb') as fp:
            fp.seek(offset)
            log = fp.read().decode(errors='replace')
        line = next((l for l in log.splitlines() if f": prompt {result['cold']['tokens']}, reused 0 (cold)" in l), '')
        require(line, 'missing cold engine summary')
        req = re.search(r'serve: req (\d+) session', line)[1]
        k = 'serve: req ' + req + ' '
        report = log.split(k+'restart:',1)[-1].split(k+'read:',1)
        require(len(report)==2, 'missing interleave markers')
        piece = re.search(r'(\d+) chunks, ([\d.]+) ms between',report[1])
        result.update(chunks=int(piece[1]), interleaved_ms=float(piece[2]))
        engine_s = float(re.search(r'prefill ([\d.]+) ms',line)[1])*.001
        # Baseline per-run logs, or the new per-read counters. Never parse or save raw prompts.
        runs = [int(x) for x in re.findall(r'copy: one request: (\d+) tokens',report[0])]
        summary = re.search(k+r'weave: runs=(\d+) tokens=(\d+) singles=(\d+)',log)
        if summary:
            turns, tokens, singles = map(int,summary.groups())
        elif runs:
            turns, tokens, singles = len(runs), sum(runs), runs.count(1)
        else:
            turns = 0
        if turns:
            result.update(decode_turns=turns, decoded=tokens, single_turns=singles,
                          overlap_tps=round(tokens/engine_s,2))
        if args.images:
            m = re.search(k+r'paged images=\d+ .*?disk=(\d+) vit=(\d+)',log)
            require(m and int(m[1])==0 and int(m[2])==args.images, 'expected cold image encodes')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='http://127.0.0.1:19528/v1')
    p.add_argument('--context', type=int, default=274900)
    p.add_argument('--cold', type=int, default=210930)
    p.add_argument('--images', type=int, default=0)
    p.add_argument('--output', type=int, default=4096)
    p.add_argument('--varied', action='store_true', help='use a high-diversity 1214 token sequence')
    p.add_argument('--trigger', type=int, default=144)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--rank-log', type=Path, help='optional on an otherwise idle local instance')
    p.add_argument('--out', type=Path, required=True)
    options=p.parse_args()
    data=run(options)
    options.out.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data))
