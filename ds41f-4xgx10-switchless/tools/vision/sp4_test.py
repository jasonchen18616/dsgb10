#!/usr/bin/env python3
"""Client-only smoke and timing probes for a loopback native vision service.

    python3 tools/vision/sp4_test.py --iters 5 --mixed

Run on an idle, isolated lab endpoint in each mode. The client cannot tell which
encoder ran: check rank logs for the actual path and cancellation. First text is
measured after building the request, not at the first HTTP header or SSE event.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import http.client
import json
import secrets
import statistics
import struct
import threading
import time
from urllib.parse import urlsplit
import zlib


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def panel(color, width=1568, height=980):
    # 70 x 112 patches -> 24 x 38 aligned positions + 24 newlines + two delimiters.
    # Vary real pixels, not just PNG metadata, to miss both source and pixel caches.
    def chunk(tag, payload):
        return struct.pack('>I', len(payload)) + tag + payload + struct.pack('>I', zlib.crc32(tag + payload))

    rgb = {'red': b'\xff\x00\x00', 'blue': b'\x00\x00\xff'}[color]
    row = b'\x00' + rgb * width
    raw = b'\x00' + secrets.token_bytes(96) + row[97:] + row * (height - 1)
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(raw, 1))
           + chunk(b'IEND', b''))
    return dict(type='image', source=dict(type='base64', media_type='image/png',
                                          data=base64.b64encode(png).decode('ascii')))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:19528/v1')
    ap.add_argument('--iters', default=5, type=int, help='timed distinct images, excluding the first red/blue pair')
    ap.add_argument('--mixed', action='store_true', help='also submit a cold image during ongoing text generation')
    ap.add_argument('--cancel-ms', type=int, default=60, help='close this long stream after message_start + N ms')
    args = ap.parse_args()
    url = urlsplit(args.base)
    if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', '::1') or url.username is not None
            or url.path.rstrip('/') not in ('', '/v1') or url.query or url.fragment):
        ap.error('use a loopback HTTP endpoint with optional /v1 suffix')
    if not 1 <= args.iters <= 100 or not 0 <= args.cancel_ms <= 2000:
        ap.error('require 1..100 iterations and 0..2000 ms cancel delay')

    def client():
        return closing(http.client.HTTPConnection(url.hostname, url.port, timeout=120))

    def get(path):
        with client() as c:
            c.request('GET', path)
            with c.getresponse() as r:
                check(r.status == 200, f'{path}: HTTP {r.status}')
                return r.read()

    model = json.loads(get('/v1/models'))['data'][0]['id']
    tag = secrets.token_hex(12)

    def stream(label, question, image=None, limit=16, expected=None, ready=None, cancel=False):
        content = ([image] if image else []) + [dict(type='text', text=question)]
        payload = json.dumps(dict(model=model, system='Test ' + tag, temperature=0,
                                  thinking={'type': 'disabled'}, max_tokens=limit, stream=True,
                                  messages=[dict(role='user', content=content)])).encode()
        text, arrivals, usage = '', [], None
        started = ended = False
        with client() as c:
            t0 = time.monotonic()
            c.request('POST', '/v1/messages', payload, {'Content-Type': 'application/json'})
            with c.getresponse() as r:
                check(r.status == 200, f'{label}: HTTP {r.status}')
                for line in r:
                    if not line.startswith(b'data:'):
                        continue
                    event = json.loads(line[5:])
                    kind = event['type']
                    check(kind != 'error', f'{label}: error event')
                    if kind == 'message_start':
                        started = True
                        if cancel:
                            time.sleep(args.cancel_ms / 1000)
                            print(f'{label}: closing stream at {(time.monotonic()-t0)*1000:.1f} ms', flush=True)
                            return
                    elif kind == 'content_block_delta' and event['delta']['type'] == 'text_delta':
                        delta = event['delta']['text']
                        if delta:
                            arrivals.append(time.monotonic())
                            text += delta
                            if ready is not None and len(arrivals) == 8:
                                ready.set()
                    elif kind == 'message_delta':
                        usage = event['usage']
                    elif kind == 'message_stop':
                        ended = True
        check(started and ended and not cancel and arrivals and usage, f'{label}: incomplete response')
        if expected:
            check(text.strip().lower().rstrip('.') == expected, f'{label}: expected {expected}, got {text[:60]!r}')
        cached = usage['cache_read_input_tokens']
        prompt = usage['input_tokens'] + cached
        first = 1000 * (arrivals[0] - t0)
        print(f'{label}: first_text_ms={first:.2f} prompt={prompt} cached={cached} output={usage["output_tokens"]}',
              flush=True)
        return first, prompt, cached, arrivals

    def picture(label, image, color):
        return stream(label, 'What color fills the image? Reply with one word: Red or Blue.', image, expected=color)

    red, blue = panel('red'), panel('blue')
    _, n, _, _ = picture('cold-red', red, 'red')
    _, nw, hit, _ = picture('exact-repeat', red, 'red')
    check(nw == n and hit >= n - 2, 'exact re-send failed to reuse image KV')
    _, nb, hit, _ = picture('same-size-change', blue, 'blue')
    check(nb == n and hit <= n - 938, 'changed image reused stale image KV')
    times = []
    for i in range(args.iters):
        color = ('red', 'blue')[i % 2]
        first, size, hit, _ = picture(f'fresh-{i+1}', panel(color), color)
        check(size == n and hit <= n - 938, 'fresh image unexpectedly reused image KV')
        times.append(first)
    print(f'fresh first_text_ms: median={statistics.median(times):.2f} min={min(times):.2f} max={max(times):.2f}',
          flush=True)
    picture('small-image', panel('red', 96, 96), 'red')

    count = 'List the integers from 1 to 2000, separated by commas. No abbreviation or commentary.'
    if args.mixed:
        image = panel('blue')
        ready = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            ongoing = pool.submit(stream, 'resident-text', count, limit=768, ready=ready)
            check(ready.wait(15), 'no active text stream')
            start = time.monotonic()
            picture('during-text', image, 'blue')
            end = time.monotonic()
            _, _, _, ticks = ongoing.result()
        gaps = [1000 * (b - a) for a, b in zip(ticks, ticks[1:]) if a <= end and b >= start]
        check(gaps, 'image did not overlap text deltas')
        print(f'mixed: visible_delta_gaps={len(gaps)} max_gap_ms={max(gaps):.2f} '
              f'text_still_streaming_after_image={ticks[-1] > end}', flush=True)

    stream('cancel-image', count, panel('red'), limit=2048, cancel=True)
    stream('after-cancel-text', 'Reply only with OK.', expected='ok')
    picture('after-cancel-image', panel('blue'), 'blue')
    get('/health')
    print('PASS: single-image replay, replacement, fresh encodes and post-disconnect probes')


if __name__ == '__main__':
    main()
