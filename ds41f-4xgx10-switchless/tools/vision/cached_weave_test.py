#!/usr/bin/env python3
"""Measure short-request latency during a long continuation with or without a cached image (#20).

Run on an idle TP4 test server with native vision, CED and weaving enabled.
Compare the same server before and after the change. Use --require-interleave
on the patched build to check the order of the first streamed content.
"""
import argparse
import base64
import concurrent.futures
import json
import statistics
import struct
import time
import urllib.request
import uuid
import zlib


def png_url():
    def block(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    pixels = (b'\0' + bytes([0, 0, 255]) * 384) * 384
    png = b'\x89PNG\r\n\x1a\n' + block(b'IHDR', struct.pack('>IIBBBBB', 384, 384, 8, 2, 0, 0, 0))
    png += block(b'IDAT', zlib.compress(pixels)) + block(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def check_idle(root):
    with urllib.request.urlopen(root + '/metrics', timeout=4) as r:
        m = dict(line.split()[:2] for line in r.read().decode().splitlines() if line.startswith('tensorfold:requests_'))
    if any(float(m['tensorfold:requests_' + k]) for k in ('running', 'waiting')):
        raise RuntimeError('Busy, skip benchmark')


def ask(args, label, history):
    data = dict(model=args.model, temperature=0, reasoning_effort='none', max_tokens=10,
                stream=True, stream_options={'include_usage': True}, messages=history)
    req = urllib.request.Request(args.url + '/v1/chat/completions', json.dumps(data).encode(),
                                 {'Content-Type': 'application/json'})
    start = time.monotonic()
    first, usage, answer, done = None, None, '', False
    with urllib.request.urlopen(req, timeout=30) as reply:
        for line in reply:
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                done = True
                break
            event = json.loads(line[5:])
            if event.get('usage'):
                usage = event['usage']
            for choice in event.get('choices', []):
                content = choice.get('delta', {}).get('content') or ''
                if content and first is None:
                    first = time.monotonic()
                answer += content
    if not done or first is None or not usage:
        raise RuntimeError(f'{label}: incomplete response')
    ttft = first - start
    cached = usage['prompt_tokens_details']['cached_tokens']
    print(label, 'tokens', usage['prompt_tokens'], 'cached', cached, 'TTFT', round(ttft, 3),
          'answer', answer[:12], flush=True)
    return answer, cached, usage['prompt_tokens'] - cached, first, ttft


def run(args, image):
    check_idle(args.url)
    tag = 'image' if image else 'text'
    parts = [dict(type='text', text=uuid.uuid4().hex + '\n')]
    if image:
        parts.append(dict(type='image_url', image_url={'url': png_url()}))
    else:
        parts.append(dict(type='text', text='The card is BLUE.'))
    parts.append(dict(type='text', text='Read this sample text.\n' * 250 + ' Reply only BLUE.'))
    messages = [dict(role='user', content=parts)]
    answer, *_ = ask(args, tag + '-prime', messages)
    assert 'BLUE' in answer.upper()
    messages += [dict(role='assistant', content=answer),
                 dict(role='user', content='Background text for context length testing only.\n' * 4096 +
                      'What color was the card? Reply with just the color.')]
    check_idle(args.url)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        long = pool.submit(ask, args, tag + '-suffix', messages)
        time.sleep(1)
        if long.done():
            long.result()
            raise RuntimeError('No overlap, long request already finished')
        other = [dict(role='user', content=uuid.uuid4().hex + '\nReply only OK.')]
        short, _, _, short_first, short_ttft = ask(args, tag + '-short', other)
        result, cached, fresh, long_first, _ = long.result()
    assert 'OK' in short.upper() and 'BLUE' in result.upper() and cached > 900
    print(tag, 'uncached', fresh, 'short first content before long', short_first < long_first)
    return fresh, short_ttft, short_first < long_first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8888', help='Server root URL')
    parser.add_argument('--model', default='DeepSeek-V4.1-Flash-1214')
    parser.add_argument('--require-interleave', action='store_true')
    args = parser.parse_args()
    args.url = args.url.rstrip('/')
    results = {False: [], True: []}
    for mode in (False, True, True, False, False, True):
        results[mode].append(run(args, mode))
    if len({fresh for rows in results.values() for fresh, _, _ in rows}) != 1:
        raise SystemExit('Unequal uncached suffix lengths, compare only matched runs')
    for image, rows in results.items():
        median = statistics.median(ttft for _, ttft, _ in rows)
        print('image' if image else 'text', 'short median TTFT (s)', round(median, 3))
    if args.require_interleave and not all(early for rows in results.values() for _, _, early in rows):
        raise SystemExit('A short request missed the interleave window, inspect the rank 0 log')


if __name__ == '__main__':
    main()
