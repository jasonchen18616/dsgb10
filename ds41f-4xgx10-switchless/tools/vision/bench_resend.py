#!/usr/bin/env python3
"""Time Responses SSE to the first text delta, not to HTTP headers or response.created.

Uses synthetic PNGs only. Run on the same client against both builds, with the same
arguments. This sends real requests and warms the image and session caches.
"""
import argparse
import base64
import io
import json
import random
import statistics
import time
import urllib.request

from PIL import Image, ImageDraw


def png(i):
    im = Image.new('RGB', (1280, 720), (230, 238, 250))
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, 1280, 60), fill=(24, 40, 72))
    draw.text((20, 20), 'Test panel %d' % i, fill='white')
    # A deterministic strip gives the transport a nontrivial base64 body.
    size = 1280 * 54 * 3
    data = random.Random(i).getrandbits(8 * size).to_bytes(size, 'little')
    im.paste(Image.frombytes('RGB', (1280, 54), data), (0, 666))
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    return {'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()}


def measure(open_url, url, body):
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    first = None
    usage = None
    text = ''
    response_id = None
    with open_url(req, timeout=300) as reply:
        headers = time.perf_counter() - t0
        for line in reply:
            if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                continue
            event = json.loads(line[5:])
            kind = event.get('type')
            if kind == 'response.output_text.delta' and event.get('delta'):
                if first is None:
                    first = time.perf_counter() - t0
                text += event['delta']
            elif kind in ('response.completed', 'response.incomplete'):
                usage = event['response']['usage']
                response_id = event['response']['id']
            elif kind in ('response.failed', 'error'):
                raise RuntimeError(event)
    if not text or not usage:
        raise RuntimeError('missing text or terminal usage')
    return headers, first, text, usage, response_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='http://127.0.0.1:9527/v1')
    p.add_argument('--images', type=int, default=43)
    p.add_argument('--repeat', type=int, default=5, help='warm samples after first request')
    p.add_argument('--padding', type=int, default=0, help='extra text repetitions before the tool call')
    p.add_argument('--follow-up', action='store_true', help='store the first response, then repeat a short follow-up to its ID')
    args = p.parse_args()
    if not 1 <= args.images <= 100 or args.repeat < 1 or args.padding < 0:
        p.error('use 1..100 images, nonnegative padding and at least one warm sample')
    open_url = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    with open_url(args.base + '/models', timeout=10) as r:
        model = json.load(r)['data'][0]['id']
    items = [
        {'role': 'user', 'content': 'context ' * args.padding + 'Check the panels.'},
        {'type': 'function_call', 'name': 'panels', 'call_id': 'panels1', 'arguments': '{}'},
        {'type': 'function_call_output', 'call_id': 'panels1', 'output': [png(i) for i in range(args.images)]},
        {'role': 'user', 'content': 'Reply with just the word OK.'},
    ]
    req = dict(model=model, input=items, stream=True, store=args.follow_up,
               temperature=0, reasoning={'effort': 'none'}, max_output_tokens=12)
    body = json.dumps(req).encode()
    print(f'images={args.images} bytes={len(body)}', flush=True)
    samples = []
    for i in range(args.repeat + 1):
        headers, first, text, usage, rid = measure(open_url, args.base + '/responses', body)
        cached = usage['input_tokens_details']['cached_tokens']
        print(f'{i}: headers={headers:.3f}s text={first:.3f}s cached={cached}/{usage["input_tokens"]} {text!r}', flush=True)
        if i:
            samples.append(first)
        elif args.follow_up:
            req.update(input='Reply with just the word OK.', previous_response_id=rid, store=False)
            body = json.dumps(req).encode()
            print(f'follow-up bytes={len(body)}', flush=True)
    print(f'repeat median={statistics.median(samples):.3f}s')


if __name__ == '__main__':
    main()
