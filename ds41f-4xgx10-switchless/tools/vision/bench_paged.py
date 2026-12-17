#!/usr/bin/env python3
"""Exercise paged vision with synthetic Responses tool history (Python 3.8+, Pillow).

Sends real requests and warms the server caches. Use an idle server with enough
context for ~185 tokens per image. First-text time excludes non-text SSE events.
"""
import argparse
import base64
import http.client
import io
import json
import random
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image, PngImagePlugin


COLORS = {'Red': (255, 0, 0), 'Blue': (0, 0, 255), 'Green': (0, 255, 0)}
# vision_preproc: 96x96 -> 546x546 -> 39x39 patches -> 13x13 LLM grid.
IMAGE_TOKENS = 13 * (13 + 1) + 2
QUESTION = 'What color is the LAST screenshot? Reply with one word: Red, Blue or Green.'


def png(color, variant=0, tag=None, panels=False):
    im = Image.new('RGB', (1280, 720) if panels else (96, 96), COLORS[color])
    if panels:
        # Same strip size as bench_resend. This is a large, opt-in upload and GPU stress test.
        size = 1280 * 54 * 3
        seed = 2 * variant + (color == 'Blue') if tag is None else 100000
        data = random.Random(seed).getrandbits(8 * size).to_bytes(size, 'little')
        im.paste(Image.frombytes('RGB', (1280, 54), data), (0, 666))
    if variant:
        # Distinct after decoding too; not just a different PNG compression or tag.
        for bit in range(16):
            im.putpixel((bit, 95), (255, 255, 255) if variant >> bit & 1 else (0, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    if tag is not None:
        # Fixed wire size as well as fixed geometry. A fresh swap tag avoids
        # legitimately matching an older run's already-swapped image SHA.
        info = PngImagePlugin.PngInfo()
        overhead = 12 + len(b'bench\0')  # tEXt chunk framing and keyword
        info.add_text('bench', tag.ljust((235000 if panels else 352) - buf.tell() - overhead))
        buf = io.BytesIO()
        im.save(buf, format='PNG', pnginfo=info)
    url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
    return {'type': 'input_image', 'image_url': url}


def history(count, unique, unmarked=False, panels=False):
    pool = [png(('Red', 'Blue')[i % 2], i // 2, panels=panels) for i in range(unique - 1)]
    images = [pool[i % len(pool)] for i in range(count - 1)]
    if not unmarked:
        # Delimit the target without giving its color. The undelimited alternating pattern is
        # a separate model-retrieval stress test; it can elicit the next pattern color instead.
        images.append({'type': 'input_text', 'text': 'END OF ARCHIVE. The following single screenshot is the target, identify its color:'})
    images.append(png('Green', tag='original', panels=panels))
    return [
        {'role': 'user', 'content': 'Inspect the screenshots in chronological order.'},
        {'type': 'function_call', 'name': 'screenshots', 'call_id': 'shots', 'arguments': '{}'},
        {'type': 'function_call_output', 'call_id': 'shots', 'output': images},
        {'role': 'user', 'content': QUESTION},
    ]


def encode(payload):
    return json.dumps(payload, separators=(',', ':')).encode('utf-8')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None  # do not forward response capabilities


def response_id(response):
    rid = response.get('id')
    if not isinstance(rid, str) or not re.fullmatch(r'resp_[A-Za-z0-9_-]+', rid):
        raise RuntimeError('missing or invalid response ID')
    return rid


def measure(request, label, body, expected):
    print(f'{label}: body_bytes={len(body)}', flush=True)
    start = time.perf_counter()
    first = terminal = None
    text = ''
    with request('/responses', body) as reply:
        headers = time.perf_counter() - start
        for line in reply:
            if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                continue
            event = json.loads(line[5:])
            kind = event.get('type')
            if kind in ('error', 'response.failed', 'response.cancelled') or event.get('error'):
                raise RuntimeError(f'{label}: engine or stream error')
            if terminal is not None:
                raise RuntimeError(f'{label}: event after terminal response')
            if kind == 'response.output_text.delta' and event.get('delta'):
                if first is None:
                    first = time.perf_counter() - start
                text += event['delta']
            elif kind in ('response.completed', 'response.incomplete'):
                terminal = event['response']
                if terminal.get('error') or terminal.get('status') != kind.split('.')[1]:
                    raise RuntimeError(f'{label}: failed or inconsistent terminal response')
    elapsed = time.perf_counter() - start
    if terminal is None or first is None or not text.strip():
        raise RuntimeError(f'{label}: missing terminal response or output text')
    if terminal['status'] == 'incomplete' and terminal['incomplete_details']['reason'] != 'max_output_tokens':
        raise RuntimeError(f'{label}: unexpected incomplete response')
    usage = terminal['usage']
    prompt = usage['input_tokens']
    cached = usage['input_tokens_details']['cached_tokens']
    output = usage['output_tokens']
    if (not all(type(n) is int for n in (prompt, cached, output))
            or not 0 <= cached < prompt or output <= 0):
        raise RuntimeError(f'{label}: invalid terminal usage')
    # IDs are bearer capabilities. Never dump events, error bodies or arbitrary output.
    match = re.fullmatch(r'(Red|Blue|Green)\.?', text.strip(), re.I)
    shown = repr(text) if match else '<unexpected text>'
    print(f'{label}: status={terminal["status"]} headers={headers:.3f}s first_text={first:.3f}s '
          f'elapsed={elapsed:.3f}s input_tokens={prompt} cached_tokens={cached} '
          f'output_tokens={output} output={shown}', flush=True)
    if not match or match[1].lower() != expected.lower():
        raise RuntimeError(f'{label}: expected {expected}')
    return response_id(terminal), prompt, cached


def cancel_test(request, payload, timeout):
    # Only a freshly created, stored background job is cancellable by ID. Bind
    # the GET and cancel to this run, not to a supplied ID or the shared server.
    marker = secrets.token_hex(16)
    items = list(payload['input'])
    items[0] = {'role': 'user', 'content': f'Test {marker}: inspect the screenshots.'}
    items[-1] = {'role': 'user', 'content': 'Count from 1 to 1000, one number per line.'}
    body = encode(dict(payload, input=items, background=True, stream=False,
                       metadata={'bench': marker}))
    print(f'cancel: body_bytes={len(body)}', flush=True)
    start = time.perf_counter()
    with request('/responses', body) as reply:
        job = json.load(reply)
    first = time.perf_counter() - start
    path = '/responses/' + response_id(job)

    def status(suffix='', data=None):
        with request(path + suffix, data) as reply:
            obj = json.load(reply)
        if (obj.get('id') != job['id'] or obj.get('error') or not obj.get('background')
                or obj.get('metadata') != {'bench': marker}):
            raise RuntimeError('cancel: failed or mismatched background response')
        return obj['status']

    if job.get('error') or job.get('status') not in ('queued', 'in_progress'):
        raise RuntimeError('cancel: background create did not return a pending job')
    state = status()
    while state == 'queued' and time.perf_counter() - start < timeout:
        time.sleep(0.1)
        state = status()
    if state not in ('queued', 'in_progress'):
        raise RuntimeError('cancel: test job failed or finished before cancellation')
    if status('/cancel', b'{}') != 'cancelled' or status() != 'cancelled':
        raise RuntimeError('cancel: missing cancelled terminal status on POST or GET')
    if state != 'in_progress':
        raise RuntimeError('cancel: timed out waiting for active job; cancelled queued test')
    print(f'cancel: in_progress -> cancelled first_response={first:.3f}s '
          f'elapsed={time.perf_counter() - start:.3f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='http://127.0.0.1:9527/v1')
    p.add_argument('--images', type=int, default=1000, help='tool screenshots (default 1000)')
    p.add_argument('--unique', type=int, default=3, help='distinct screenshots including the last (default 3)')
    p.add_argument('--repeat', type=int, default=1, help='identical full resends (default 1)')
    p.add_argument('--max-tokens', '--max-output-tokens', type=int, default=12)
    p.add_argument('--timeout', type=int, default=1800, help='socket timeout in seconds (default 1800)')
    p.add_argument('--swap', action='store_true', help='change only the last image and check prefix reuse')
    p.add_argument('--unmarked', action='store_true', help='harder retrieval variant: omit the target delimiter')
    p.add_argument('--panels', action='store_true', help='1280x720 PNGs with noise strips; ~275 MiB / 578k image tokens for 1,000, use on an idle system')
    p.add_argument('--cancel', action='store_true', help='cancel a separate active synthetic background job')
    args = p.parse_args()
    if not 2 <= args.unique <= args.images < 16384:
        p.error('require 2 <= unique <= images < 16384 (reserve one image for follow-up)')
    if min(args.repeat, args.max_tokens, args.timeout) < 1:
        p.error('repeat, max-tokens and timeout must be positive')
    url = urllib.parse.urlsplit(args.base)
    if url.scheme not in ('http', 'https') or not url.hostname or url.username is not None or url.query or url.fragment:
        p.error('base must be an HTTP(S) API URL without credentials, query or fragment')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(path, body=None):
        req = urllib.request.Request(args.base.rstrip('/') + path, data=body,
                                     headers={'Content-Type': 'application/json'})
        return opener.open(req, timeout=args.timeout)

    with request('/models') as reply:
        model = json.load(reply)['data'][0]['id']
    print(f'images={args.images} unique={args.unique} repeat={args.repeat}', flush=True)
    image_tokens = 578 if args.panels else IMAGE_TOKENS
    payload = dict(model=model, input=history(args.images, args.unique, args.unmarked, args.panels), stream=True, store=True,
                   temperature=0, reasoning={'effort': 'none'}, max_output_tokens=args.max_tokens)
    body = encode(payload)
    rid, prompt, initial = measure(request, 'first', body, 'Green')
    if prompt < args.images * image_tokens:
        raise RuntimeError('first: input usage does not cover all images')
    for i in range(args.repeat):
        _, tokens, cached = measure(request, f'resend-{i + 1}', body, 'Green')
        if tokens != prompt or not cached or cached < initial:
            raise RuntimeError('resend: changed prompt length or missing/regressed cache reuse')
    print('cache: first already warm or partial' if initial else 'cache: cold -> warm', flush=True)

    # This strip is outside the pool even at the descriptor limit: the new
    # image needs its own source, not just another reference to the first one.
    extra = [{'role': 'user', 'content': [png('Red', 0xffff), {'type': 'input_text', 'text': QUESTION}]}]
    short = encode(dict(payload, input=extra, previous_response_id=rid, store=False))
    _, extended, _ = measure(request, 'append', short, 'Red')
    if extended < prompt + IMAGE_TOKENS:
        raise RuntimeError('append: usage does not include history and new image')

    if args.swap:
        payload['input'][2]['output'][-1] = png('Blue', tag=secrets.token_hex(16), panels=args.panels)
        swapped = encode(payload)
        if len(swapped) != len(body):
            raise RuntimeError('swap: PNG wire size changed')
        _, tokens, cached = measure(request, 'swap', swapped, 'Blue')
        # Conservative black-box cap: at least the changed image must be
        # recomputed. The trailing question and template also cost tokens.
        cap = prompt - image_tokens
        print(f'swap: cached_tokens={cached} prefix_upper_bound={cap}', flush=True)
        if tokens != prompt or cached > cap:
            raise RuntimeError('swap: changed token count or reused the changed image')
    if args.cancel:
        cancel_test(request, payload, args.timeout)
        measure(request, 'after-cancel', short, 'Red')
    print('PASS', flush=True)


if __name__ == '__main__':
    try:
        main()
    except urllib.error.HTTPError as exc:
        sys.exit(f'FAIL: HTTP {exc.code}')
    except RuntimeError as exc:
        sys.exit(f'FAIL: {exc}')
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        sys.exit(f'FAIL: transport or malformed response ({type(exc).__name__})')
