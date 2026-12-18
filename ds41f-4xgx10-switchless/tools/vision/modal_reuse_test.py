#!/usr/bin/env python3
"""Live text -> new images KV regression. Use a fresh isolated dsfront and engine with
empty caches, native vision, default 1024-token snapshots and room for --tokens plus 2048.
--deep-decoy adds a ~608K image history with a shared ~130K text prefix (needs a 1M slot).
Run --baseline --out old.json first, then --compare old.json on the patched server.
"""
import argparse
import base64
import hashlib
import http.client
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image


ROWS = 13 * 14 + 2  # 96x96 -> 546x546; see bench_paged.py
QUESTION = dict(type='input_text', text='What color is the LAST screenshot? Reply with one word: Red, Blue or Green.')


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def card(rgb, variant, size=(96, 96)):
    image = Image.new('RGB', size, rgb)
    # Unique even after decoding; a metadata-only nonce could still hit the patches cache.
    strip = hashlib.sha256(variant).digest()[:24]
    image.paste(Image.frombytes('RGB', (8, 1), strip), (0, size[1] - 1))
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    return dict(type='input_image', image_url='data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def user(content):
    return dict(role='user', content=content)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:19528/v1')
    ap.add_argument('--tokens', type=int, default=180000, help='first text prompt tokens including template')
    ap.add_argument('--panels', action='store_true', help='use two synthetic panels totaling 646 rows and 5348 patches')
    ap.add_argument('--deep-decoy', action='store_true', help='seed a long, unrelated image session before the hot text')
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--compare', type=Path)
    ap.add_argument('--baseline', action='store_true', help='measure without requiring text -> image reuse')
    args = ap.parse_args()
    base = args.base.rstrip('/')
    url = urllib.parse.urlsplit(base)
    if (url.scheme not in ('http', 'https') or not url.hostname or url.username is not None
            or url.query or url.fragment or not url.path.endswith('/v1')):
        ap.error('use an HTTP(S) API base ending in /v1 without credentials, query or fragment')
    if args.tokens < 2048 or args.timeout < 1:
        ap.error('require at least 2048 tokens and a positive timeout')
    reference = json.loads(args.compare.read_text(encoding='utf-8')) if args.compare else None
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with client.open(base[:-3] + '/metrics', timeout=10) as rep:
        gauges = dict(line.split()[:2] for line in rep.read().decode().splitlines()
                      if line.startswith('tensorfold:requests_'))
    check(all(float(gauges['tensorfold:requests_' + k]) == 0 for k in ('running', 'waiting')), 'server busy')
    with client.open(base + '/models', timeout=10) as rep:
        model = json.load(rep)['data'][0]['id']
    results = {}

    def ask(label, items, expected):
        payload = dict(model=model, temperature=0, seed=2026, stream=True, store=False,
                       reasoning=dict(effort='none'), max_output_tokens=12, input=items)
        req = urllib.request.Request(base + '/responses', json.dumps(payload).encode(),
                                     {'Content-Type': 'application/json'})
        first = terminal = None
        text = ''
        start = time.monotonic()
        with client.open(req, timeout=args.timeout) as reply:
            for line in reply:
                if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                    continue
                event = json.loads(line[5:])
                kind = event['type']
                check(terminal is None and not event.get('error') and kind not in
                      ('error', 'response.failed', 'response.incomplete', 'response.cancelled'), label + ': stream failed')
                if kind == 'response.output_text.delta' and event.get('delta'):
                    if first is None:
                        first = time.monotonic() - start
                    text += event['delta']
                elif kind == 'response.completed':
                    terminal = event['response']
        elapsed = time.monotonic() - start
        check(first is not None and terminal and terminal['status'] == 'completed' and not terminal.get('error'),
              label + ': missing output or completion')
        usage = terminal['usage']
        n, cached, out = usage['input_tokens'], usage['input_tokens_details']['cached_tokens'], usage['output_tokens']
        check(all(type(x) is int for x in (n, cached, out)) and 0 <= cached < n and out > 0,
              label + ': invalid usage')
        check(re.fullmatch(expected + r'\.?', text.strip(), re.I), label + ': expected only ' + expected)
        results[label] = dict(prompt=n, cached=cached, fresh=n-cached, output_tokens=out,
                              first_text_s=round(first, 4), elapsed_s=round(elapsed, 4),
                              hash=hashlib.sha256(text.encode()).hexdigest())
        print(f'{label}: cached={cached}/{n} fresh={n-cached} first_text={first:.3f}s elapsed={elapsed:.3f}s', flush=True)
        return text

    # Calibrate template overhead without creating any matching session. The count route
    # uses the same tokenizer and chat template, without submitting to the engine.
    prefix = ('Panels' if args.panels else 'Archive') + ' for the text to image cache regression.\nSample words:'

    def archive(count):
        return prefix + ' page' * count + '\nEnd of sample. Reply with just the word OK.'

    probe = dict(model=model, messages=[user(archive(32))], thinking={'type': 'disabled'}, max_tokens=12)
    req = urllib.request.Request(base + '/messages/count_tokens', json.dumps(probe).encode(),
                                 {'Content-Type': 'application/json'})
    with client.open(req, timeout=10) as rep:
        count = args.tokens + 32 - json.load(rep)['input_tokens']
    if args.deep_decoy and args.tokens < 160000:
        ap.error('--deep-decoy requires --tokens >= 160000')
    decoy_text = prefix + ' page' * 256
    if args.deep_decoy:
        decoy_text = prefix + ' page' * 129677 + ' file' * 478200
    decoy = [dict(type='input_text', text=decoy_text), card((0, 0, 255), b'decoy'), QUESTION]
    ask('decoy', [user(decoy)], 'Blue')
    initial = [user(archive(count))]
    answer = ask('prime', initial, 'OK')
    check(results['prime']['prompt'] == args.tokens, 'unexpected text prompt length')
    check(ask('hot', initial, 'OK') == answer, 'text replay changed')
    history = initial + [dict(role='assistant', content=answer)]  # preserve even whitespace
    size1, size2 = ((784, 644), (924, 588)) if args.panels else ((96, 96), (96, 96))
    first_rows, last_rows = (322, 324) if args.panels else (ROWS, ROWS)
    lead = [dict(type='input_text', text=' note' * 360)] if args.panels else []
    red = card((255, 0, 0), b'first', size1)
    green = card((0, 255, 0), b'second', size2)
    blue = card((0, 0, 255), b'replacement', size2)
    pair = history + [user(lead + [red, green, QUESTION])]
    original = ask('append', pair, 'Green')
    check(ask('repeat', pair, 'Green') == original, 'image replay changed')
    ask('swap', history + [user(lead + [red, blue, QUESTION])], 'Blue')
    ask('remove', history + [user(lead + [red, QUESTION])], 'Red')
    # The text parent should still be usable after the image forks.
    branch = history + [user('Reply with just the word Done.')]
    done = ask('text', branch, 'Done')
    check(ask('text-repeat', branch, 'Done') == done, 'text continuation replay changed')

    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    pair_n = results['append']['prompt']
    single_n = results['remove']['prompt']
    check(pair_n >= single_n + last_rows and single_n >= args.tokens + first_rows and results['swap']['prompt'] == pair_n,
          'unexpected expanded image lengths')
    check(results['append']['cached'] <= pair_n - first_rows - last_rows, 'reused new image rows')
    check(results['swap']['cached'] <= pair_n - last_rows, 'reused changed image rows')
    # Actual KV restart may trail the LCP by a snapshot interval plus CED replay slack.
    floor = args.tokens - 1024 - 128
    if args.deep_decoy:
        check(results['decoy']['prompt'] > 600000, 'expected a long decoy')
    else:
        check(results['decoy']['prompt'] < floor, 'decoy too long for this test')
    for old, new in [('prime', 'hot'), ('append', 'repeat'), ('text', 'text-repeat')]:
        check(results[old]['prompt'] == results[new]['prompt'] and results[new]['fresh'] <= 1024 + 128,
              new + ': expected hot replay')
    for label in (['swap', 'remove'] if args.baseline else ['append', 'swap', 'remove', 'text']):
        check(results[label]['cached'] >= floor, label + ': lost long prefix')
    if reference is not None:
        check(reference.keys() == results.keys(), 'incomplete comparison')
        for label, row in results.items():
            old = reference[label]
            check(row['prompt'] == old['prompt'] and row['hash'] == old['hash'], label + ': length or greedy output changed')
            print(f"{label}: cached_delta={row['cached'] - old['cached']:+d} "
                  f"first_text_delta={row['first_text_s'] - old['first_text_s']:+.4f}s")
    print('PASS (baseline)' if args.baseline else 'PASS')


if __name__ == '__main__':
    try:
        main()
    except urllib.error.HTTPError as exc:
        sys.exit(f'FAIL: HTTP {exc.code}')
    except RuntimeError as exc:
        sys.exit(f'FAIL: {exc}')
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        sys.exit(f'FAIL: transport, file or malformed data ({type(exc).__name__})')
