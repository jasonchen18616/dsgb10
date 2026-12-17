#!/usr/bin/env python3
"""Live, synthetic regression checks. Run on an idle lab server, never on a busy endpoint.

Requires Pillow, a paged engine and an empty session table for the first run. --out writes
only hashes of generated text, timings, top-1 scores and counts; no conversation handles.
"""
import argparse
import base64
import concurrent.futures as cf
import hashlib
import io
import json
import math
import time
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

from PIL import Image, ImageDraw
from bench_paged import NoRedirect, png, history, QUESTION


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def jpeg(orientation):
    # Red left, blue right. After rotating clockwise the upper half is red, after a
    # half turn the left half is blue. EXIF swaps must invalidate *both* caches.
    im = Image.new('RGB', (512, 256), 'red')
    ImageDraw.Draw(im).rectangle((256, 0, 511, 255), fill='blue')
    exif = Image.Exif()
    exif[274] = orientation
    data = io.BytesIO()
    im.save(data, format='JPEG', exif=exif)
    return dict(type='image_url', image_url=dict(url='data:image/jpeg;base64,' +
                                                 base64.b64encode(data.getvalue()).decode()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:19527/v1')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--compare', type=Path)
    ap.add_argument('--baseline', action='store_true', help='old server; skip EXIF and interleave probes')
    args = ap.parse_args()
    base = args.base.rstrip('/')
    client = build_opener(ProxyHandler({}), NoRedirect())
    with client.open(base + '/models', timeout=10) as rep:
        model = json.load(rep)['data'][0]['id']
    results = {}

    def post(path, **kwargs):
        payload = dict(model=model, temperature=0, seed=2026, stream=False, **kwargs)
        t0 = time.monotonic()
        request = Request(base + path, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
        with client.open(request, timeout=180) as r:
            obj = json.load(r)
        require(not obj.get('error'), 'error response')
        return obj, time.monotonic() - t0

    def record(label, text, elapsed, prompt, cached, lp=None):
        require(bool(text) and 0 <= cached < prompt, label + ': empty or invalid usage')
        results[label] = dict(hash=hashlib.sha256(text.encode()).hexdigest(), prompt=prompt,
                              cached=cached, elapsed=round(elapsed, 3), first_logprob=lp)
        print(label, prompt, cached, round(elapsed, 3), flush=True)

    def chat(label, parts, limit=20, **extra):
        data, elapsed = post('/chat/completions', messages=[dict(role='user', content=parts)],
                             max_tokens=limit, logprobs=True, top_logprobs=3, reasoning_effort='none', **extra)
        c = data['choices'][0]
        text = c['message']['content']
        values = [r['logprob'] for r in c['logprobs']['content']]
        require(values and all(math.isfinite(y) and y <= 1e-5 for y in values), label + ': invalid logprobs')
        usage = data['usage']
        record(label, text, elapsed, usage['prompt_tokens'], usage['prompt_tokens_details']['cached_tokens'], values[0])
        return text.strip().lower().rstrip('.')

    # Exercise both a full buffer and a partial band with actual content (not just a constant first token).
    for n in (260, 2071, 4095, 12512, 24770):
        prompt = f'Experiment {n}: ' + (' red blue green ' * (n // 3)) + '\nWrite a short Python function to reverse bytes.'
        chat(f'code-{n}', prompt, 64)
    for i, color in enumerate(('Red', 'Green', 'Blue')):
        image = png(color, 44 + i)
        desc = [dict(type='text', text='Identify the picture. ' * 180),
                dict(type='image_url', image_url=dict(url=image['image_url'])),
                dict(type='text', text=QUESTION)]
        answer = chat(f'color-{color}', desc, 8)
        require(answer == color.lower(), 'image not recognized: ' + color)

    def save():
        args.out.write_text(json.dumps(results, sort_keys=True, indent=2) + '\n', encoding='utf-8')

    save()
    if args.compare:
        reference = json.loads(args.compare.read_text())
        require(reference.keys() == results.keys(), 'incomplete reference')
        delta = max(abs(results[k]['first_logprob'] - v['first_logprob']) for k, v in reference.items())
        print('first-token max abs logprob drift:', delta)
        diff = [k for k in reference if results[k]['hash'] != reference[k]['hash']]
        require(not diff, 'greedy output changed: ' + str(diff))
        require(delta < 1e-5, 'unexpected first-token score drift on cold reference')
    if args.baseline:
        return

    # Exactly 512 prompt tokens. Reusing a raw pair carry at an odd restart could use a stale
    # projection when the local-pair optimization is on. A cold probe calibrates template size.
    # Use a different color so the calibration prefix cannot itself turn the 512-row
    # prefill into an unaligned warm suffix (in which case restarting at 511 is safe).
    probe = 'Alignment probe:\n' + ' red' * 32 + '\nWhich color?'
    chat('calibrate', probe, 1)
    count = 32 + 512 - results['calibrate']['prompt']
    prompt = 'Alignment probe:\n' + ' green' * count + '\nWhich color?'
    cold, warm = chat('even', prompt, 1), chat('odd-restart', prompt, 1)
    require(cold == warm and results['even']['prompt'] == 512 and results['even']['cached'] == 0 and
            results['odd-restart']['cached'] == 511, 'odd pair restart did not reuse the complete safe prefix')
    for i, side, color in [(1, 'left', 'red'), (3, 'left', 'blue'), (6, 'top', 'red'), (8, 'top', 'blue')]:
        parts = [dict(type='text', text='Orientation test. ' * 120), jpeg(i),
                 dict(type='text', text=f'What color is the {side} half? One word, red or blue.')]
        require(chat('exif-' + str(i), parts, 8) == color, 'EXIF wrong: ' + str(i))
        require(chat('exif-warm-' + str(i), parts, 8) == color, 'warm EXIF wrong')
        require(results['exif-warm-' + str(i)]['cached'] >= results['exif-' + str(i)]['prompt'] - 2,
                'equal EXIF resend lost image KV')

    def pictures(index, color):
        items = history(76, 76)
        items[0]['content'] = f'Job {index}: Read the following archive.'
        pictures = items[2]['output']
        for j in range(75):
            pictures[j] = png('Blue' if j % 2 else 'Red', 4096 * index + j + 1)
        pictures[-1] = png(color, 4096 * index + 76)
        data, dt = post('/responses', input=items, max_output_tokens=10, store=False,
                        reasoning=dict(effort='none'))
        words = ''.join(p['text'] for it in data['output'] if it['type'] == 'message'
                        for p in it['content'] if p['type'] == 'output_text')
        u = data['usage']
        record('overlap-' + color, words, dt, u['input_tokens'], u['input_tokens_details']['cached_tokens'])
        require(words.lower().strip().rstrip('.') == color.lower(), 'concurrent image crossed requests: ' + color)
        return time.monotonic()

    with cf.ThreadPoolExecutor(3) as pool:
        bg = [pool.submit(pictures, i, c) for i, c in enumerate(('Red', 'Blue', 'Green'), 1)]
        time.sleep(.45)
        require(not any(x.done() for x in bg), 'no overlap')
        require('paris' in chat('short', 'France capital? One word only.', 10), 'short text wrong')
        done = time.monotonic()
        ends = [f.result() for f in bg]
        require(done < min(ends), 'short text did not interleave')
    save()
    print('PASS: restart, EXIF, concurrent paging and short request precedence')


if __name__ == '__main__':
    main()
