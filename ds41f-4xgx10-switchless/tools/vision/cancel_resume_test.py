#!/usr/bin/env python3
"""Interrupt a live image SSE turn and immediately continue on an idle loopback lab.

    python3 tools/vision/cancel_resume_test.py --api both --tokens 32768

Uses synthetic input only. Requires native vision, 1214 encoding, ordinary 1024-token
snapshots and room for --tokens + 8192 positions. No previous_response_id, client tool,
or model-produced text is needed to recover the earlier input. Check the rank log for
`cancelled` on the interrupted run (there is no terminal usage on a closed stream).
"""
import argparse
import base64
from contextlib import closing
import http.client
import json
from pathlib import Path
import secrets
import struct
import time
from urllib.parse import urlsplit
import zlib


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def card(rgb):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    # Both 96x96 cards expand to the same 184 image token IDs under 1214.
    ihdr = struct.pack('>IIBBBBB', 96, 96, 8, 2, 0, 0, 0)
    pixels = (b'\x00' + bytes(rgb) * 96) * 96
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(pixels))
           + chunk(b'IEND', b''))
    return base64.b64encode(png).decode('ascii')


def message(role, content):
    return {'role': role, 'content': content}


def exercise(args, host, port, headers, api):
    messages = api == 'messages'
    # Distinct near the very start: another run cannot mask loss of the original session.
    prefix = 'Test ' + secrets.token_hex(12) + ' (ignore padding):' + ' pad' * args.tokens + '\n'

    def first(rgb):
        data = card(rgb)
        if messages:
            img = dict(type='image', source=dict(type='base64', media_type='image/png', data=data))
        else:
            img = dict(type='input_image', image_url='data:image/png;base64,' + data)
        kind = 'text' if messages else 'input_text'
        q = 'What color fills this image? Reply with one word only: Red, Blue or Green.'
        return [message('user', [dict(type=kind, text=prefix), img, dict(type=kind, text=q)])]

    def ask(label, history, interrupt=False):
        limit = 4096 if interrupt else 32
        body = dict(model=args.model, stream=True, temperature=0)
        if messages:
            body.update(messages=history, thinking={'type': 'disabled'}, max_tokens=limit)
        else:
            body.update(input=history, store=False, reasoning={'effort': 'none'}, max_output_tokens=limit)
        payload = json.dumps(body).encode()
        text, prompt, cached, first_s = '', None, None, None
        done = False
        start = time.monotonic()
        with closing(http.client.HTTPConnection(host, port, timeout=args.timeout)) as conn:
            conn.request('POST', '/v1/' + api, payload, headers)
            with conn.getresponse() as reply:
                check(reply.status == 200, f'{api} {label}: HTTP {reply.status}')
                check(reply.getheader('Content-Type', '').startswith('text/event-stream'), 'expected SSE')
                for line in reply:
                    if not line.startswith(b'data:'):
                        continue
                    event = json.loads(line[5:])
                    kind = event['type']
                    check(kind not in ('error', 'response.failed', 'response.incomplete'), f'{api} {label}: {kind}')
                    if kind == 'message_start':
                        prompt = event['message']['usage']['input_tokens']
                    elif kind == 'message_delta':
                        u = event['usage']
                        cached = u['cache_read_input_tokens']
                        check(prompt == u['input_tokens'] + cached, 'inconsistent Messages usage')
                    elif kind == 'message_stop':
                        done = True
                    elif kind == 'response.completed':
                        u = event['response']['usage']
                        prompt, cached = u['input_tokens'], u['input_tokens_details']['cached_tokens']
                        done = True
                    elif kind == 'response.output_text.delta' or (
                            kind == 'content_block_delta' and event['delta']['type'] == 'text_delta'):
                        delta = event['delta']['text'] if messages else event['delta']
                        if delta and first_s is None:
                            first_s = time.monotonic() - start
                        text += delta
                        if interrupt and len(text) >= args.chars:
                            break  # close both HTTP response and TCP connection before DONE
        check(first_s is not None, f'{api} {label}: no visible text')
        print(f'{api} {label}: prompt={prompt} cached={cached} first_text_s={first_s:.4f} chars={len(text)}', flush=True)
        if interrupt:
            check(not done and cached is None and len(text) >= args.chars, 'stream ended before interruption')
        else:
            check(done and cached is not None and 0 <= cached < prompt, f'{api} {label}: missing terminal usage')
        return text, prompt, cached

    history = first((255, 0, 0))
    red, n, _ = ask('prime', history)
    check(n >= args.tokens, 'unexpectedly short padding')
    history += [message('assistant', red), message('user', 'Acknowledge this with OK only.')]
    ok, warm_n, warm_hit = ask('normal', history)
    check(warm_hit >= n - 2, 'normal continuation was not hot; check the baseline')
    # The cancelled request adds more than two snapshot intervals. A fallback to the
    # warm control alone is insufficient to pass, even for very long prompts.
    history += [message('assistant', ok), message('user', 'More padding:' + ' pad' * 2304 +
                '\nList every integer from 1 through 2000, separated by commas. Start now, do not abbreviate.')]
    part, cut_n, _ = ask('disconnect', history, interrupt=True)
    if not args.drop_partial:
        history.append(message('assistant', part))
    history.append(message('user', '继续。Stop listing numbers. Reply with only OK.'))
    resumed, resume_n, hit = ask('immediate-resume', history)
    # Responses has no opening prompt count. The added filler alone is 2304 tokens.
    # Dropping the partial answer can merge adjacent user messages, so allow a
    # preceding snapshot and the CED replay tail when the boundary no longer matches.
    minimum = (cut_n or warm_n + 2304) - (1152 if args.drop_partial else 2)
    print(f'{api} resume: uncached={resume_n - hit} minimum_hit={minimum} '
          f'answered_ok={resumed.strip().rstrip(".").lower() == "ok"}', flush=True)
    check(hit >= minimum, 'lost the interrupted prompt prefix')
    if cut_n is not None:
        check(hit <= cut_n, 'reused unconfirmed generated tokens past the prompt')
    blue, changed_n, changed_hit = ask('same-size-replacement', first((0, 0, 255)))
    check(changed_n == n and changed_hit <= n - 184, 'reused the changed image span')
    for expected, actual in [('red', red), ('blue', blue)]:
        check(actual.strip().rstrip('.').lower() == expected, f'visual answer mismatch: expected {expected}')
    print(f'PASS {api}: normal, interrupt, resume and changed image', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:19528/v1')
    ap.add_argument('--api', choices=['messages', 'responses', 'both'], default='messages')
    ap.add_argument('--tokens', type=int, default=32768, help='approximate padding length')
    ap.add_argument('--chars', type=int, default=640, help='visible characters before disconnect')
    ap.add_argument('--drop-partial', action='store_true', help='omit the interrupted assistant message on resume')
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--key-file', type=Path)
    ap.add_argument('--model', default='deepseek-flash')
    args = ap.parse_args()
    url = urlsplit(args.base)
    if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', '::1', 'localhost') or url.username is not None
            or url.path.rstrip('/') not in ('', '/v1') or url.query or url.fragment):
        ap.error('specify a loopback HTTP origin, optionally ending in /v1')
    if not (4096 <= args.tokens <= 1040000 and 32 <= args.chars <= 4096 and args.timeout >= 1):
        ap.error('require 4096..1040000 tokens, 32..4096 chars and positive timeout')
    headers = {'Content-Type': 'application/json'}
    if args.key_file:
        headers['Authorization'] = 'Bearer ' + args.key_file.read_text(encoding='utf-8').strip()
    for api in (['messages', 'responses'] if args.api == 'both' else [args.api]):
        exercise(args, url.hostname, url.port, headers, api)


if __name__ == '__main__':
    main()
