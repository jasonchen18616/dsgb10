#!/usr/bin/env python3
"""The prefill interleave (docs/batching.md; serve.h weave_ms) through rank 0's socket: prompt reads
of more than one chunk that overlap other reads and requests decoding. Each request must give what it gives
alone, bit for bit (tokens and log-probabilities; greedy and seeded sampling); a short request that comes
during a long read gets its first token in about its own read's time, and requests decoding keep decoding.
Then what touches a session whose read is in progress: a cancel (and the session used again), a fork of it,
a second request for it, a RELEASE; reads whose length leaves every kind of last chunk; many reads at once.

  python3 engine/server/tests/weave_test.py --socket S --tokens tokens.npy [--refs FILE] [--alone-only]

--refs FILE: the requests' runs alone are written there, or, when the file exists, compared with it (a run
of another build: with --alone-only on a build without the interleave, then the checks on one with it).
The tokens: any sequence of at least 1,000,000 ids of real text.
"""
import argparse
import json
import os
import select
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slice_test as st  # noqa: E402
from slice_test import Mux, check, ttft  # noqa: E402
from serve_test import load_npy_i32  # noqa: E402

S0 = 0x7765617600000000  # 'weav'
sid = [0]


def fresh():
    sid[0] += 1
    return S0 + sid[0]


def kw(d):
    return {k: v for k, v in d.items() if k != 'prompt'}


def one(e):
    n = [0]

    def u():
        n[0] += 1
        return n[0] > 1
    e.pump(u)


def nap(e, sec):
    """sec seconds, taking the frames that come."""
    t_end = time.time() + sec
    while time.time() < t_end:
        if e.buf or select.select([e.s], [], [], max(0.0, t_end - time.time()))[0]:
            one(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--refs')
    ap.add_argument('--alone-only', action='store_true')
    ap.add_argument('--strict', action='store_true', help='decoded tokens must equal the run alone too')
    ap.add_argument('--only', default='', help='comma list of parts to run (2..11); default all')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    assert len(T) >= 1000000, len(T)
    e = Mux(a.socket)
    print('engine: %s, context %d' % (e.name, e.max_ctx))
    only = set(a.only.split(',')) - {''}

    def on(part):
        return not only or str(part) in only

    C = {}  # the requests, by name
    C['DEC'] = dict(prompt=T[320000:321000], max_new=900, n_top=0)
    C['BIG'] = dict(prompt=T[0:120000], max_new=48, n_top=0)
    C['MED'] = dict(prompt=T[200000:230000], max_new=48, n_top=0, temp=0.7, seed=5)
    C['SMALL'] = dict(prompt=T[300000:300600], max_new=200, n_top=0)
    C['S2'] = dict(prompt=T[310000:313000], max_new=120, n_top=0, temp=0.8, seed=9)
    C['B1'] = dict(prompt=T[400000:470000], max_new=40, n_top=0)
    C['B2'] = dict(prompt=T[500000:530000], max_new=40, n_top=0, temp=0.6, seed=3)
    C['S3'] = dict(prompt=T[540000:540400], max_new=60, n_top=0)
    C['CAN'] = dict(prompt=T[700000:790000], max_new=40, n_top=0)
    C['F'] = dict(prompt=T[800000:880000], max_new=40, n_top=0)
    C['G'] = dict(prompt=T[800000:810000] + T[900000:900500], max_new=40, n_top=0)
    C['H1'] = dict(prompt=T[100000:160000], max_new=24, n_top=0)
    C['H2'] = dict(prompt=T[100000:160000] + T[910000:910200], max_new=40, n_top=0)
    C['R1'] = dict(prompt=T[150000:200000], max_new=40, n_top=0)
    TAILS = (0, 1, 8, 9, 127, 128, 129, 2047)
    for r in TAILS:  # reads of whole chunks + r rows: every kind of last chunk (--prefill-rows 8192, or 2048)
        C['T%d' % r] = dict(prompt=T[600000 + 20000 * TAILS.index(r):][:12288 + r], max_new=24, n_top=0)
        C['U%d' % r] = dict(prompt=T[610000 + 20000 * TAILS.index(r):][:8192 + r], max_new=24, n_top=0)
    for i in range(6):
        C['M%d' % i] = dict(prompt=T[930000 - 15000 * i:][:20000 + 1000 * i], max_new=64, n_top=0,
                            **({'temp': 0.7, 'seed': 11 + i} if i % 2 else {}))
    for i in range(3):
        C['D%d' % i] = dict(prompt=T[330000 + 3000 * i:][:1500], max_new=500, n_top=0)
    for i in range(12):
        C['K%d' % i] = dict(prompt=T[340000 + 1000 * i:][:600], max_new=4, n_top=0)

    old = json.load(open(a.refs)) if a.refs and os.path.exists(a.refs) else None
    ref = {}

    def alone(name):
        if name in ref:
            return ref[name]
        r = e.start(name, fresh(), C[name]['prompt'], keep=False, **kw(C[name]))
        e.pump(lambda: e.finished(r))
        rec = e.recs[r]
        d = rec['done']
        print('  %-5s alone: prompt %6d, %3d tokens, %s; first token after %.3f s' % (
            name, d['prompt'], d['completion'], d['reason'], ttft(rec)))
        sys.stdout.flush()
        ref[name] = rec
        if old is not None and name in old:
            check(rec['ids'] == old[name]['ids'] and rec['lp'] == old[name]['lp'],
                  '%s alone equals the run in %s' % (name, a.refs))
        return rec

    def go(name, session=None, **over):
        k = kw(C[name])
        k.update(over)
        return e.start(name, session or fresh(), C[name]['prompt'], **k)

    def report(*rids, t0=None):
        for r in rids:
            rec, d = e.recs[r], e.recs[r]['done']
            print('  %-5s first token after %7.3f s (queue %.1f ms, prefill %.1f ms), cached %d, %d tokens, %s%s' % (
                rec['name'], ttft(rec), d['queue_us'] / 1e3, d['prefill_us'] / 1e3, d['cached'], d['completion'],
                d['reason'], '' if t0 is None else ', done %.2f s in' % (d['t'] - t0)))
        sys.stdout.flush()

    def gap(rec, t_a, t_b):
        """the longest wait between rec's tokens inside [t_a, t_b]"""
        ts = [t_a] + [t for t in rec['t_tok'] if t_a <= t <= t_b] + [min(t_b, rec['done']['t'])]
        return max(b - a for a, b in zip(ts, ts[1:]))

    def same(name, rec, r0):
        """The read's result (the first token and its log-probability) must be the run alone's, always. The
        tokens decoded after it too, with --strict (a server whose batched steps are exact: the recipe's
        production settings trade that away, DSGB10_WIDE and others, with or without the interleave)."""
        check(rec['ids'][:1] == r0['ids'][:1] and rec['lp'][:1] == r0['lp'][:1] and len(rec['ids']) > 0,
              '%s: its first token and log-probability equal its run alone' % name)
        check(len(rec['ids']) == len(r0['ids']) and rec['done']['reason'] == r0['done']['reason'],
              '%s: as many tokens as alone (%d, %s)' % (name, len(rec['ids']), rec['done']['reason']))
        eq = rec['ids'] == r0['ids'] and rec['lp'] == r0['lp']
        if a.strict:
            st.same(name, rec, r0)
        elif not eq:
            d = next((i for i, (x, y) in enumerate(zip(rec['ids'], r0['ids'])) if x != y), None)
            print('  note: %s decoded differently from its run alone (first token difference at %s of %d)' % (
                name, d, len(rec['ids'])))

    print('1. each alone, in a fresh session')
    names = list(C) if a.alone_only else []
    for n in names:
        alone(n)
    if a.alone_only:
        if a.refs and old is None:
            json.dump({n: {'ids': list(r['ids']), 'lp': list(r['lp']), 'ttft': ttft(r)} for n, r in ref.items()},
                      open(a.refs, 'w'))
            print('written: %s' % a.refs)
        print('weave_test: %s' % ('FAILED (%d)' % st.fails if st.fails else 'alone runs done'))
        return 1 if st.fails else 0

    if on(2):
        print('2. a long read (BIG) during a decode (DEC); SMALL, MED and S2 come during the read')
        for n in ('DEC', 'BIG', 'MED', 'SMALL', 'S2'):
            alone(n)
        rd = go('DEC')
        e.pump(lambda: e.ntok(rd) >= 20)
        rb = go('BIG')
        t_big = time.time()
        nap(e, 1.0)
        rs = go('SMALL')
        e.pump(lambda: e.ntok(rs) >= 1)
        rm = go('MED')
        nap(e, 0.5)
        r2 = go('S2')
        e.pump(lambda: e.finished(rd, rb, rs, rm, r2))
        report(rd, rb, rs, rm, r2, t0=t_big)
        for r in (rd, rb, rs, rm, r2):
            same(e.recs[r]['name'], e.recs[r], ref[e.recs[r]['name']])
        big, small, dec = e.recs[rb], e.recs[rs], e.recs[rd]
        check(ttft(small) < 2.5, 'SMALL had its first token %.2f s after its submit (BIG alone reads %.1f s)' % (
            ttft(small), ttft(ref['BIG'])))
        check(small['t_tok'][0] < big['t_tok'][0], 'SMALL had its first token before BIG')
        check(e.recs[rm]['t_tok'][0] < big['t_tok'][0], 'MED (30k) had its first token before BIG (120k)')
        g = gap(dec, t_big, big['t_tok'][0])
        check(g < 2.0, 'DEC kept decoding during BIG\'s read: longest wait between its tokens %.2f s' % g)
        got = sum(t_big <= t <= big['t_tok'][0] for t in dec['t_tok'])
        check(got >= 150 or dec['done']['t'] < big['t_tok'][0], 'DEC had %d tokens during BIG\'s read' % got)
        check(ttft(big) < 2.5 * ttft(ref['BIG']), 'BIG read in %.1f s among the others, %.1f s alone' % (
            ttft(big), ttft(ref['BIG'])))
        check(big['done']['cached'] == 0, 'BIG was read cold')

    if on(3):
        print('3. two long reads at once (B1 70k, then B2 30k), S3 during both; nothing decodes at first')
        for n in ('B1', 'B2', 'S3'):
            alone(n)
        r1 = go('B1')
        t0 = time.time()
        nap(e, 0.3)
        r2 = go('B2')
        nap(e, 1.0)
        r3 = go('S3')
        e.pump(lambda: e.finished(r1, r2, r3))
        report(r1, r2, r3, t0=t0)
        for r in (r1, r2, r3):
            same(e.recs[r]['name'], e.recs[r], ref[e.recs[r]['name']])
        check(e.recs[r2]['t_tok'][0] < e.recs[r1]['t_tok'][0], 'B2 (the shorter read) had its first token before B1')
        check(ttft(e.recs[r3]) < 2.5, 'S3 had its first token %.2f s after its submit' % ttft(e.recs[r3]))

    if on(4):
        print('4. a turn on a session whose read was interleaved, against the same prompt cold')
        alone('DEC'), alone('BIG')
        rd = go('DEC')
        e.pump(lambda: e.ntok(rd) >= 10)
        s_big = fresh()
        rb = go('BIG', session=s_big)
        e.pump(lambda: e.finished(rd, rb))
        same('BIG', e.recs[rb], ref['BIG'])
        # the prompt kept, what was generated dropped (those positions are the decode step's, not a cold read's)
        turn = list(C['BIG']['prompt']) + T[905000:905300]
        C['TURN'] = dict(prompt=turn, max_new=40, n_top=0)
        rt = go('TURN', session=s_big)
        e.pump(lambda: e.finished(rt))
        report(rt)
        check(e.recs[rt]['done']['cached'] > 100000, 'the turn reused the interleaved read (%d cached)' % e.recs[rt]['done']['cached'])
        same('TURN', e.recs[rt], alone('TURN'))

    if on(5):
        print('5. a read cancelled between its chunks; its session used again; a cancel before a read\'s first chunk')
        alone('CAN'), alone('DEC'), alone('B2')
        rd = go('DEC')
        e.pump(lambda: e.ntok(rd) >= 10)
        s_can = fresh()
        rc = go('CAN', session=s_can)
        nap(e, 2.5)
        t_c = time.time()
        e.cancel(rc)
        e.pump(lambda: e.finished(rc))
        d = e.recs[rc]['done']
        check(d['reason'] == 'cancelled' and d['t'] - t_c < 1.5 and e.ntok(rc) == 0,
              'CAN ended cancelled %.2f s after its cancel, without a token' % (d['t'] - t_c))
        rc2 = go('CAN', session=s_can)
        rq = go('B2')        # a second read, cancelled at once: before any chunk of its own, most likely
        e.cancel(rq)
        e.pump(lambda: e.finished(rd, rc2, rq))
        report(rc2, rq)
        check(e.recs[rq]['done']['reason'] == 'cancelled', 'B2 ended cancelled')
        check(e.recs[rc2]['done']['cached'] > 0, 'CAN again went on from what the cancelled read had reached (%d cached)' % e.recs[rc2]['done']['cached'])
        same('CAN again', e.recs[rc2], ref['CAN'])
        same('DEC', e.recs[rd], ref['DEC'])

    if on(6):
        print('6. a fork (G) of a session whose read (F) is in progress')
        alone('F'), alone('G')
        s_f = fresh()
        rf = go('F', session=s_f)
        nap(e, 2.5)
        rg = go('G', base=s_f)
        e.pump(lambda: e.finished(rf, rg))
        report(rf, rg)
        same('F', e.recs[rf], ref['F'])
        same('G', e.recs[rg], ref['G'])
        check(e.recs[rg]['t_tok'][0] < e.recs[rf]['t_tok'][0], 'G had its first token before F')

    if on(7):
        print('7. a second request (H2) for a session whose read (H1) is in progress: held, then a turn')
        alone('H1'), alone('H2')
        s_h = fresh()
        r1 = go('H1', session=s_h)
        nap(e, 1.0)
        r2 = go('H2', session=s_h)
        e.pump(lambda: e.finished(r1, r2))
        report(r1, r2)
        same('H1', e.recs[r1], ref['H1'])
        same('H2', e.recs[r2], ref['H2'])
        check(e.recs[r2]['t_tok'][0] > e.recs[r1]['done']['t'] - 0.05, 'H2 ran after H1 ended')
        check(e.recs[r2]['done']['cached'] > 0, 'H2 reused H1\'s read (%d cached)' % e.recs[r2]['done']['cached'])

    if on(8):
        print('8. a RELEASE of a session whose read is in progress: applied at its end')
        alone('R1')
        s_r = fresh()
        r1 = go('R1', session=s_r)
        nap(e, 1.0)
        e.release(s_r)
        e.pump(lambda: e.finished(r1))
        same('R1', e.recs[r1], ref['R1'])
        r2 = go('R1', session=s_r, max_new=2)
        e.pump(lambda: e.finished(r2))
        check(e.recs[r2]['done']['cached'] == 0, 'the released session was gone (the same prompt again read cold)')

    if on(9):
        print('9. reads of 8192 + r and 12288 + r rows during a decode: every kind of last chunk')
        TU = ['%s%d' % (c, r) for r in TAILS for c in 'TU']
        for n in TU:
            alone(n)
        for i in range(3):
            alone('D%d' % i)
        rd = [go('D%d' % i) for i in range(3)]
        e.pump(lambda: all(e.ntok(r) >= 5 for r in rd))
        for n in TU:
            if e.finished(*rd):  # the decoders ended: more of them
                for x in rd:
                    same(e.recs[x]['name'], e.recs[x], ref[e.recs[x]['name']])
                rd = [go('D%d' % i) for i in range(3)]
                e.pump(lambda: all(e.ntok(x) >= 5 for x in rd))
            rt = go(n)
            e.pump(lambda: e.finished(rt))
            same(n, e.recs[rt], ref[n])
        e.pump(lambda: e.finished(*rd))
        for x in rd:
            same(e.recs[x]['name'], e.recs[x], ref[e.recs[x]['name']])

    if on(10):
        print('10. six reads (20k-25k) and three decodes at once')
        for i in range(6):
            alone('M%d' % i)
        for i in range(3):
            alone('D%d' % i)
        rd = [go('D%d' % i) for i in range(3)]
        e.pump(lambda: all(e.ntok(r) >= 5 for r in rd))
        t0 = time.time()
        rm = []
        for i in range(6):
            rm.append(go('M%d' % i))
            nap(e, 0.2)
        e.pump(lambda: e.finished(*(rd + rm)))
        report(*(rd + rm), t0=t0)
        for x in rd + rm:
            same(e.recs[x]['name'], e.recs[x], ref[e.recs[x]['name']])
        g = max(gap(e.recs[x], t0, max(e.recs[m]['t_tok'][0] for m in rm)) for x in rd)
        check(g < 2.5, 'the decodes kept going during the reads: longest wait between tokens %.2f s' % g)

    if on(11):
        print('11. a short request every 0.7 s during a long read (BIG) and a decode (DEC)')
        for n in ['DEC', 'BIG'] + ['K%d' % i for i in range(12)]:
            alone(n)
        rd = go('DEC')
        e.pump(lambda: e.ntok(rd) >= 20)
        rb = go('BIG')
        t_big = time.time()
        rk = []
        for i in range(12):
            nap(e, 0.7)
            rk.append(go('K%d' % i))
        e.pump(lambda: e.finished(rd, rb, *rk))
        report(rd, rb, t0=t_big)
        for r in [rd, rb] + rk:
            same(e.recs[r]['name'], e.recs[r], ref[e.recs[r]['name']])
        big, dec = e.recs[rb], e.recs[rd]
        t_end = min(t_big + 9.0, big['t_tok'][0])  # the short requests' window
        got = sum(t_big <= t <= t_end for t in dec['t_tok'])
        # it decodes in batches with the short requests there, a few steps after each chunk
        check(got >= 40 or dec['done']['t'] < t_end, 'DEC had %d tokens in the %.1f s of the short requests' % (
            got, t_end - t_big))
        w = max(ttft(e.recs[r]) for r in rk)
        check(w < 2.5, 'the short requests had their first tokens within %.2f s' % w)

    print('weave_test: %s' % ('FAILED (%d)' % st.fails if st.fails else 'passed'))
    return 1 if st.fails else 0


if __name__ == '__main__':
    sys.exit(main())
