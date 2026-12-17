#!/usr/bin/env python3
"""Causal slot-reuse check for prefill.cu's split W2/RS grids (docs/ring.md, Flow control).
Run: python -B engine/comm/tests/dmr_model.py

Band numbers relative to next_seq; bracket DMR with a slot cycle of plain collectives on
each side. Assume ordered streams at the boundaries, correct fences/counters/flags, and
the proxy's opposite-direction relay CQE rule. Allow arbitrary delays, including a lagging
consumer CTA after block 0 publishes ready. No scheduling, CUDA memory-model or NIC proof:
an unordered pair is a missing dependency in this model, not an observed corruption.
"""

BANDS, SLOTS, RANKS = 20, 3, range(4)


def check(count_lag, gate_post):
    # Build in topological order. Each bit names one event; no edge just from loop order.
    past, checks = {}, []

    def after(event, *deps):
        if event in past:
            raise ValueError('duplicate event: %s' % (event,))
        bits = 1 << len(past)
        for dep in deps:
            bits |= past[dep]
        past[event] = bits

    def prior(*event):  # omit dependencies before the modeled window
        return [event] if event[-1] >= -SLOTS else []

    for g in range(-SLOTS, BANDS + SLOTS):
        old = g - SLOTS
        incoming = [[] for _ in RANKS]
        for r in RANKS:
            # rs_consumed >= g-count_lag: count k covers through band k-1.
            # Bands 0 and 1 need only the previous kernel; ready gates post, not write.
            floor = max(-1, g - count_lag - 1) if 0 <= g < BANDS else g - 1
            after(('write', r, g), *prior('consume', r, floor))
            gate = [('ready', r, g-1)] if gate_post and 0 < g < BANDS else []
            after(('post', r, g), ('write', r, g), *gate)
            # Proxy takes doorbells in order, even without the ready gate.
            after(('issue', r, g), ('post', r, g), *prior('issue', r, g-1))
            if g >= 0:
                checks.append((('consume', r, old), ('write', r, g)))

        def transfer(part, src, dst, *deps):
            # Bound both the source DMA read and destination overwrite by start..done.
            start = ('start', part, src, dst, g)
            done = ('done', part, src, dst, g)
            after(start, *deps)
            after(done, start)
            incoming[dst].append(done)
            if g >= 0:
                # Require the entire old receive slot free, even A (relay-only in RS).
                checks.append((('consume', dst, old), start))
                if part != 'relay':
                    checks.append((('done', part, src, dst, old), ('write', src, g)))
            return done

        for r in RANKS:
            for d in (-1, 1):
                n, opp = (r + d) % 4, (r + 2) % 4
                a = transfer('A', r, n, ('issue', r, g))
                transfer('B', r, n, ('issue', r, g))
                # n relays r's A to opp after its previous reverse relay completed.
                transfer('relay', n, opp, a, *prior('done', 'relay', n, r, g-1))
                if g >= 0:  # old A at n is also a relay DMA source
                    checks.append((('done', 'relay', n, opp, old), ('start', 'A', r, n, g)))

        for r in RANKS:
            # wait_all: own post and six flags. Ready advances in block 0, not at
            # grid completion; single-CTA DMR explicitly publishes it too.
            after(('ready', r, g), ('post', r, g), *incoming[r], *prior('ready', r, g-1))
            after(('consume', r, g), ('ready', r, g), *prior('consume', r, g-1))

    # Each a was constructed before b, so b cannot be an ancestor of a either.
    bad = [(a, b) for a, b in checks if past[a] & past[b] != past[a]]
    return len(checks), bad


if __name__ == '__main__':
    total, bad = check(1, True)
    if bad:
        raise SystemExit('DMR missing order: %s' % (bad[0],))
    print('DMR: %d bands + plain boundaries, %d reuse checks passed' % (BANDS, total))
    # Rank 0 can still be reading its quarter from rank 1 when band 3 reuses band 0.
    witness = (('consume', 0, 0), ('start', 'B', 1, 0, 3))
    for name, lag, gate in [('historical', 2, False), ('no arrival', 1, False), ('weak floor', 2, True)]:
        if witness not in check(lag, gate)[1]:
            raise SystemExit('expected reuse witness missing: ' + name)
        print('%s: unordered %s vs %s' % (name, *witness))
